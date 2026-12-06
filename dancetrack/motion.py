"""Dance analysis: pose tracking -> motion features -> hits (sharp stops and accents).

A "hit" is the moment a body part brakes hard, e.g. an arm snapping into a pose or a
dip landing. We track 33 body landmarks with MediaPipe, measure how fast the arms, legs
and core move, and find peaks in their deceleration.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np


@contextlib.contextmanager
def _native_logs_silenced() -> Iterator[None]:
    """Hide MediaPipe/LiteRT's native log spam (e.g. "Sparsity tensors may not yet be
    fully supported"), which ignores GLOG_minloglevel and TF_CPP_MIN_LOG_LEVEL.

    Redirects file descriptor 2 to the null device for the duration. Set
    DANCETRACK_NATIVE_LOGS=1 to see the logs again when debugging.
    """
    if os.getenv("DANCETRACK_NATIVE_LOGS") == "1":
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


with _native_logs_silenced():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks, savgol_filter

from .config import CACHE_DIR, MAX_ANALYSIS_FPS, MODELS_DIR, POSE_MAX_SIDE, POSE_MODEL, POSE_MODEL_URL

# MediaPipe BlazePose landmark indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

GROUPS: dict[str, list[int]] = {
    "arms": [L_ELBOW, R_ELBOW, L_WRIST, R_WRIST],
    "legs": [L_KNEE, R_KNEE, L_ANKLE, R_ANKLE],
    "body": [NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP],
}
GROUP_WEIGHTS = {"arms": 1.0, "legs": 0.9, "body": 1.2}

ProgressFn = Callable[[float, str], None]


class NoDancerError(RuntimeError):
    pass


@dataclass
class Hit:
    time: float  # seconds
    strength: float  # 0..1, relative to the strongest hits in the video
    body_part: str  # arms | legs | body
    covered: bool = False  # an existing musical onset already lands on this hit
    on_beat: bool = False
    in_section: bool = False


@dataclass
class MotionAnalysis:
    fps: float
    times: np.ndarray
    speed: np.ndarray  # overall movement speed, torso-lengths per second
    arm_speed: np.ndarray
    leg_speed: np.ndarray
    core_speed: np.ndarray
    hands_near_head: np.ndarray  # 0/1 per frame
    torso_tilt: np.ndarray  # degrees from upright
    hip_height: np.ndarray  # hip height above ankles, torso-lengths
    hit_envelope: np.ndarray  # deceleration envelope the hits are picked from
    detected_ratio: float  # share of frames with a pose
    hits: list[Hit] = field(default_factory=list)
    track_cuts: list[float] = field(default_factory=list)  # times the tracker switched person
    pos: np.ndarray | None = None  # (frames, 33, 2) smoothed joint positions, torso-length units
    arm_spin: np.ndarray | None = None  # forearm rotation speed, radians per second (see forearm_spin)

    @property
    def duration(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0


# --------------------------------------------------------------------------- pose tracking


def ensure_pose_model() -> Path:
    variant = POSE_MODEL if POSE_MODEL in ("lite", "full", "heavy") else "lite"
    path = MODELS_DIR / f"pose_landmarker_{variant}.task"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(POSE_MODEL_URL.format(v=variant), tmp)
        tmp.replace(path)
    return path


def _file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:24]


def extract_landmarks(
    video_path: str | Path, progress: ProgressFn | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Track the dancer. Returns (coords (T,33,2) in pixels, visibility (T,33), fps).

    Frames without a detected pose are NaN. Results are cached per video file, so
    re-analysing (e.g. with a different sensitivity) is instant.
    """
    model = ensure_pose_model()
    cache = CACHE_DIR / "pose" / f"{_file_digest(video_path)}_{model.stem}_{MAX_ANALYSIS_FPS}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["coords"], d["vis"], float(d["fps"])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise NoDancerError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / MAX_ANALYSIS_FPS)))

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    with _native_logs_silenced():
        landmarker = vision.PoseLandmarker.create_from_options(options)
    coords: list[np.ndarray] = []
    vis: list[np.ndarray] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                h, w = frame.shape[:2]
                scale = min(1.0, POSE_MAX_SIDE / max(h, w))
                if scale < 1.0:
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                    h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, int(round(idx * 1000.0 / fps)))
                if result.pose_landmarks:
                    lms = result.pose_landmarks[0]
                    coords.append(np.array([(p.x * w, p.y * h) for p in lms], dtype=float))
                    vis.append(np.array([1.0 if p.visibility is None else p.visibility for p in lms]))
                else:
                    coords.append(np.full((33, 2), np.nan))
                    vis.append(np.zeros(33))
                if progress and total and len(coords) % 10 == 0:
                    progress(min(idx / total, 1.0), "Tracking the dancer")
            idx += 1
    finally:
        with _native_logs_silenced():
            landmarker.close()
        cap.release()

    coords_arr = np.asarray(coords, dtype=float).reshape(-1, 33, 2)
    vis_arr = np.asarray(vis, dtype=float).reshape(-1, 33)
    eff_fps = fps / step
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, coords=coords_arr, vis=vis_arr, fps=eff_fps)
    return coords_arr, vis_arr, eff_fps


# --------------------------------------------------------------------------- features


def _fill_gaps(a: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs along time for every coordinate."""
    flat = a.reshape(a.shape[0], -1).copy()
    t = np.arange(flat.shape[0])
    for j in range(flat.shape[1]):
        col = flat[:, j]
        good = ~np.isnan(col)
        if good.all():
            continue
        flat[:, j] = np.interp(t, t[good], col[good]) if good.any() else 0.0
    return flat.reshape(a.shape)


def _odd(n: float) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def _torso_lengths(coords: np.ndarray) -> np.ndarray:
    mid_sh = (coords[:, L_SHOULDER] + coords[:, R_SHOULDER]) / 2
    mid_hip = (coords[:, L_HIP] + coords[:, R_HIP]) / 2
    return np.linalg.norm(mid_sh - mid_hip, axis=1)


def find_track_cuts(coords: np.ndarray, torso_len: float) -> list[int]:
    """Frames where the tracker jumped to a different person.

    With several people in frame, MediaPipe sometimes switches dancers between frames. No dancer's
    hips move ~0.6 torso lengths in a single frame (roughly 9 m/s), so a jump like that is a switch.
    """
    idx = np.nonzero(~np.isnan(coords[:, 0, 0]))[0]
    if len(idx) < 2:
        return []
    hips = (coords[idx, L_HIP] + coords[idx, R_HIP]) / 2
    jumps = np.linalg.norm(np.diff(hips, axis=0), axis=1)
    allowed = (0.6 + 0.15 * (np.diff(idx) - 1)) * torso_len  # a little more slack across dropped frames
    return [int(i) for i in idx[1:][jumps > allowed]]


def _segment_positions(seg: np.ndarray, fps: float) -> np.ndarray | None:
    """Clean one continuous track: fill gaps, drop single-frame joint glitches, normalise, smooth."""
    if np.isnan(seg[:, 0, 0]).all():
        return None
    torso = float(np.nanmedian(_torso_lengths(seg)))
    if not np.isfinite(torso) or torso < 1e-3:
        return None
    pos = _fill_gaps(seg) / torso
    if len(pos) >= 5:
        # A joint that's far from the median of its neighbours for a frame or two is a glitch;
        # a real fast movement is monotonic, so the median follows it.
        glitch = np.linalg.norm(pos - median_filter(pos, size=(5, 1, 1), mode="nearest"), axis=2) > 0.5
        if glitch.any():
            pos[glitch] = np.nan
            pos = _fill_gaps(pos)
    win = _odd(0.15 * fps)
    if len(pos) > win:
        pos = savgol_filter(pos, win, 2, axis=0)
    return pos


MIN_FOREARM = 0.25  # torso lengths; a shorter forearm points at the camera and its angle is noise


def forearm_spin(pos: np.ndarray | None, fps: float) -> np.ndarray | None:
    """How fast the forearms rotate, in radians per second (the faster arm, each frame).

    Waacking's whips spin the forearm round and round: about 7 rad/s on average over a waacking
    clip, against 4-5 for vogue and about 3 for breaking. Frames where a forearm points at the
    camera count as 0, since its angle on screen is then mostly noise.
    """
    if pos is None:
        return None
    spins = []
    for elbow, wrist in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
        v = pos[:, wrist] - pos[:, elbow]
        ang = np.unwrap(np.nan_to_num(np.arctan2(v[:, 1], v[:, 0])))
        spin = np.abs(np.gradient(ang)) * fps if len(ang) > 1 else np.zeros(len(ang))
        spin[~(np.linalg.norm(v, axis=1) >= MIN_FOREARM)] = 0.0
        spins.append(spin)
    return np.maximum(*spins)


def compute_motion(coords: np.ndarray, vis: np.ndarray, fps: float, sensitivity: float = 0.5) -> MotionAnalysis:
    T = coords.shape[0]
    detected = ~np.isnan(coords[:, 0, 0])
    if T < 10 or detected.sum() < max(10, 0.2 * T):
        raise NoDancerError(
            "Couldn't find a dancer in enough of the video. Use a clip where one full body is clearly visible."
        )
    torso_len = float(np.median(_torso_lengths(coords[detected])))
    if not np.isfinite(torso_len) or torso_len < 1e-3:
        raise NoDancerError("Pose tracking failed: couldn't measure the dancer's body.")

    # Split the track wherever it jumps to another person, and process each stretch on its own,
    # so the jump never shows up as (impossibly fast) movement.
    cuts = find_track_cuts(coords, torso_len)
    bounds = [0, *cuts, T]
    pos = np.full((T, 33, 2), np.nan)
    joint_speed = np.full((T, 33), np.nan)
    min_len = max(3, int(0.3 * fps))
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = _segment_positions(coords[a:b], fps)
        if seg is None:
            continue
        pos[a:b] = seg
        if b - a >= min_len:  # very short stretches are tracking noise; their speed is interpolated
            joint_speed[a:b] = np.linalg.norm(np.gradient(seg, axis=0) * fps, axis=2)
    pos = _fill_gaps(pos)
    joint_speed = _fill_gaps(joint_speed)  # (T, 33), torso-lengths per second
    group_speed = {name: joint_speed[:, idx].mean(axis=1) for name, idx in GROUPS.items()}
    speed = 0.4 * group_speed["arms"] + 0.35 * group_speed["legs"] + 0.25 * group_speed["body"]

    mid_sh = (pos[:, L_SHOULDER] + pos[:, R_SHOULDER]) / 2
    mid_hip = (pos[:, L_HIP] + pos[:, R_HIP]) / 2
    torso_vec = mid_sh - mid_hip
    torso_tilt = np.degrees(np.arctan2(np.abs(torso_vec[:, 0]), -torso_vec[:, 1]))  # image y points down
    wrist_to_nose = np.minimum(
        np.linalg.norm(pos[:, L_WRIST] - pos[:, NOSE], axis=1),
        np.linalg.norm(pos[:, R_WRIST] - pos[:, NOSE], axis=1),
    )
    hands_near_head = (wrist_to_nose < 0.6).astype(float)
    ankle_y = (pos[:, L_ANKLE, 1] + pos[:, R_ANKLE, 1]) / 2
    hip_height = ankle_y - mid_hip[:, 1]

    # Deceleration per body group; the hit envelope is the strongest braking at each frame.
    sigma = max(0.5, 0.02 * fps)
    names = list(GROUPS)
    smooth_speed = {n: gaussian_filter1d(group_speed[n], sigma) for n in names}
    decel = np.stack([np.clip(-np.gradient(smooth_speed[n]) * fps, 0, None) * GROUP_WEIGHTS[n] for n in names])
    envelope = decel.max(axis=0)
    dominant = decel.argmax(axis=0)

    motion = MotionAnalysis(
        fps=fps,
        times=np.arange(T) / fps,
        speed=speed,
        arm_speed=group_speed["arms"],
        leg_speed=group_speed["legs"],
        core_speed=group_speed["body"],
        hands_near_head=hands_near_head,
        torso_tilt=torso_tilt,
        hip_height=hip_height,
        hit_envelope=envelope,
        detected_ratio=float(detected.mean()),
        pos=pos,
        arm_spin=forearm_spin(pos, fps),
    )
    motion.hits = detect_hits(envelope, dominant, smooth_speed, fps, sensitivity, cuts=cuts, detected=detected)
    motion.track_cuts = [c / fps for c in cuts]
    return motion


def detect_hits(
    envelope: np.ndarray,
    dominant: np.ndarray,
    group_speed: dict[str, np.ndarray],
    fps: float,
    sensitivity: float = 0.5,
    cuts: list[int] | None = None,
    detected: np.ndarray | None = None,
) -> list[Hit]:
    """Pick hits from the deceleration envelope. Higher sensitivity finds more, softer hits."""
    if envelope.size == 0 or envelope.max() <= 0:
        return []
    sensitivity = float(np.clip(sensitivity, 0.0, 1.0))
    height = max(np.percentile(envelope, 95 - 35 * sensitivity), 0.12 * np.percentile(envelope, 99.5))
    peaks, _ = find_peaks(envelope, height=height, distance=max(1, int(0.18 * fps)), prominence=0.3 * height)
    if cuts:
        # Speed can change abruptly where the tracker switches person; that's not a hit.
        guard = max(1, int(0.2 * fps))
        cut_arr = np.asarray(cuts)
        peaks = np.array([p for p in peaks if np.min(np.abs(cut_arr - p)) > guard], dtype=int)
    if detected is not None:
        # Only trust hits backed by real tracking: if the pose was missing just before the stop,
        # the motion there was interpolated and the "hit" is a tracking artefact.
        before, after = int(0.3 * fps), int(0.1 * fps)
        peaks = np.array([p for p in peaks if detected[max(0, p - before) : p + after + 1].all()], dtype=int)
    if len(peaks) == 0:
        return []

    ref = np.percentile(envelope[peaks], 90)
    names = list(GROUPS)
    look_back = max(1, int(0.3 * fps))
    look_ahead = max(1, int(0.15 * fps))
    hits = []
    for p in peaks:
        part = names[int(dominant[p])]
        speed = group_speed[part]
        # The hit lands when the limb has (nearly) stopped: the first frame after peak braking
        # where its speed has fallen to a quarter of the speed it was moving at.
        moving_speed = speed[max(0, p - look_back) : p + 1].max()
        after = speed[p : p + look_ahead + 1]
        below = np.nonzero(after <= 0.25 * moving_speed)[0]
        stop = p + int(below[0]) if len(below) else p
        hits.append(Hit(time=stop / fps, strength=float(np.clip(envelope[p] / ref, 0.05, 1.0)), body_part=part))
    return hits


# --------------------------------------------------------------------------- windowed features


@dataclass
class WindowFeatures:
    centers: np.ndarray
    hop: float
    values: dict[str, np.ndarray]


def window_features(m: MotionAnalysis, win: float = 2.0, hop: float = 0.5) -> WindowFeatures:
    """Average movement features over sliding windows, used to recognise dance styles."""
    dur = m.duration
    centers = np.arange(win / 2, max(dur - win / 2, win / 2) + 1e-9, hop)
    hit_t = np.array([h.time for h in m.hits])
    hit_s = np.array([h.strength for h in m.hits])
    keys = ["arm_ratio", "leg_ratio", "hands_head", "tilt", "low_hips", "energy", "calm", "hit_rate", "sharpness",
            "arm_spin"]
    vals: dict[str, list[float]] = {k: [] for k in keys}
    spin = m.arm_spin if m.arm_spin is not None else forearm_spin(m.pos, m.fps)
    for c in centers:
        sel = (m.times >= c - win / 2) & (m.times < c + win / 2)
        if not sel.any():
            sel = np.abs(m.times - c) == np.abs(m.times - c).min()
        arm, leg = m.arm_speed[sel].mean(), m.leg_speed[sel].mean()
        energy = m.speed[sel].mean()
        in_win = (hit_t >= c - win / 2) & (hit_t < c + win / 2) if len(hit_t) else np.zeros(0, bool)
        vals["arm_ratio"].append(arm / (arm + leg + 1e-6))
        vals["leg_ratio"].append(leg / (arm + leg + 1e-6))
        vals["hands_head"].append(m.hands_near_head[sel].mean())
        vals["tilt"].append(m.torso_tilt[sel].mean())
        vals["low_hips"].append(-m.hip_height[sel].mean())
        vals["energy"].append(energy)
        vals["calm"].append(-energy)
        vals["hit_rate"].append(in_win.sum() / win)
        vals["sharpness"].append(hit_s[in_win].mean() if in_win.any() else 0.0)
        vals["arm_spin"].append(float(spin[sel].mean()) if spin is not None else np.nan)  # NaN: not measured
    return WindowFeatures(centers=centers, hop=hop, values={k: np.asarray(v) for k, v in vals.items()})


# --------------------------------------------------------------------------- freezes
FREEZE_MIN_BEATS = 1.5  # held at least this long: a freeze the music can stop for (shorter holds are moving poses)
FREEZE_MAX_BEATS = 8.0  # still for longer than this mid-video: standing around, not a freeze


def find_freezes(
    m: MotionAnalysis, beat: float, min_beats: float = FREEZE_MIN_BEATS, max_beats: float = FREEZE_MAX_BEATS
) -> list[tuple[float, float]]:
    """Freezes: hits the dancer stops dead on and holds. (start, end) in seconds, from the hit to
    the moment they move again.

    The pose tracker's jitter never lets the speed reach zero, so "still" is judged against this
    dancer's own movement: slower than a quarter of their fast moves, or than the speed they're
    under a quarter of the time, whichever is higher. A single jittery frame doesn't end a freeze;
    two frames of movement, or one clear move, does. A hold that runs to the end of the video is
    the final pose and always counts; anything longer than `max_beats` elsewhere doesn't.
    """
    sp = m.speed
    n = len(sp)
    if n < 3 or not m.hits:
        return []
    p25, p90 = np.nanpercentile(sp, [25, 90])
    still = max(0.25 * float(p90), float(p25))
    fps = m.fps
    out: list[tuple[float, float]] = []
    for h in sorted(m.hits, key=lambda h: h.time):
        if out and h.time < out[-1][1]:
            continue  # inside the freeze already found
        i = int(round(h.time * fps))
        j = i + max(1, int(round(0.08 * fps)))  # just after the hit: already stopped?
        if j >= n or sp[j] >= still:
            continue
        k = j
        while k < n - 1 and not (sp[k] >= 2 * still or (sp[k] >= still and sp[k + 1] >= still)):
            k += 1
        to_end = k >= n - 1
        end = m.duration if to_end else k / fps
        hold = end - h.time
        if hold < max(0.6, min_beats * beat) or (hold > max_beats * beat and not to_end):
            continue
        if any(h.time - 0.2 <= c <= end for c in m.track_cuts):
            continue  # the tracker switched person: the stillness may be someone else's
        if out and h.time - out[-1][1] < 0.2:
            out[-1] = (out[-1][0], end)  # a twitch in the middle of one freeze
        else:
            out.append((h.time, end))
    return out
