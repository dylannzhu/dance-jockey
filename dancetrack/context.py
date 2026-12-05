"""What the prompt writer gets to know about a video: the song and the dancer, measured.

Song: tempo, key, loudness, brightness, how busy the drums are, whether there's a vocal, plus
the genre / mood / instrument tags from AI listening. Per section: how loud and how busy it is
compared with the rest, and whether it builds or drops.

Dancer: for every move that gets a sound, what kind of move it is (a drop, a jump landing, a
turn, an arm strike, hands framing the face, a stomp, a body pop), how hard it is, how fast the
dancer came into it and how long they hold it after. Per section: energy, how staccato or
flowing the movement is, which part of the body leads, and how much is on the floor.

All of it is plain numbers and short phrases, so it can go to Claude as JSON or be turned into
words by the built-in writer.
"""

from __future__ import annotations

import librosa
import numpy as np

from .accents import Accent
from .config import ANALYSIS_SR, SAMPLE_RATE
from .listening import SongTags
from .mastering import loudness_lufs
from .motion import L_ANKLE, L_HIP, L_SHOULDER, L_WRIST, R_ANKLE, R_HIP, R_SHOULDER, R_WRIST, MotionAnalysis
from .sections import Section, fmt_time

# Krumhansl-Kessler key profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


# --------------------------------------------------------------------------- song


def detect_key(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[str | None, float]:
    """Most likely key (e.g. "A minor") and how clear it is (0..1); None if it's ambiguous."""
    mono = librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)
    harmonic = librosa.effects.harmonic(mono)
    if np.abs(harmonic).max() < 1e-3:
        return None, 0.0
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=ANALYSIS_SR).mean(axis=1)
    scores = []
    for tonic in range(12):
        for mode, profile in (("major", _MAJOR), ("minor", _MINOR)):
            scores.append((float(np.corrcoef(chroma, np.roll(profile, tonic))[0, 1]), f"{_NOTES[tonic]} {mode}"))
    scores.sort(reverse=True)
    best = scores[0]
    clarity = float(np.clip(best[0], 0, 1))
    # A relative major/minor pair (C major / A minor) often scores almost the same; that's fine,
    # they share every note. Only a weak best match means there's no clear key.
    return (best[1] if best[0] >= 0.5 else None), clarity


def _brightness(audio: np.ndarray, sr: int) -> str:
    mono = audio.mean(axis=1)
    centroid = float(np.median(librosa.feature.spectral_centroid(y=mono[:: 2], sr=sr // 2)))
    return "dark" if centroid < 1400 else "warm" if centroid < 2400 else "balanced" if centroid < 3400 else "bright"


def _onset_rate(x: np.ndarray, sr: int, period: float) -> float:
    """Drum hits per beat."""
    if x is None or len(x) < sr // 2 or np.abs(x).max() < 1e-3:
        return 0.0
    mono = librosa.resample(x.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)
    onsets = librosa.onset.onset_detect(y=mono, sr=ANALYSIS_SR, units="time")
    return len(onsets) / max(1e-6, len(x) / sr / period)


def _busy(per_beat: float) -> str:
    return "sparse" if per_beat < 1.2 else "steady" if per_beat < 2.5 else "busy"


def song_context(
    base: np.ndarray, sr: int, tempo: float, tags: SongTags | None, stems: dict[str, np.ndarray] | None,
    silent: bool, key: str | None = None,
) -> dict:
    if silent:
        return {"silent": True, "note": "the video has no music; the generated parts are the whole soundtrack",
                "tempo_bpm": round(tempo)}
    period = 60.0 / tempo
    song_lufs = loudness_lufs(base, sr)
    ctx: dict = {
        "silent": False,
        "tempo_bpm": round(tempo, 1),
        "key": key or "unclear",
        "loudness_lufs": round(song_lufs, 1) if song_lufs is not None else None,
        "brightness": _brightness(base, sr),
    }
    if tags is not None and tags.genres:
        ctx["ai_listening"] = {
            "note": "zero-shot guesses by an audio model (CLAP); treat as hints, the probabilities show how sure it is",
            "genres": [{"label": g, "p": p} for g, p in tags.genres],
            "moods": [{"label": m, "p": p} for m, p in tags.moods],
            "instruments": tags.instruments,
        }
    if stems is not None:
        levels = {k: loudness_lufs(v, sr) for k, v in stems.items()}
        ctx["parts"] = {k: (round(v - song_lufs, 1) if (v is not None and song_lufs is not None) else "absent")
                        for k, v in levels.items()}
        ctx["parts_note"] = "loudness of each separated part vs the whole song, dB"
        ctx["has_lead_vocal"] = levels.get("vocals") is not None and song_lufs is not None and levels["vocals"] - song_lufs > -14
        ctx["drums"] = _busy(_onset_rate(stems.get("drums"), sr, period))
    return ctx


def section_song_context(base: np.ndarray, sr: int, sec: Section, song_lufs: float | None,
                         stems: dict[str, np.ndarray] | None, tempo: float) -> dict:
    a, b = int(sec.start * sr), int(sec.end * sr)
    seg = base[a:b]
    out: dict = {}
    lufs = loudness_lufs(seg, sr)
    if lufs is None or song_lufs is None or lufs < -50:
        return {"music": "silent here"}
    out["loudness_vs_song_db"] = round(lufs - song_lufs, 1)
    half = (b - a) // 2
    first, second = loudness_lufs(seg[:half], sr), loudness_lufs(seg[half:], sr)
    if first is not None and second is not None:
        out["shape"] = "builds" if second - first > 2 else "drops" if first - second > 2 else "level"
    if stems is not None:
        v = loudness_lufs(stems["vocals"][a:b], sr)
        out["vocal_here"] = v is not None and v - lufs > -14
        out["drums_here"] = _busy(_onset_rate(stems["drums"][a:b], sr, 60.0 / tempo))
    return out


# --------------------------------------------------------------------------- dancer


def describe_hit(m: MotionAnalysis, t: float, body_part: str, strength: float) -> dict:
    """What kind of move lands at time `t`, in words a sound designer can use."""
    fps = m.fps
    i = int(np.clip(round(t * fps), 0, len(m.times) - 1))
    pre = max(0, i - int(0.6 * fps))
    post = min(len(m.times), i + int(0.8 * fps))
    details: list[str] = []
    move = {"arms": "arm hit", "legs": "leg hit", "body": "body hit"}.get(body_part, "hit")

    standing = float(np.nanpercentile(m.hip_height, 75)) or 1.0
    hip_now = float(m.hip_height[i])
    hip_before = float(np.nanmax(m.hip_height[pre : i + 1]))
    dropped = (hip_before - hip_now) / standing
    low = hip_now < 0.6 * standing

    pos = m.pos
    turned = jumped = extended = False
    if pos is not None:
        sh = pos[pre : i + 1, R_SHOULDER] - pos[pre : i + 1, L_SHOULDER]
        width = np.abs(sh[:, 0])
        turned = bool(np.any(np.sign(sh[:, 0]) != np.sign(sh[-1, 0]))) and width.min() < 0.35
        hip_y = (pos[pre : i + 1, L_HIP, 1] + pos[pre : i + 1, R_HIP, 1]) / 2
        feet_y = (pos[pre : i + 1, L_ANKLE, 1] + pos[pre : i + 1, R_ANKLE, 1]) / 2
        rise = float(hip_y[-1] - hip_y.min())  # y points down: the hips were this much higher before
        feet_rise = float(feet_y.max() - feet_y.min())
        jumped = rise > 0.35 and feet_rise > 0.25 and not low
        reach = max(np.linalg.norm(pos[i, L_WRIST] - pos[i, L_SHOULDER]), np.linalg.norm(pos[i, R_WRIST] - pos[i, R_SHOULDER]))
        extended = reach > 1.1

    if turned:
        move = "turn"
        details.append("comes out of a turn/spin")
    if jumped:
        move = "jump landing"
        details.append("lands from a jump")
    elif dropped > 0.35 or (low and dropped > 0.2):
        move = "drop"
        details.append("drops low, like a dip or a fall to the floor")
    elif low:
        details.append("down at floor level")
    if m.hands_near_head[i] > 0.5 and body_part == "arms":
        move = "hands frame the face" if move == "arm hit" else move
        details.append("hands framing the face")
    elif body_part == "arms" and move == "arm hit":
        move = "arm strike" if extended else "arm snap"
        details.append("arm fully extended" if extended else "short sharp arm snap")
    if body_part == "legs" and move == "leg hit":
        move = "stomp" if not low else "footwork hit"
    if m.torso_tilt[i] > 40 and not low:
        details.append("body tilted off-axis")

    peak_before = float(np.max(m.speed[pre : i + 1]))
    typical = float(np.percentile(m.speed, 90)) or 1.0
    details.append("whips in fast" if peak_before > 1.2 * typical else "controlled approach")
    after = m.speed[i:post]
    still = after < 0.3 * max(peak_before, 1e-6)
    hold = 0.0
    if still.size and still[min(len(still) - 1, int(0.1 * fps))]:
        run = np.argmax(~still[int(0.1 * fps):]) if (~still[int(0.1 * fps):]).any() else len(still) - int(0.1 * fps)
        hold = (int(0.1 * fps) + run) / fps
    if hold >= 0.4:
        details.append(f"holds still for {hold:.1f}s after (a freeze/pose)")
    return {
        "time": fmt_time(t),
        "move": move,
        "strength": round(strength, 2),
        "intensity": "hard" if strength >= 0.8 else "medium" if strength >= 0.55 else "light",
        "details": details,
        "hold_s": round(hold, 1),
    }


def section_dance_context(m: MotionAnalysis, sec: Section, tempo: float) -> dict:
    sel = (m.times >= sec.start) & (m.times < sec.end)
    if sel.sum() < 3:
        return {}
    speed = m.speed[sel]
    overall = float(np.median(m.speed)) or 1e-6
    energy = float(np.mean(speed) / overall)
    hits = [h for h in m.hits if sec.start <= h.time < sec.end]
    beats = max(1e-6, sec.length * tempo / 60)
    hits_per_beat = len(hits) / beats
    arms, legs, core = float(np.mean(m.arm_speed[sel])), float(np.mean(m.leg_speed[sel])), float(np.mean(m.core_speed[sel]))
    lead = max((("arms", arms), ("legs", legs), ("whole body", core * 1.3)), key=lambda kv: kv[1])[0]
    standing = float(np.nanpercentile(m.hip_height, 75)) or 1.0
    floor = float(np.mean(m.hip_height[sel] < 0.6 * standing))
    half = int(sel.sum() // 2)
    trend = float(np.mean(speed[half:]) - np.mean(speed[:half])) / overall
    return {
        "energy_vs_rest": "high" if energy > 1.3 else "low" if energy < 0.8 else "similar",
        "movement_quality": "staccato, hard-hitting" if hits_per_beat > 0.9 else
                            "punctuated" if hits_per_beat > 0.45 else "flowing, smooth",
        "hits_per_beat": round(hits_per_beat, 2),
        "led_by": lead,
        "floorwork_share": round(floor, 2),
        "hands_framing_face_share": round(float(np.mean(m.hands_near_head[sel])), 2),
        "energy_trend": "rising" if trend > 0.3 else "falling" if trend < -0.3 else "steady",
    }


def build_context(analysis, plan, style, extra: str, base: np.ndarray, sr: int,
                  stems: dict[str, np.ndarray] | None, tags: SongTags | None, key: str | None,
                  section_styles: list | None = None) -> dict:
    """Everything the prompt writer needs, as JSON-able data."""
    m = analysis.motion
    song = song_context(base, sr, analysis.tempo, tags, stems, analysis.music.silent, key)
    song_lufs = song.get("loudness_lufs")
    accents: list[Accent] = plan.accents
    ctx = {
        "requested_style": {"name": style.name, "culture": style.culture, "user_notes": extra.strip() or None},
        "song": song,
        "video_seconds": round(analysis.duration, 1),
        "sections": [
            {"index": i, "time": f"{fmt_time(s.start)}-{fmt_time(s.end)}", "seconds": round(s.length, 1),
             "song_here": section_song_context(base, sr, s, song_lufs, stems, analysis.tempo) if not analysis.music.silent else {},
             "dancer_here": section_dance_context(m, s, analysis.tempo),
             **({"dance_style_here": {"key": section_styles[i].key, "name": section_styles[i].name,
                                      "confidence": round(section_styles[i].confidence, 2)}}
                if section_styles and i < len(section_styles) else {})}
            for i, s in enumerate(plan.sections)
        ],
        "fills": [{"time": f"{fmt_time(q.start)}-{fmt_time(q.end)}", "dancer_here": section_dance_context(m, q, analysis.tempo)}
                  for q in plan.fills],
        "accents": [
            {"index": i, **describe_hit(m, a.hit.time, a.hit.body_part, a.hit.strength),
             "in_section": a.hit.in_section, "music_already_hits_here": a.hit.covered}
            for i, a in enumerate(accents)
        ],
    }
    return _plain(ctx)


def _plain(obj):
    """numpy scalars -> plain Python, so the context serialises to JSON."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj
