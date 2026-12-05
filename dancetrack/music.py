"""Music analysis with librosa: tempo, beats, onsets, loudness. Also matches dance hits
against the music and finds stretches where the dancer moves but the music is quiet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .config import ANALYSIS_SR
from .motion import Hit, MotionAnalysis
from .sections import Section, mask_to_regions

HOP = 512


@dataclass
class MusicAnalysis:
    duration: float
    silent: bool
    tempo: float | None
    beats: np.ndarray  # seconds
    onsets: np.ndarray  # seconds
    onset_strengths: np.ndarray  # 0..1 per onset
    env_times: np.ndarray
    env: np.ndarray  # normalised onset envelope (for plotting)
    rms_times: np.ndarray
    rms_db: np.ndarray  # dBFS


def analyze_music(path: str | Path) -> MusicAnalysis:
    y, sr = librosa.load(str(path), sr=ANALYSIS_SR, mono=True)
    duration = len(y) / sr
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=1.0, top_db=None)
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=HOP)
    empty = np.zeros(0)

    if len(y) == 0 or np.max(np.abs(y)) < 1e-3:
        return MusicAnalysis(duration, True, None, empty, empty, empty, rms_times, np.zeros_like(rms_times), rms_times, rms_db)

    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    env_n = env / (env.max() + 1e-9)
    env_times = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    onset_frames = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP, units="frames")
    return MusicAnalysis(
        duration=duration,
        silent=False,
        tempo=tempo if tempo > 0 and len(beats) >= 2 else None,
        beats=np.asarray(beats, dtype=float),
        onsets=librosa.frames_to_time(onset_frames, sr=sr, hop_length=HOP),
        onset_strengths=env_n[onset_frames],
        env_times=env_times,
        env=env_n,
        rms_times=rms_times,
        rms_db=rms_db,
    )


def match_hits(hits: list[Hit], music: MusicAnalysis, tol: float = 0.07, min_strength: float = 0.2) -> None:
    """Mark hits that already have a sound on them (covered) or sit on a beat."""
    for h in hits:
        h.covered = h.on_beat = False
        if len(music.onsets):
            i = int(np.argmin(np.abs(music.onsets - h.time)))
            h.covered = abs(music.onsets[i] - h.time) <= tol and music.onset_strengths[i] >= min_strength
        if len(music.beats):
            h.on_beat = float(np.min(np.abs(music.beats - h.time))) <= tol


def quiet_regions(music: MusicAnalysis, motion: MotionAnalysis, min_len: float = 1.5) -> list[Section]:
    """Stretches where the music is (near) silent but the dancer keeps moving."""
    duration = min(music.duration, motion.duration) if music.duration else motion.duration
    grid = np.arange(0.0, duration, 0.1)
    if len(grid) < 2:
        return []
    if music.silent:
        quiet = np.ones(len(grid), bool)
    else:
        # Average power (not dB) over ~1 s, then compare with the song's loud parts.
        power = np.interp(grid, music.rms_times, 10 ** (music.rms_db / 10))
        db = 10 * np.log10(uniform_filter1d(power, 10) + 1e-10)
        quiet = db < max(-50.0, float(np.percentile(db, 90)) - 24.0)
    speed = uniform_filter1d(np.interp(grid, motion.times, motion.speed), 10)
    moving = speed > max(0.3, 0.3 * float(np.percentile(motion.speed, 75)))
    regions = mask_to_regions(grid, quiet & moving, min_len=min_len, merge_gap=0.6)
    for r in regions:
        r.start, r.end = max(0.0, r.start), min(duration, r.end)
        r.label = "quiet"
    return regions


def choose_tempo(music: MusicAnalysis, motion: MotionAnalysis) -> tuple[float, str]:
    """Tempo for generated beats: the song's, else the dance's own rhythm, else 120."""
    if music.tempo:
        return music.tempo, "music"
    try:
        tempo, _ = librosa.beat.beat_track(onset_envelope=motion.hit_envelope, sr=motion.fps, hop_length=1)
        tempo = float(np.atleast_1d(tempo)[0])
        if 60 <= tempo <= 200:
            return tempo, "dance"
    except Exception:
        pass
    return 120.0, "default"


def beat_grid(music: MusicAnalysis, tempo: float, duration: float, start: float = 0.0) -> np.ndarray:
    if len(music.beats) >= 4:
        return music.beats
    return np.arange(start, duration, 60.0 / tempo)


def fit_loop_to_tempo(loop: np.ndarray, sr: int, target_bpm: float) -> tuple[np.ndarray, float]:
    """Time-stretch a generated beat to `target_bpm` and find its first beat.

    `loop` is (n, 2). Returns (stretched loop, time of its first beat in seconds).
    """
    mono = librosa.resample(loop.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)
    env = librosa.onset.onset_strength(y=mono, sr=ANALYSIS_SR, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=ANALYSIS_SR, hop_length=HOP, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    if tempo <= 0 or len(beats) == 0:
        return loop, 0.0
    # Generated tempo may be reported at half/double time; pick the reading closest to the target.
    loop_bpm = min((tempo, tempo * 2, tempo / 2), key=lambda t: abs(np.log(target_bpm / t)))
    rate = target_bpm / loop_bpm
    first_beat = float(beats[0])
    if 0.8 <= rate <= 1.25 and abs(rate - 1) > 0.005:
        loop = librosa.effects.time_stretch(np.ascontiguousarray(loop.T), rate=rate).T
        first_beat /= rate
    return np.ascontiguousarray(loop, dtype=np.float32), first_beat
