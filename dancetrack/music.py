"""Music analysis with librosa: tempo, beats, onsets, loudness. Also matches dance hits
against the music and finds stretches where the dancer moves but the music is quiet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from pedalboard import time_stretch
import scipy.stats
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
    if len(beats) >= 4:
        tempo = 60.0 / fit_beat_line(np.asarray(beats, dtype=float))[0]  # precise, not quantised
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
        # No music at all: one continuous generated track for the whole video (brief pauses in
        # the dancing shouldn't make the music stop and start).
        return [Section(0.0, duration, "quiet")]
    # Average power (not dB) over ~1 s, then compare with the song's loud parts.
    power = np.interp(grid, music.rms_times, 10 ** (music.rms_db / 10))
    db = 10 * np.log10(uniform_filter1d(power, 10) + 1e-10)
    quiet = db < max(-50.0, float(np.percentile(db, 90)) - 24.0)
    speed = uniform_filter1d(np.interp(grid, motion.times, motion.speed), 10)
    moving = speed > max(0.3, 0.3 * float(np.percentile(motion.speed, 75)))
    regions = mask_to_regions(grid, quiet & moving, min_len=min_len, merge_gap=2.0)
    for r in regions:
        r.start, r.end = max(0.0, r.start), min(duration, r.end)
        r.label = "quiet"
    return regions


def choose_tempo(music: MusicAnalysis, motion: MotionAnalysis) -> tuple[float, str]:
    """Tempo for generated beats: the song's, else the dance's own rhythm, else 120."""
    if music.tempo:
        return music.tempo, "music"
    try:
        # Movement has rhythm at several levels (steps, arm hits, phrases); restrict the estimate to
        # a normal dance-music range so we don't prompt for a 180 BPM ballroom beat.
        tempo, _ = librosa.beat.beat_track(
            onset_envelope=motion.hit_envelope, sr=motion.fps, hop_length=1, prior=scipy.stats.uniform(85, 55)
        )
        tempo = float(np.atleast_1d(tempo)[0])
        if 85 <= tempo <= 140:
            return tempo, "dance"
    except Exception:
        pass
    return 120.0, "default"


def fit_beat_line(beats: np.ndarray) -> tuple[float, float]:
    """Least-squares line through beat times: returns (period seconds, time of beat 0).

    librosa's tempo value is quantised (e.g. 117.5 when the song is really 119.6 BPM), which
    drifts by >100 ms over a few bars. Each tracked beat is only off by one analysis frame, so a
    line through all of them recovers the true period and phase to well under a millisecond.
    Missed beats are handled by indexing beats by their nearest whole number of periods.
    """
    gaps = np.diff(beats)
    period = float(np.median(gaps))
    # Number the beats gap by gap (a gap of ~2 periods means a missed beat), so a slightly-off
    # initial period can't accumulate into an off-by-one index over a long song.
    idx = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(gaps / period)))])
    slope, intercept = np.polyfit(idx, beats, 1)
    return float(slope), float(intercept)


def local_beat_line(grid: np.ndarray, start: float, end: float, fallback_bpm: float) -> tuple[float, float]:
    """(period, phase) of the beat grid around [start, end]; phase is within one period."""
    period = 60.0 / fallback_bpm
    near = grid[(grid >= start - 2 * period) & (grid <= end + 2 * period)]
    if len(near) >= 4:
        period, t0 = fit_beat_line(near)
    else:
        t0 = float(near[0]) if len(near) else start
    return period, t0 % period


BEATS_PER_BAR = 4


def beat_numbers(beats: np.ndarray) -> np.ndarray:
    """Number each beat, counting a gap of about two beats as a missed one (as fit_beat_line does)."""
    if len(beats) < 2:
        return np.arange(len(beats))
    gaps = np.diff(beats)
    period = float(np.median(gaps))
    return np.concatenate([[0], np.cumsum(np.maximum(1, np.round(gaps / period)))]).astype(int)


def bar_phase(audio: np.ndarray, sr: int, beats: np.ndarray) -> int:
    """Which beat starts the bars: the position in the bar (0-3, counted with beat_numbers) where
    the low end is heaviest and the harmony changes. 0 when there's too little to judge.

    Tested on 26 Stable Audio beats (which start on a bar line): low-end energy after the beat
    finds the bar start in 17, chord change in 12, the kick-drum onset in only 7 (it peaks on
    beat 4 as often as on the one), so the low end leads and the harmony helps.
    """
    numbers = beat_numbers(beats)
    if len(beats) < 2 * BEATS_PER_BAR:
        return 0
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    y = librosa.resample(mono, orig_sr=sr, target_sr=ANALYSIS_SR) if sr != ANALYSIS_SR else mono
    if np.sqrt(np.mean(y**2)) < 1e-4:
        return 0
    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=ANALYSIS_SR, n_fft=2048)
    bass_energy = spec[(freqs > 30) & (freqs < 150)].sum(axis=0)
    chroma = librosa.feature.chroma_stft(S=spec**2, sr=ANALYSIS_SR)
    frames = np.clip(librosa.time_to_frames(beats, sr=ANALYSIS_SR, hop_length=HOP), 0, spec.shape[1] - 1)
    low = np.log(np.array([bass_energy[f : f + 4].mean() for f in frames]) + 1e-9)
    # Harmonic change at each beat: chroma over the two beats before it vs the two beats after.
    change = np.zeros(len(beats))
    for i in range(2, len(beats) - 2):
        a = chroma[:, frames[i - 2] : frames[i]].mean(axis=1) if frames[i] > frames[i - 2] else None
        b = chroma[:, frames[i] : frames[i + 2]].mean(axis=1) if frames[i + 2] > frames[i] else None
        if a is not None and b is not None:
            change[i] = 1.0 - float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
    score = z(low) + 0.5 * z(change)
    pos = numbers % BEATS_PER_BAR
    means = [float(score[pos == p].mean()) if (pos == p).any() else -np.inf for p in range(BEATS_PER_BAR)]
    return int(np.argmax(means))


def bar_phase_from_hits(beats: np.ndarray, hits: list[Hit]) -> int:
    """With no music, bars start where the dancer hits hardest (they count from the one)."""
    if len(beats) < 2 * BEATS_PER_BAR or not hits:
        return 0
    numbers = beat_numbers(beats)
    t = np.array([h.time for h in hits])
    w = np.array([h.strength for h in hits])
    at_beat = np.array([w[np.abs(t - b) < 0.08].sum() for b in beats])
    pos = numbers % BEATS_PER_BAR
    return int(np.argmax([at_beat[pos == p].mean() if (pos == p).any() else -1 for p in range(BEATS_PER_BAR)]))


def bar_lines(beats: np.ndarray, phase: int) -> np.ndarray:
    """Times of the bar lines (the "one" of each bar)."""
    return beats[beat_numbers(beats) % BEATS_PER_BAR == phase] if len(beats) else beats


def beat_grid(music: MusicAnalysis, tempo: float, duration: float, hits: list[Hit] | None = None) -> np.ndarray:
    """Beat times that generated beats lock onto: the song's beats, or (no music) a grid at
    `tempo` shifted so that its beats land on as many of the dancer's hits as possible."""
    if len(music.beats) >= 4:
        return music.beats
    period = 60.0 / tempo
    phase = 0.0
    if hits:
        t = np.array([h.time for h in hits])
        w = np.array([h.strength for h in hits])
        phases = np.linspace(0, period, 48, endpoint=False)
        dist = (t[None, :] - phases[:, None]) % period
        dist = np.minimum(dist, period - dist)
        phase = float(phases[np.argmax((w * np.exp(-((dist / 0.04) ** 2) / 2)).sum(axis=1))])
    return np.arange(phase, duration + period, period)


@dataclass
class LoopFit:
    audio: np.ndarray  # (n, 2), stretched to the target tempo when possible
    phase: float  # offset of the loop's beats within one beat period, seconds
    measured_bpm: float | None  # tempo the generated loop actually had
    matched: bool  # True if it now plays at the target tempo


def fit_loop_to_tempo(loop: np.ndarray, sr: int, target_bpm: float) -> LoopFit:
    """Time-stretch a generated beat to `target_bpm` and measure where its beats fall."""
    mono = librosa.resample(loop.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)
    env = librosa.onset.onset_strength(y=mono, sr=ANALYSIS_SR, hop_length=HOP)
    try:
        # Look for a tempo near the target (prompted tempo), counting half/double-time readings.
        tempo, beats = librosa.beat.beat_track(
            onset_envelope=env, sr=ANALYSIS_SR, hop_length=HOP, units="time",
            prior=scipy.stats.uniform(target_bpm * 0.7, target_bpm * 0.6),
        )
        tempo = float(np.atleast_1d(tempo)[0])
        if len(beats) >= 4:
            # librosa's tempo is quantised (~1-2%), which drifts ~100 ms within a few bars;
            # a line through the tracked beats gives the loop's real tempo.
            tempo = 60.0 / fit_beat_line(np.asarray(beats, dtype=float))[0]
    except Exception:
        tempo = 0.0
    if tempo <= 0:
        return LoopFit(loop, 0.0, None, False)
    loop_bpm = min((tempo, tempo * 2, tempo / 2), key=lambda t: abs(np.log(target_bpm / t)))
    rate = target_bpm / loop_bpm
    matched = 0.75 <= rate <= 1.33
    if matched and abs(rate - 1) > 0.005:
        # Rubber Band (studio-grade stretching): keeps drum transients sharp, unlike a plain phase vocoder.
        stretched = time_stretch(np.ascontiguousarray(loop.T, dtype=np.float32), sr, float(rate))
        loop = np.ascontiguousarray(np.asarray(stretched).T, dtype=np.float32)
        mono = librosa.resample(loop.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)
        env = librosa.onset.onset_strength(y=mono, sr=ANALYSIS_SR, hop_length=HOP)

    bpm = target_bpm if matched else loop_bpm
    mono = librosa.resample(loop.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)
    return LoopFit(np.ascontiguousarray(loop, dtype=np.float32), beat_phase(mono, bpm), loop_bpm, matched)


def nudge_to_song(loop: np.ndarray, at: float, song: np.ndarray, sr: int, max_shift: float) -> float | None:
    """Fine timing for placing `loop` time `at` at the start of the song segment `song`: the shift
    (seconds, within +-max_shift) at which their onsets line up best, so the generated kicks and
    snares land with the song's. None if the song segment is silent or too short to judge."""
    hop = 128
    to_mono = lambda x: librosa.resample(x.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)  # noqa: E731
    song_m = to_mono(song)
    if len(song_m) < ANALYSIS_SR or np.sqrt(np.mean(song_m**2)) < 10 ** (-40 / 20):
        return None
    a = int(round((at - max_shift) * sr))
    b = int(round((at + len(song) / sr + max_shift) * sr))
    if a < 0 or b > len(loop):
        return None
    e_song = librosa.onset.onset_strength(y=song_m, sr=ANALYSIS_SR, hop_length=hop)
    e_loop = librosa.onset.onset_strength(y=to_mono(loop[a:b]), sr=ANALYSIS_SR, hop_length=hop)
    e_song, e_loop = e_song - e_song.mean(), e_loop - e_loop.mean()
    k = int(round(max_shift * ANALYSIS_SR / hop))
    n = min(len(e_song), len(e_loop) - 2 * k)
    if n < 2 * k:
        return None
    scores = [float(np.dot(e_song[:n], e_loop[j : j + n])) for j in range(2 * k + 1)]
    return (int(np.argmax(scores)) - k) * hop / ANALYSIS_SR


def kick_envelope(mono: np.ndarray) -> np.ndarray:
    """Onset strength in the kick-drum band (< 200 Hz) at ANALYSIS_SR / HOP resolution."""
    return librosa.onset.onset_strength(y=mono, sr=ANALYSIS_SR, hop_length=HOP, n_mels=16, fmax=200)


def beat_phase(mono: np.ndarray, bpm: float) -> float:
    """Offset (seconds, within one beat period) where the beat lands, judged by the kick drum.

    Busy generated beats (hats, offbeat crashes, claps) pull a full-band estimate off the
    downbeat, so the kick band is used, with the full band as a fallback for kick-less loops.
    Circular averaging over the whole loop makes it robust to a missed or extra first beat.
    """
    period = 60.0 / bpm
    env = kick_envelope(mono)
    full = librosa.onset.onset_strength(y=mono, sr=ANALYSIS_SR, hop_length=HOP)
    if env.sum() < 0.05 * full.sum():
        env = full
    times = librosa.frames_to_time(np.arange(len(env)), sr=ANALYSIS_SR, hop_length=HOP)
    vec = np.sum(env * np.exp(2j * np.pi * (times % period) / period))
    return float((np.angle(vec) % (2 * np.pi)) / (2 * np.pi) * period)
