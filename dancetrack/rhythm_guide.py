"""Rhythm guides for Stable Audio 3's audio-to-audio: the movement shapes the music directly.

A guide is a rough drum track over a span of the video, sent to Stable Audio with the style
prompt. Audio-to-audio keeps the guide's timing and replaces its sound, so the generated beat
hits where the guide does:

- "dancer": built from the dancer's own hits. Legs hit a kick, arms a snare, the body both; the
  harder the move, the louder the drum. A quiet kick on each bar line and a hat on every beat keep
  the song's tempo audible, so the model hears a groove, not random hits.
- "recording": a rhythm the producer beatboxed, clapped or tapped into the mic. It's stretched to
  the song's tempo and looped from the bar line, so their pattern drives the beat.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from .config import SAMPLE_RATE
from .media import load_audio
from .music import BEATS_PER_BAR, fit_loop_to_tempo, local_beat_line

GUIDE_KINDS = ("off", "dancer", "recording")
# Stable Audio's audio-to-audio strength: 0 gives the input back, 1 ignores it. A guide made of rough
# drums needs most of its sound replaced but its timing kept. Measured with Stable Audio 3 on a dancer
# guide (share of the dancer's off-beat hits kept / spectrogram likeness to the guide): 0.9 kept 11%
# (it ignored the guide and played its own groove), 0.725 kept 89% / 0.57, 0.55 kept 100% / 0.78
# (mostly the guide's own synth drums). So the slider stays inside the range that follows the dance.
LOOSE_STRENGTH, TIGHT_STRENGTH = 0.75, 0.6


class GuideError(RuntimeError):
    pass


def strength_for(follow: float) -> float:
    """'How tightly to follow the guide' (0 loose .. 1 tight) as Stable Audio's strength."""
    f = float(np.clip(follow, 0.0, 1.0))
    return round(LOOSE_STRENGTH + (TIGHT_STRENGTH - LOOSE_STRENGTH) * f, 3)


# --------------------------------------------------------------------------- drum voices


def _env(n: int, decay: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n) / sr
    return t, np.exp(-t * decay)


def _kick(sr: int) -> np.ndarray:
    t, env = _env(int(0.35 * sr), 11, sr)
    freq = 50 + 110 * np.exp(-t * 35)
    return (np.sin(2 * np.pi * np.cumsum(freq) / sr) * env).astype(np.float32)


def _snare(sr: int, rng: np.random.Generator) -> np.ndarray:
    t, env = _env(int(0.25 * sr), 22, sr)
    noise = sosfilt(butter(2, [1200, 6000], "bandpass", fs=sr, output="sos"), rng.normal(size=len(t)))
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 40)
    return (0.55 * noise * env + 0.5 * body).astype(np.float32)


def _hat(sr: int, rng: np.random.Generator) -> np.ndarray:
    t, env = _env(int(0.05 * sr), 90, sr)
    noise = sosfilt(butter(4, 7500, "highpass", fs=sr, output="sos"), rng.normal(size=len(t)))
    return (noise * env).astype(np.float32)


def _add(out: np.ndarray, sound: np.ndarray, at: float, gain: float, sr: int) -> None:
    i = int(round(at * sr))
    if i >= len(out) or i + len(sound) <= 0:
        return
    s0 = max(0, -i)
    i = max(0, i)
    j = min(len(out), i + len(sound) - s0)
    out[i:j] += gain * sound[s0 : s0 + j - i]


def _beats(analysis, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    """The song's beats and bar lines over [start, end], extended past the tracked grid if needed."""
    period, phase = local_beat_line(analysis.grid, start, end, analysis.tempo)
    grid = np.asarray(analysis.grid, dtype=float)
    bars = np.asarray(analysis.bars, dtype=float)
    first = phase + period * np.ceil((start - phase) / period)
    line = np.arange(first, end, period)
    beats = grid[(grid >= start) & (grid < end)]
    if len(beats) < 0.8 * len(line):  # the tracked grid doesn't cover the span: use the beat line
        beats = line
    elif len(beats) and beats[-1] < end - period:  # extend past the last tracked beat
        beats = np.concatenate([beats, np.arange(beats[-1] + period, end, period)])
    if len(bars):
        b_period = BEATS_PER_BAR * period
        k0 = np.ceil((start - bars[0]) / b_period)
        extra = bars[0] + b_period * np.arange(k0, k0 + int((end - start) / b_period) + 2)
        bar_lines = np.unique(np.concatenate([bars[(bars >= start) & (bars < end)],
                                              extra[(extra >= start) & (extra < end) & (extra > bars[-1])]]))
    else:
        bar_lines = beats[::BEATS_PER_BAR]
    return beats, bar_lines


# --------------------------------------------------------------------------- guides


def dancer_guide(analysis, start: float, end: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """A rough drum track of the dancer's hits over [start, end] (stereo, `sr`)."""
    rng = np.random.default_rng(zlib.crc32(f"{start:.3f}-{end:.3f}".encode()))
    n = int(round((end - start) * sr))
    out = np.zeros(n, np.float32)
    kick, snare, hat = _kick(sr), _snare(sr, rng), _hat(sr, rng)
    beats, bars = _beats(analysis, start, end)
    for b in bars:  # the pulse: quiet, so the dancer's hits are what the model follows
        _add(out, kick, b - start, 0.25, sr)
    for b in beats:
        _add(out, hat, b - start, 0.12, sr)
    for h in analysis.hits:
        if not (start <= h.time < end):
            continue
        g = 0.45 + 0.55 * float(np.clip(h.strength, 0, 1))
        if h.body_part == "legs":
            _add(out, kick, h.time - start, g, sr)
        elif h.body_part == "arms":
            _add(out, snare, h.time - start, g, sr)
        else:
            _add(out, kick, h.time - start, 0.8 * g, sr)
            _add(out, snare, h.time - start, 0.6 * g, sr)
    peak = float(np.abs(out).max())
    if peak > 0:
        out *= 0.8 / peak
    return np.stack([out, out], axis=1)


def recording_guide(path: str | Path, analysis, start: float, end: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """The producer's recorded rhythm at the song's tempo, looped from the bar line over [start, end]."""
    try:
        raw = load_audio(path, sr)
    except Exception as e:  # noqa: BLE001
        raise GuideError(f"Couldn't read the recording ({type(e).__name__}).") from e
    mono = raw.mean(axis=1)
    loud = np.flatnonzero(np.abs(mono) > 0.05 * (np.abs(mono).max() + 1e-9))
    if len(loud) == 0 or (loud[-1] - loud[0]) / sr < 1.0:
        raise GuideError("The recording is empty or too short: record at least a bar of rhythm.")
    raw = raw[max(0, loud[0] - int(0.02 * sr)) : loud[-1] + int(0.2 * sr)]
    period, _ = local_beat_line(analysis.grid, start, end, analysis.tempo)
    fit = fit_loop_to_tempo(raw, sr, 60.0 / period)
    loop = fit.audio
    # Start the pattern on its first sound (people start on the one) and keep whole bars, so it loops in time.
    import librosa

    starts = librosa.onset.onset_detect(y=loop.mean(axis=1), sr=sr, units="time", backtrack=True)
    first = float(starts[0]) if len(starts) and starts[0] < period else 0.0
    bar_len = BEATS_PER_BAR * period
    bars_avail = int((len(loop) / sr - first) / bar_len)
    if bars_avail >= 1:
        loop = loop[int(first * sr) : int((first + bars_avail * bar_len) * sr)]
    else:  # under a bar: pad it to one
        loop = np.pad(loop[int(first * sr):], ((0, max(0, int(bar_len * sr) - len(loop[int(first * sr):]))), (0, 0)))
    n = int(round((end - start) * sr))
    out = np.zeros((n, 2), np.float32)
    _, bars = _beats(analysis, start, end)
    t0 = float(bars[0]) if len(bars) else start
    t0 -= bar_len * np.ceil((t0 - start) / bar_len)  # back up whole bars to cover the span's start
    t = t0
    while t < end:
        i = int(round((t - start) * sr))
        a, b = max(0, -i), min(len(loop), n - i)
        if b > a:
            out[i + a : i + b] += loop[a:b]
        t += len(loop) / sr
    peak = float(np.abs(out).max())
    if peak > 0:
        out *= 0.8 / peak
    return out


def build_guide(analysis, kind: str, recording: str | None, start: float, end: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    if kind == "dancer":
        return dancer_guide(analysis, start, end, sr)
    if kind == "recording":
        if not recording:
            raise GuideError("Record or upload a rhythm first, or choose the dancer's hits as the guide.")
        return recording_guide(recording, analysis, start, end, sr)
    raise GuideError(f"Unknown rhythm guide {kind!r}.")
