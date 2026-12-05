"""Mixing: trim generated one-shots, place SFX on hits, layer beats, duck the original, limit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .config import SAMPLE_RATE


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20))


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0


@dataclass
class SfxEvent:
    time: float  # where the transient lands, seconds
    audio: np.ndarray  # (n, 2), transient at sample 0
    gain_db: float
    role: str


@dataclass
class Layer:
    start: float  # seconds
    audio: np.ndarray  # (n, 2)
    gain_db: float = 0.0
    fade_in: float = 0.3
    fade_out: float = 0.6
    duck_db: float = 0.0  # how far to pull the original track down underneath
    replace: bool = False  # mute the original underneath entirely (inpainted sections)
    label: str = ""


def prepare_one_shot(audio: np.ndarray, sr: int = SAMPLE_RATE, max_len: float = 2.0) -> np.ndarray:
    """Turn a generated clip into a tight one-shot: transient at sample 0, cut after the first hit."""
    level = np.abs(audio).max(axis=1)
    peak = float(level.max()) if level.size else 0.0
    if peak < 1e-5:
        return np.zeros((int(0.05 * sr), 2), np.float32)
    env = maximum_filter1d(level, size=max(1, int(0.005 * sr)))

    start = int(np.argmax(env > peak * db_to_gain(-30)))
    start = max(0, start - int(0.003 * sr))
    search = env[start : start + int(0.3 * sr)]
    main_peak = start + int(np.argmax(search))

    # Walk 10 ms frames after the main peak: stop when it has died away or a new hit starts.
    frame = int(0.01 * sr)
    seg = env[main_peak : start + int(max_len * sr)]
    n_frames = len(seg) // frame
    end = main_peak + n_frames * frame
    if n_frames:
        frame_db = 20 * np.log10(seg[: n_frames * frame].reshape(n_frames, frame).max(axis=1) / peak + 1e-9)
        running_min = 0.0
        for i, v in enumerate(frame_db):
            running_min = min(running_min, v)
            if v < -40 or (i > 5 and v > running_min + 9 and v > -24):
                end = main_peak + i * frame
                break

    out = audio[start:end].astype(np.float32, copy=True)
    fade = min(len(out) // 4, int(0.03 * sr))
    if fade > 0:
        out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    return out / peak * db_to_gain(-1)


def _fade_shape(n: int, fade_in: int, fade_out: int) -> np.ndarray:
    shape = np.ones(n, np.float32)
    fade_in, fade_out = min(fade_in, n // 2), min(fade_out, n // 2)
    if fade_in:
        shape[:fade_in] = np.linspace(0, 1, fade_in)
    if fade_out:
        shape[n - fade_out :] = np.minimum(shape[n - fade_out :], np.linspace(1, 0, fade_out))
    return shape


def render_mix(
    base: np.ndarray,
    events: list[SfxEvent],
    layers: list[Layer],
    sr: int = SAMPLE_RATE,
    sfx_duck_db: float = 4.0,
) -> np.ndarray:
    n = len(base)
    base_gain = np.ones(n, np.float32)
    bus = np.zeros_like(base, dtype=np.float32)

    for layer in layers:
        start = int(round(layer.start * sr))
        audio = layer.audio * db_to_gain(layer.gain_db)
        if start < 0:
            audio, start = audio[-start:], 0
        audio = audio[: max(0, n - start)]
        if len(audio) == 0:
            continue
        shape = _fade_shape(len(audio), int(layer.fade_in * sr), int(layer.fade_out * sr))
        bus[start : start + len(audio)] += audio * shape[:, None]
        target = 0.0 if layer.replace else db_to_gain(-abs(layer.duck_db))
        if target < 1.0:
            duck = 1.0 - (1.0 - target) * shape
            base_gain[start : start + len(audio)] = np.minimum(base_gain[start : start + len(audio)], duck)

    pre, post = int(0.01 * sr), int(0.15 * sr)
    duck_shape = 1.0 - (1.0 - db_to_gain(-sfx_duck_db)) * _fade_shape(pre + post, pre, int(0.1 * sr))
    for ev in events:
        start = int(round(ev.time * sr))
        if start >= n or start < 0:
            continue
        audio = ev.audio[: n - start] * db_to_gain(ev.gain_db)
        bus[start : start + len(audio)] += audio
        if sfx_duck_db > 0:
            a, b = max(0, start - pre), min(n, start + post)
            base_gain[a:b] = np.minimum(base_gain[a:b], duck_shape[a - (start - pre) : b - (start - pre)])

    return limit(base * base_gain[:, None] + bus, sr=sr)


def limit(x: np.ndarray, ceiling: float = 0.97, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Simple brick-wall limiter so stacked layers never clip."""
    level = np.abs(x).max(axis=1)
    if level.max() <= ceiling:
        return x.astype(np.float32)
    win = max(1, int(0.005 * sr))
    env = maximum_filter1d(level, size=2 * win + 1)
    gain = uniform_filter1d(np.minimum(1.0, ceiling / np.maximum(env, 1e-9)), size=win)
    return np.clip(x * gain[:, None], -1.0, 1.0).astype(np.float32)


def match_level(audio: np.ndarray, target_rms: float, max_gain_db: float = 18.0) -> np.ndarray:
    current = rms(audio)
    if current < 1e-6 or target_rms <= 0:
        return audio
    gain = min(target_rms / current, db_to_gain(max_gain_db))
    return (audio * gain).astype(np.float32)
