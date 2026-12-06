"""Mixing: trim generated one-shots, place SFX on hits, layer beats, turn parts of the original down."""

from __future__ import annotations

from dataclasses import dataclass, field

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
    sound_id: str = ""  # which palette sound this is (the studio can swap or regenerate it)
    variant: int = 0  # which pitch variant of that sound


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
    stem_db: dict[str, float] | None = None  # per-stem levels underneath (from the auto-mixer); overrides duck_db
    # How it was made, so the studio can regenerate it: prompt, the span it covers, its loudness target.
    prompt: str = ""
    span: tuple[float, float] | None = None
    level_lufs: float | None = None
    meta: dict = field(default_factory=dict)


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
    # A 2 ms fade-in where the clip is cut (3 ms before the hit): cutting into the waveform
    # leaves a step, a faint click with energy right up to 22 kHz.
    lead = min(len(out) // 4, int(0.002 * sr), max(0, main_peak - start))
    if lead > 1:
        out[:lead] *= (0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, lead, dtype=np.float32)))[:, None]
    fade = min(len(out) // 4, int(0.03 * sr))
    if fade > 0:
        out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    return out / peak * db_to_gain(-1)


def one_shot_problem(audio: np.ndarray, role: str, sr: int = SAMPLE_RATE) -> str | None:
    """Why a generated one-shot won't sound good as a hit, or None if it's fine.

    Catches the two failures that turn a set of hits into noise: a cymbal-like wash (the high
    frequencies keep ringing long after the hit) and harshness (most of what the ear hears is
    above 5 kHz). Finger snaps and ticks are allowed to be bright; big hits aren't.
    """
    import librosa

    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if mono.size < 2048 or np.abs(mono).max() < 1e-3:
        return "came back silent"
    spec = np.abs(librosa.stft(mono, n_fft=2048, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    high = spec[freqs > 5000].sum(axis=0)
    peak = int(high.argmax())
    quiet = np.flatnonzero(high[peak:] < high[peak] * 1e-3)
    ring = (quiet[0] if quiet.size else len(high) - peak) * 256 / sr
    weighted = spec * librosa.db_to_power(librosa.A_weighting(freqs))[:, None]
    bright = weighted[freqs > 5000].sum() / (weighted.sum() + 1e-12)
    if role in ("impact", "accent") and ring > 0.45:
        return f"cymbal-like wash (high frequencies ring for {ring:.1f} s after the hit)"
    if bright > (0.7 if role == "tick" else 0.35):
        return f"harsh ({bright:.0%} of what you hear is above 5 kHz)"
    return None


def attack_time(audio: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Seconds from the start of a one-shot until it first reaches half its peak level."""
    level = np.abs(audio).max(axis=1)
    if level.size == 0 or level.max() <= 0:
        return 0.0
    return float(np.argmax(level >= 0.5 * level.max())) / sr


def _fade_shape(n: int, fade_in: int, fade_out: int) -> np.ndarray:
    """Gain curve with equal-power (quarter-sine) fades. Where a generated part fades in as the
    original dips (or back), the two together hold their loudness through the change instead of
    sagging in the middle, and it eases into full level rather than arriving at a corner."""
    shape = np.ones(n, np.float32)
    fade_in, fade_out = min(fade_in, n // 2), min(fade_out, n // 2)
    if fade_in:
        shape[:fade_in] = np.sin(0.5 * np.pi * np.linspace(0, 1, fade_in))
    if fade_out:
        shape[n - fade_out :] = np.minimum(shape[n - fade_out :], np.cos(0.5 * np.pi * np.linspace(0, 1, fade_out)))
    return shape


def render_mix(
    base: np.ndarray,
    events: list[SfxEvent],
    layers: list[Layer],
    sr: int = SAMPLE_RATE,
    sfx_duck_db: float = 4.0,
    stems: dict[str, np.ndarray] | None = None,
    protect: tuple[str, ...] = ("vocals",),
    track_db: dict[str, float] | None = None,
    cuts: list[tuple[float, float]] | None = None,
    cut_style: str = "cut",
) -> tuple[np.ndarray, np.ndarray]:
    """Mix generated audio over the original. Returns (mix, generated-only bus); no limiting.

    With `stems` (the original split by Demucs), each part of the song gets its own level curve
    and the mix is `base + sum(stem * (gain - 1))`: only the change is added, so wherever every
    gain is 1 the original comes through bit-for-bit. Parts in `protect` are never ducked under
    sound effects. Without stems the whole song is ducked as one.

    `track_db` sets a fixed level per part of the original ("mix" when there are no stems), on top
    of the ducking: the studio's track faders. Below -90 dB a part is muted.

    `cuts` are freezes: spans where the music (the song and the generated beats) stops while the
    sound effects play on, so the hit lands into silence (see `cut_music`).
    """
    n = len(base)
    names = list(stems) if stems else ["mix"]
    gains = {k: np.ones(n, np.float32) for k in names}
    bus = np.zeros_like(base, dtype=np.float32)  # generated music: beats, fills, inpainted parts
    sfx = np.zeros_like(base, dtype=np.float32)  # sound effects, kept apart so a freeze cut leaves them

    def duck(k: str, a: int, curve: np.ndarray) -> None:
        gains[k][a : a + len(curve)] = np.minimum(gains[k][a : a + len(curve)], curve)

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
        for k in names:
            if stems and layer.stem_db is not None:
                target = db_to_gain(layer.stem_db.get(k, 0.0)) if layer.stem_db.get(k, 0.0) > -90 else 0.0
            elif layer.replace:
                target = 0.0
            else:
                target = db_to_gain(-abs(layer.duck_db))
            if target != 1.0:
                # The complement of the layer's fade in power, not amplitude: as the layer fades
                # in (sin), what it replaces fades out (towards cos), so the two together hold
                # their loudness through the change. 1 - shape would leave a 2-3 dB hole midway.
                duck(k, start, np.sqrt(np.maximum(0.0, 1.0 - (1.0 - target**2) * shape**2)).astype(np.float32))

    pre, post = int(0.01 * sr), int(0.15 * sr)
    duck_shape = 1.0 - (1.0 - db_to_gain(-sfx_duck_db)) * _fade_shape(pre + post, pre, int(0.1 * sr))
    for ev in events:
        start = int(round(ev.time * sr))
        if start >= n or start < 0:
            continue
        audio = ev.audio[: n - start] * db_to_gain(ev.gain_db)
        sfx[start : start + len(audio)] += audio
        if sfx_duck_db > 0:
            a, b = max(0, start - pre), min(n, start + post)
            for k in names:
                if not (stems and k in protect):
                    duck(k, a, duck_shape[a - (start - pre) : b - (start - pre)])

    for k, db in (track_db or {}).items():
        if k in gains and db != 0.0:
            gains[k] *= np.float32(0.0 if db <= -90 else db_to_gain(db))

    if not stems:
        music = (base * gains["mix"][:, None] + bus).astype(np.float32)
    else:
        music = (base + bus).astype(np.float32)
        for k in names:
            changed = gains[k] != 1.0
            if changed.any():
                idx = np.flatnonzero(changed)
                a, b = idx[0], idx[-1] + 1
                music[a:b] += stems[k][a:b] * (gains[k][a:b] - 1.0)[:, None]
    if cuts:
        music, bus = cut_music(music, cuts, sr, cut_style), cut_music(bus, cuts, sr, cut_style)
    return music + sfx, bus + sfx


CUT_HOLD = 0.04  # seconds the music plays on after the freeze hit, so the hit itself lands, then a 40 ms drop
TAPE_STOP = 0.5  # seconds for the music to wind down to a stop, like a turntable losing power


def cut_music(
    x: np.ndarray, cuts: list[tuple[float, float]], sr: int = SAMPLE_RATE, style: str = "cut"
) -> np.ndarray:
    """Silence `x` over each (start, end) span: the music stops when the dancer freezes and comes
    back when they move. It keeps running underneath, so it comes back exactly where the dance is.

    "cut" lets the hit land and drops out 40 ms later; "tapestop" winds the music down from the hit
    (slower and lower until it stops). Either way it snaps back in over 12 ms, without a click.
    """
    out = x.astype(np.float32, copy=True)
    n = len(out)
    for start, end in cuts:
        a, b = max(0, int(round(start * sr))), min(n, int(round(end * sr)))
        if b - a < int(0.1 * sr):
            continue
        if style == "tapestop":
            d = min(int(TAPE_STOP * sr), b - a)
            t = np.arange(d, dtype=np.float64)
            read = a + t - t * t / (2.0 * d)  # playback slows steadily from full speed to a stop
            i0 = np.minimum(read.astype(np.int64), n - 1)
            i1 = np.minimum(i0 + 1, n - 1)
            frac = (read - i0).astype(np.float32)[:, None]
            wound = x[i0] * (1.0 - frac) + x[i1] * frac
            tail = max(1, d // 3)  # it fades out over the last third, as it gets too slow to hear
            wound[-tail:] *= np.cos(0.5 * np.pi * np.linspace(0, 1, tail, dtype=np.float32))[:, None]
            out[a : a + d] = wound
            silent = a + d
        else:
            hold = min(int(CUT_HOLD * sr), (b - a) // 2)
            drop = min(int(0.04 * sr), b - a - hold)
            out[a + hold : a + hold + drop] *= np.cos(0.5 * np.pi * np.linspace(0, 1, drop, dtype=np.float32))[:, None]
            silent = a + hold + drop
        out[silent:b] = 0.0
        back = min(int(0.012 * sr), n - b)
        if back > 0:
            out[b : b + back] *= np.sin(0.5 * np.pi * np.linspace(0, 1, back, dtype=np.float32))[:, None]
    return out


def restrict_to_regions(
    edited: np.ndarray, original: np.ndarray, regions: list[tuple[float, float]], sr: int = SAMPLE_RATE,
    ramp: float = 0.05,
) -> np.ndarray:
    """Keep `edited` only inside `regions` and the untouched `original` everywhere else.

    Each region fades from the original into the edit over `ramp` seconds just inside its
    edges, so there's no click and not a single sample outside the region changes.
    """
    n = min(len(edited), len(original))
    weight = np.zeros(n, np.float32)
    for start, end in regions:
        a, b = max(0, int(round(start * sr))), min(n, int(round(end * sr)))
        if b > a:
            r = int(ramp * sr)
            weight[a:b] = np.maximum(weight[a:b], _fade_shape(b - a, r, r))
    w = weight[:, None]
    return (original[:n] * (1.0 - w) + edited[:n] * w).astype(np.float32)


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
