"""Stage-ready output: clean up the generated audio, master to a loudness target, true-peak limit.

Loudness is measured in LUFS (ITU-R BS.1770, the standard broadcasters and streaming services
use), and peaks are measured as true peak (between samples, 4x oversampled), which is what
keeps a PA, a laptop DAC or a later MP3/AAC encode from clipping.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyloudnorm
from pedalboard import Compressor, HighpassFilter, Pedalboard, PeakFilter
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import resample_poly

from .config import SAMPLE_RATE

LOUDNESS_TARGETS = {
    "reference": -14.0,  # streaming / rehearsal reference
    "stage": -11.0,  # performance playback through a PA
    "loud": -9.0,  # club / battle: loud and dense
}
TRUE_PEAK_CEILING = -1.0  # dBTP
MAX_REDUCTION_DB = 8.0  # beyond this much peak limiting, drums audibly lose their punch


@dataclass
class MasterInfo:
    loudness_lufs: float | None
    true_peak_db: float
    gain_db: float
    max_reduction_db: float  # most the limiter had to turn down a peak
    # Per-sample gain the master applied (loudness gain x limiter), so a stem of the same mix
    # (e.g. the generated-only file) can be given exactly the same treatment.
    curve: np.ndarray | None = field(default=None, repr=False)


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def true_peak_db(x: np.ndarray) -> float:
    """Peak level between samples (4x oversampled), dBTP."""
    if x.size == 0:
        return -120.0
    return _db(float(np.abs(resample_poly(x, 4, 1, axis=0)).max()))


def loudness_lufs(x: np.ndarray, sr: int = SAMPLE_RATE) -> float | None:
    if len(x) < int(0.5 * sr):
        return None
    value = pyloudnorm.Meter(sr).integrated_loudness(np.asarray(x, dtype=np.float64))
    return float(value) if np.isfinite(value) else None


def match_loudness(audio: np.ndarray, target_lufs: float, sr: int = SAMPLE_RATE, max_gain_db: float = 18.0) -> np.ndarray:
    """Set audio to a perceived loudness (LUFS). Unlike matching raw energy (RMS), this weighs
    frequencies the way ears do, so a bass-heavy beat isn't left sounding quieter than it measures."""
    current = loudness_lufs(audio, sr)
    if current is None:
        return audio
    gain = float(np.clip(target_lufs - current, -max_gain_db, max_gain_db))
    return (audio * 10 ** (gain / 20)).astype(np.float32)


def hit_loudness(audio: np.ndarray, sr: int = SAMPLE_RATE) -> float | None:
    """Momentary loudness (LUFS over 400 ms) of a short hit: how loud it sounds as it lands."""
    n = int(0.4 * sr)
    x = audio[:n] if len(audio) >= n else np.pad(audio, ((0, n - len(audio)), (0, 0)))
    value = pyloudnorm.Meter(sr, block_size=0.4).integrated_loudness(np.asarray(x, dtype=np.float64))
    return float(value) if np.isfinite(value) else None


def polish_generated(audio: np.ndarray, sr: int = SAMPLE_RATE, carve_vocals: bool = False) -> np.ndarray:
    """Clean up generated audio before it meets the song.

    - 30 Hz high-pass: removes sub-sonic rumble that eats PA headroom without being heard;
    - gentle 2:1 glue compression on peaks only, so the generated parts sit as one;
    - optional 2.5 kHz dip so a lead vocal underneath stays intelligible.
    """
    if audio.size == 0 or np.abs(audio).max() < 1e-6:
        return audio
    active = audio[np.abs(audio).max(axis=1) > 1e-4]
    rms_db = _db(float(np.sqrt(np.mean(np.square(active))))) if active.size else -40.0
    chain = [HighpassFilter(cutoff_frequency_hz=30), Compressor(threshold_db=rms_db + 6, ratio=2, attack_ms=15, release_ms=150)]
    if carve_vocals:
        chain.append(PeakFilter(cutoff_frequency_hz=2500, gain_db=-3.5, q=0.8))
    out = Pedalboard(chain)(np.ascontiguousarray(audio.T, dtype=np.float32), sr)
    return np.ascontiguousarray(out.T, dtype=np.float32)


def glue_mix(mix: np.ndarray, sr: int = SAMPLE_RATE, dense: bool = False) -> np.ndarray:
    """Bus compression for a mix that is all generated (a new track, no song under it).

    A song brings its own mastering, so its peaks sit ~8-9 dB above its loudness; raw generated
    drums and SFX sit ~15 dB above, and the final limiter can't make up that much without
    squashing them (a measured new track mastered for stage reached -14 LUFS of -11 at the
    limiter's 8 dB cap). 3:1 from 3 dB under the mix's RMS, fast enough to catch a kick, brings
    it to about -12 LUFS with half the limiting.
    """
    active = mix[np.abs(mix).max(axis=1) > 1e-4]
    if not active.size:
        return mix
    rms_db = _db(float(np.sqrt(np.mean(np.square(active)))))
    stages = [Compressor(threshold_db=rms_db - 3, ratio=3, attack_ms=5, release_ms=120)]
    if dense:
        # Bold/experimental put a sound effect on nearly every move: dozens more transients, and the
        # limiter alone left a new track at -14.8 LUFS of -11 (measured). A second, fast stage on the
        # peaks the first lets through brings it to about -11.7.
        stages.append(Compressor(threshold_db=rms_db - 3, ratio=4, attack_ms=1, release_ms=80))
    out = Pedalboard(stages)(np.ascontiguousarray(mix.T, dtype=np.float32), sr)
    return np.ascontiguousarray(out.T, dtype=np.float32)


def limiter_gain(
    x: np.ndarray, sr: int = SAMPLE_RATE, ceiling_db: float = TRUE_PEAK_CEILING,
    lookahead_ms: float = 5.0, release_ms: float = 80.0,
) -> np.ndarray:
    """Per-sample gain (<= 1) of a look-ahead peak limiter that keeps `x` under `ceiling_db`.

    Gain drops ahead of each peak and recovers over `release_ms`, so it's transparent on
    occasional peaks (no distortion from riding the gain at audio rate).
    """
    target = 10 ** ((ceiling_db - 0.3) / 20)  # 0.3 dB margin for inter-sample peaks
    level = np.abs(x).max(axis=1)
    if level.size == 0 or level.max() <= target:
        return np.ones(len(x), np.float32)
    la = max(1, int(lookahead_ms / 1000 * sr))
    need = np.minimum(1.0, target / np.maximum(maximum_filter1d(level, size=2 * la + 1), 1e-12))

    # Work in 1 ms blocks: instant attack (block minimum), exponential release between blocks.
    blk = max(1, int(0.001 * sr))
    nb = int(np.ceil(len(need) / blk))
    padded = np.pad(need, (0, nb * blk - len(need)), constant_values=1.0)
    block_need = minimum_filter1d(padded.reshape(nb, blk).min(axis=1), size=3)
    rel = np.exp(-1.0 / max(1.0, release_ms))  # per 1 ms block
    gain_blocks = np.empty(nb)
    g = 1.0
    for i, want in enumerate(block_need):
        g = want if want < g else want + (g - want) * rel
        gain_blocks[i] = g
    gain = np.interp(np.arange(len(need)), np.arange(nb) * blk + blk / 2, gain_blocks)
    gain = np.minimum(gain, need)  # never let a peak through between block centres
    # `need` steps from one sample to the next, and a gain that steps splatters clicks and fizz
    # right up the spectrum. Ease each step over ~1 ms: two box averages over the minimum of
    # their reach, which can only ever come out at or below the curve, so no peak gets through.
    k = max(1, int(0.0005 * sr))
    eased = minimum_filter1d(gain, size=4 * k + 1, mode="nearest")
    eased = uniform_filter1d(uniform_filter1d(eased, size=2 * k + 1, mode="nearest"), size=2 * k + 1, mode="nearest")
    return np.minimum(eased, gain).astype(np.float32)


def limit_true_peak(
    x: np.ndarray, sr: int = SAMPLE_RATE, ceiling_db: float = TRUE_PEAK_CEILING
) -> tuple[np.ndarray, float]:
    """Peak-limit `x`. Returns (limited audio, max gain reduction in dB)."""
    gain = limiter_gain(x, sr, ceiling_db)
    return (x * gain[:, None]).astype(np.float32), -_db(float(gain.min()))


def master(
    mix: np.ndarray, sr: int = SAMPLE_RATE, target_lufs: float | None = None, ceiling_db: float = TRUE_PEAK_CEILING
) -> tuple[np.ndarray, MasterInfo]:
    """Gain to `target_lufs` (if given), then true-peak limit to `ceiling_db`."""
    src = mix.astype(np.float32)
    gain_db = 0.0

    def run(db: float) -> tuple[np.ndarray, np.ndarray]:
        scaled = src * 10 ** (db / 20)
        g = limiter_gain(scaled, sr, ceiling_db)
        x = (scaled * g[:, None]).astype(np.float32)
        over = true_peak_db(x) - ceiling_db
        if over > 0:
            # Inter-sample peaks the limiter's margin didn't cover (dense, lined-up transients):
            # limit those peaks harder rather than trim the whole mix afterwards, which cost a
            # measured new track 1.3 dB of loudness (-12.5 LUFS of -11).
            g = limiter_gain(scaled, sr, ceiling_db - over - 0.1)
            x = (scaled * g[:, None]).astype(np.float32)
        return x, g

    x, g = run(0.0)
    if target_lufs is not None and loudness_lufs(src, sr) is not None:
        # Limiting takes some loudness back, so re-measure and re-gain from the source until
        # the limited result lands on target (but never crush peaks by more than MAX_REDUCTION_DB).
        gain_db = float(np.clip(target_lufs - loudness_lufs(src, sr), -24, 24))
        for _ in range(4):
            x, g = run(gain_db)
            err = target_lufs - (loudness_lufs(x, sr) or target_lufs)
            if abs(err) < 0.2 or (err > 0 and -_db(float(g.min())) >= MAX_REDUCTION_DB):
                break
            gain_db = float(np.clip(gain_db + err, -24, 24))
        reduction = -_db(float(g.min()))
        if reduction > MAX_REDUCTION_DB:  # back off: a little quieter beats audibly squashed
            gain_db -= reduction - MAX_REDUCTION_DB
            x, g = run(gain_db)
    curve = g * np.float32(10 ** (gain_db / 20))
    tp = true_peak_db(x)
    if tp > ceiling_db:  # rare: a fast inter-sample peak the margin didn't cover
        trim = 10 ** ((ceiling_db - tp) / 20)
        x, curve = (x * trim).astype(np.float32), curve * np.float32(trim)
        tp = true_peak_db(x)
    return x, MasterInfo(loudness_lufs(x, sr), tp, gain_db, -_db(float(g.min())), curve)
