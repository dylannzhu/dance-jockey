"""Auto-mixer: decides how loud each part of the original song stays under generated audio.

After Demucs splits the song into vocals / drums / bass / other, this looks at every section
where a generated beat comes in and measures how much each original part would clash with it:

- spectral overlap: how much of a part's energy sits in the same frequency bands as the
  generated audio (two sounds in the same band mask each other and turn to mud);
- rhythmic clash (drums): whether the original drum hits line up with the generated ones;
- presence: a part that's barely there isn't worth touching.

Then it applies mixing-engineer rules: the lead vocal is protected (kept at full level, with
room carved for it in the generated audio), the original drums give way to the new beat, and
bass and melody are pulled down only as far as their clash requires. Every decision comes
with the measurement behind it, so the report can explain the mix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np

from .config import ANALYSIS_SR
from .stems import STEMS

# Frequency bands (Hz) the clash is measured in: sub, bass, low-mid, mid, presence, brilliance, air.
BAND_EDGES = np.array([20, 60, 150, 400, 1000, 2500, 6000, 16000])
VOCAL_PRESENT_DB = -20.0  # vocal stem within 20 dB of the full mix counts as a vocal
BARELY_THERE_DB = -28.0  # quieter than this relative to the mix: leave the part alone


@dataclass
class StemDecision:
    gain_db: float
    reason: str


@dataclass
class SectionMix:
    start: float
    end: float
    label: str
    decisions: dict[str, StemDecision] = field(default_factory=dict)
    carve_vocals: bool = False  # dip the generated audio where the voice sits (~1-4 kHz)


def band_profile(audio: np.ndarray, sr: int) -> np.ndarray:
    """Share of the audio's energy in each band (sums to 1)."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if len(mono) < 4096:
        return np.full(len(BAND_EDGES) - 1, 1.0 / (len(BAND_EDGES) - 1))
    spec = np.abs(librosa.stft(mono, n_fft=4096, hop_length=2048)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    power = spec.mean(axis=1)
    bands = np.array([power[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:])])
    return bands / (bands.sum() + 1e-12)


def _power_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x)) + 1e-12))


def _onset_env(x: np.ndarray, sr: int) -> np.ndarray:
    mono = librosa.resample(x.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)
    return librosa.onset.onset_strength(y=mono, sr=ANALYSIS_SR, hop_length=256)


def rhythmic_agreement(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    """Correlation (0..1) of two parts' onset envelopes: 1 = they hit at the same moments."""
    ea, eb = _onset_env(a, sr), _onset_env(b, sr)
    n = min(len(ea), len(eb))
    if n < 8:
        return 0.0
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    denom = np.sqrt((ea**2).sum() * (eb**2).sum()) + 1e-12
    return float(max(0.0, (ea * eb).sum() / denom))


def decide_section(
    stems: dict[str, np.ndarray],
    generated: np.ndarray,
    start: float,
    end: float,
    sr: int,
    label: str = "",
    manual_db: dict[str, float] | None = None,
    drums_only: bool = False,
    mode: str = "",
) -> SectionMix:
    """Pick a level for every stem in [start, end], under `generated` (the new audio in that span).

    `drums_only`: the new audio is drums and percussion only (a style beat over a song), so it
    replaces the song's drums and nothing else: the bass line, chords and melody carry on, the bass
    a little lower to make room for the new kick.

    `mode` "remix": the new audio is a full instrumental in the dance's style, so the song switches
    style here: its vocal carries on on top, its drums, bass and chords are replaced. "switch": the
    vocal is replaced too.
    """
    a, b = int(start * sr), int(end * sr)
    parts = {s: stems[s][a:b] for s in STEMS}
    mix = sum(parts.values())
    gen = generated[: b - a]
    result = SectionMix(start, end, label)
    mix_db = _power_db(mix)
    vocal_rel = _power_db(parts["vocals"]) - mix_db
    result.carve_vocals = vocal_rel > VOCAL_PRESENT_DB

    if manual_db is not None:
        for s in STEMS:
            result.decisions[s] = StemDecision(float(manual_db.get(s, 0.0)), "set manually")
        return result

    if mode in ("remix", "switch"):
        what = label or "new music"
        for s in STEMS:
            rel = _power_db(parts[s]) - mix_db
            if s == "vocals" and mode == "remix" and rel >= BARELY_THERE_DB:
                why = (f"the song's vocal ({rel:.0f} dB vs the mix) carries on over the {what}, which is dipped "
                       "around 2.5 kHz to make room" if result.carve_vocals
                       else f"the song's vocal-range sound ({rel:.0f} dB vs the mix) carries on over the {what}")
                result.decisions[s] = StemDecision(0.0, why)
            elif s == "vocals" and mode == "remix":
                result.decisions[s] = StemDecision(-120.0, f"no vocal to speak of here ({rel:.0f} dB under the mix), so it goes with the rest")
            else:
                result.decisions[s] = StemDecision(-120.0, f"the song switches to the {what} here, so its own {s} make way"
                                                   if s != "other" else f"the song switches to the {what} here, so its own chords and melody make way")
        return result

    gen_profile = band_profile(gen, sr)
    low_share = float(gen_profile[:2].sum())  # generated energy below 150 Hz (kick / 808 / sub)
    for s in STEMS:
        rel = _power_db(parts[s]) - mix_db
        profile = band_profile(parts[s], sr)
        overlap = float(np.minimum(profile, gen_profile).sum())  # 0 = different bands, 1 = same bands
        if rel < BARELY_THERE_DB:
            result.decisions[s] = StemDecision(0.0, f"barely present here ({rel:.0f} dB under the mix), left alone")
            continue
        if s == "vocals":
            why = (
                f"lead vocal ({rel:.0f} dB vs the mix): kept at full level so the words stay clear; the generated "
                "audio is dipped around 2.5 kHz to make room"
                if result.carve_vocals
                else f"some vocal-range sound ({rel:.0f} dB vs the mix, not a clear lead): kept at full level"
            )
            result.decisions[s] = StemDecision(0.0, why)
        elif s == "drums":
            agree = rhythmic_agreement(parts[s], gen, sr)
            gain = -float(np.clip(6 + 12 * overlap + 8 * (1 - agree), 4, 24))
            result.decisions[s] = StemDecision(
                round(gain, 1),
                f"the new beat brings its own drums: {overlap:.0%} frequency overlap, hits line up "
                f"{agree:.0%}, so the original kit gives way",
            )
        elif s == "bass" and drums_only:
            gain = -float(np.clip(1 + 3 * overlap, 1, 3))
            result.decisions[s] = StemDecision(
                round(gain, 1), "the new beat is drums only, so the song's bass line carries on, a touch lower to make room for the new kick"
            )
        elif s != "drums" and drums_only:  # melody, harmony, synths, guitars
            result.decisions[s] = StemDecision(0.0, "the new beat is drums only, so the song's chords and melody carry on as they are")
        elif s == "bass":
            heavy = low_share > 0.3
            gain = -float(np.clip((3 + 12 * overlap) if heavy else (1 + 5 * overlap), 0, 15))
            why = f"the new beat carries {low_share:.0%} of its energy below 150 Hz" if heavy else "the new beat is light in the low end"
            result.decisions[s] = StemDecision(round(gain, 1), f"{why}; {overlap:.0%} overlap, two basses would muddy the low end")
        else:  # other: melody, harmony, synths, guitars
            gain = -float(np.clip(1 + 9 * overlap, 0, 10))
            result.decisions[s] = StemDecision(
                round(gain, 1), f"melody/harmony: {overlap:.0%} frequency overlap with the new beat, kept as audible as the clash allows"
            )
    return result


def mix_table(mixes: list[SectionMix], fmt_time) -> list[str]:
    """Markdown lines describing the decisions, for the report."""
    if not mixes:
        return []
    lines = ["", "**Auto-mix inside sections (original song, separated by AI):**", "",
             "| Section | Vocals | Drums | Bass | Other |", "|---|---|---|---|---|"]
    for m in mixes:
        cells = [_level(m.decisions[s].gain_db) for s in STEMS]
        lines.append(f"| {fmt_time(m.start)}-{fmt_time(m.end)} | " + " | ".join(cells) + " |")
    first = mixes[0]
    lines += ["", f"Why ({fmt_time(first.start)}-{fmt_time(first.end)}):"]
    lines += [f"- **{s}** {_level(first.decisions[s].gain_db)}: {first.decisions[s].reason}" for s in STEMS]
    return lines


def _level(db: float) -> str:
    return "muted" if db <= -90 else ("full" if abs(db) < 0.05 else f"{db:+.0f} dB")
