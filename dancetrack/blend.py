"""Make generated audio sit with the song: the same tonal balance, the same bandwidth, in tune.

Stable Audio renders full-band, bright, studio-clean audio. The song taken from a video is
usually darker, with nothing above about 16 kHz (the AAC encoder cuts it). Laid on top, the
generated parts sound like a different recording, and two generated beats can sound like two
different records. Over a song, beats and fills are drums only, standing in for the song's own
drums, so every one of them is shaped toward one target, the long-term spectrum of the song's
drums (when it's been split). That makes them blend with the song and with each other. Sound effects keep their own character (a boom is meant to be dark),
so only their top end is brought into line, and pitched ones are tuned to the song's key.

The song is also a mastered record: its peaks are already limited. A raw generated beat is far
peakier, so where the two play together the final limiter would pull those sections down (it did,
by 1-2.6 dB). Beats are brought to the song's peak-to-loudness ratio first, so they don't.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve, firwin2

from .mastering import limiter_gain, loudness_lufs

CENTRES = 1000.0 * 2.0 ** (np.arange(-15, 14) / 3)  # third-octave bands, 31 Hz to 20 kHz
N_FFT = 8192
TAPS = 2047  # odd: a linear-phase filter whose delay "same" convolution removes exactly
QUIET = 1e-4  # frames below this RMS are silence and don't count towards a spectrum


@dataclass
class ToneRef:
    """What generated audio is shaped towards."""

    profile: np.ndarray | None  # dB per band (CENTRES), relative to the 200 Hz - 4 kHz average; None: bandwidth only
    bandwidth: float  # Hz: above this the reference has next to nothing
    source: str = "the song"
    crest_db: float | None = None  # peak level minus loudness (LUFS): how hard it's been limited


def _spectrum(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Long-term average power spectrum over the audible frames."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if len(mono) < N_FFT:
        mono = np.pad(mono, (0, N_FFT - len(mono)))
    frames = np.lib.stride_tricks.sliding_window_view(mono, N_FFT)[:: N_FFT // 4]
    loud = np.sqrt(np.mean(frames**2, axis=1)) > QUIET
    if not loud.any():
        return None
    power = np.abs(np.fft.rfft(frames[loud] * np.hanning(N_FFT), axis=1)) ** 2
    return np.fft.rfftfreq(N_FFT, 1.0 / sr), power.mean(axis=0)


def _profile(freqs: np.ndarray, power: np.ndarray) -> np.ndarray:
    db = np.full(len(CENTRES), np.nan)
    for i, c in enumerate(CENTRES):
        sel = (freqs >= c * 2 ** (-1 / 6)) & (freqs < c * 2 ** (1 / 6))
        if sel.any():
            db[i] = 10 * np.log10(power[sel].mean() + 1e-20)
    mids = (CENTRES >= 200) & (CENTRES <= 4000) & np.isfinite(db)
    return db - (db[mids].mean() if mids.any() else 0.0)


def _bandwidth(freqs: np.ndarray, power: np.ndarray, drop_db: float = 35.0) -> float:
    """Highest frequency (above 4 kHz) still within drop_db of the 1-4 kHz level."""
    db = np.convolve(10 * np.log10(power + 1e-20), np.ones(9) / 9, mode="same")
    ref = db[(freqs >= 1000) & (freqs <= 4000)].mean()
    above = np.flatnonzero((db > ref - drop_db) & (freqs > 4000))
    return float(freqs[above[-1]]) if above.size else 4000.0


def tone_reference(audio: np.ndarray | None, sr: int, source: str = "the song") -> ToneRef | None:
    """The tonal balance and bandwidth of `audio`, or None if it's silent."""
    if audio is None:
        return None
    spec = _spectrum(audio, sr)
    if spec is None:
        return None
    return ToneRef(_profile(*spec), _bandwidth(*spec), source, peak_to_loudness(audio, sr))


def peak_to_loudness(audio: np.ndarray, sr: int) -> float | None:
    """Peak level minus loudness (dB): low for a hard-limited master, high for raw drums."""
    loud = loudness_lufs(audio, sr)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    return None if loud is None or peak <= 0 else 20 * np.log10(peak) - loud


def match_punch(audio: np.ndarray, ref: ToneRef | None, sr: int, max_reduction_db: float = 6.0) -> tuple[np.ndarray, float]:
    """Limit a generated beat's peaks down to the reference's peak-to-loudness ratio (at most
    `max_reduction_db`), so it sits with an already-mastered song instead of poking out of it and
    making the final limiter duck the whole section. Returns (audio, dB of peak reduction)."""
    if ref is None or ref.crest_db is None or audio.size == 0:
        return audio, 0.0
    crest = peak_to_loudness(audio, sr)
    if crest is None or crest - ref.crest_db <= 0.5:
        return audio, 0.0
    reduce = min(crest - ref.crest_db, max_reduction_db)
    peak_db = 20 * np.log10(float(np.abs(audio).max()))
    gain = limiter_gain(audio, sr, ceiling_db=peak_db - reduce + 0.3)  # limiter_gain keeps a 0.3 dB margin
    return (audio * gain[:, None]).astype(np.float32), reduce


def song_tone(song: np.ndarray, stems: dict[str, np.ndarray] | None, sr: int) -> ToneRef | None:
    """The target for every generated beat and fill, None if the song is silent.

    Over a song they're drums and percussion only, standing in for the song's own drums, so they
    are shaped like the song's drums sound: the same recording, the same mix. The bandwidth is the
    song's as recorded (separated stems carry faint artefacts up to 22 kHz the recording doesn't
    have). Without stems, or for a song with next to no drums, only the bandwidth is matched:
    drums shaped like a whole song would come out with boomy lows and honking mids.
    """
    whole = tone_reference(song, sr)
    if whole is None:
        return None
    drums = stems.get("drums") if stems else None
    loud_song, loud_drums = loudness_lufs(song, sr), (loudness_lufs(drums, sr) if drums is not None else None)
    ref = (tone_reference(drums, sr, "the song's drums")
           if loud_song is not None and loud_drums is not None and loud_drums > loud_song - 15 else None)
    if ref is None:
        return ToneRef(None, whole.bandwidth, "the song", whole.crest_db)
    ref.bandwidth = whole.bandwidth
    ref.crest_db = whole.crest_db  # the beat plays with the whole song, vocal included
    return ref


def _apply(audio: np.ndarray, gain_db: np.ndarray, sr: int, cutoff: float | None) -> np.ndarray:
    """Filter with a linear-phase EQ: `gain_db` per band, plus a roll-off above `cutoff`."""
    f = np.linspace(0, sr / 2, 1025)
    g = np.interp(np.log2(np.maximum(f, 20.0)), np.log2(CENTRES), gain_db)
    if cutoff:
        over = f > cutoff
        # Steep, like the encoder that band-limited the song: -40 dB a third of an octave up.
        g[over] -= np.minimum(60.0, 120.0 * np.log2(f[over] / cutoff))
    h = firwin2(TAPS, f / (sr / 2), 10 ** (g / 20))
    out = fftconvolve(audio, h[:, None] if audio.ndim == 2 else h, mode="same", axes=0)
    return out.astype(np.float32)


def _cutoff(ref: ToneRef, own: float, sr: int) -> float | None:
    """Roll off above the song's bandwidth, if the song is band-limited and the audio isn't."""
    if ref.bandwidth < 0.85 * sr / 2 and own > ref.bandwidth + 500:
        return ref.bandwidth
    return None


def match_tone(
    audio: np.ndarray, ref: ToneRef | None, sr: int, amount: float = 0.8, max_boost: float = 6.0, max_cut: float = 12.0
) -> tuple[np.ndarray, float]:
    """Shape a generated beat or fill towards `ref`. Returns (audio, largest change in dB).

    Moves each band `amount` of the way to the reference (so the beat keeps some of its own
    colour), within +max_boost / -max_cut dB, and never lifts a band the beat has next to nothing
    in (that would only raise noise). Above the song's bandwidth it rolls off like the song does.
    """
    if ref is None or audio.size == 0:
        return audio, 0.0
    spec = _spectrum(audio, sr)
    if spec is None:
        return audio, 0.0
    own = _profile(*spec)
    if ref.profile is None:  # bandwidth only
        cutoff = _cutoff(ref, _bandwidth(*spec), sr)
        return (audio, 0.0) if cutoff is None else (_apply(audio, np.zeros(len(CENTRES)), sr, cutoff), 0.0)
    diff = np.nan_to_num(ref.profile - own)
    gain = np.clip(amount * diff, -max_cut, max_boost)
    gain[np.nan_to_num(own, nan=-99.0) < -45] = np.minimum(gain[np.nan_to_num(own, nan=-99.0) < -45], 0.0)
    gain[CENTRES < 30] = np.minimum(gain[CENTRES < 30], 0.0)
    gain = np.convolve(np.pad(gain, 1, mode="edge"), np.ones(3) / 3, mode="valid")  # no narrow peaks
    return _apply(audio, gain, sr, _cutoff(ref, _bandwidth(*spec), sr)), float(np.abs(gain).max())


def fit_one_shot(audio: np.ndarray, ref: ToneRef | None, sr: int) -> np.ndarray:
    """Bring a sound effect's top end into line with the song: nothing above the song's
    bandwidth, and half of any brightness (above 6 kHz, relative to its mids) beyond the song's
    plus 3 dB taken off, at most 8 dB. Nothing is ever boosted."""
    if ref is None or audio.size == 0:
        return audio
    spec = _spectrum(audio, sr)
    if spec is None:
        return audio
    own = _profile(*spec)
    if ref.profile is None:
        excess = 0.0
    else:
        hi = (CENTRES >= 6000) & (CENTRES <= ref.bandwidth) & np.isfinite(own) & np.isfinite(ref.profile)
        excess = float(np.mean(own[hi] - ref.profile[hi])) if hi.any() else 0.0
    gain = np.zeros(len(CENTRES))
    if excess > 3.0:
        cut = min(8.0, 0.5 * (excess - 3.0))
        gain = -cut * np.clip(np.log2(CENTRES / 3000.0), 0.0, 1.0)  # a shelf from 3 kHz, full by 6 kHz
    cutoff = _cutoff(ref, _bandwidth(*spec), sr)
    if not gain.any() and cutoff is None:
        return audio
    return _apply(audio, gain, sr, cutoff)


# --------------------------------------------------------------------------- pitch

_NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}


def pitch_of(shot: np.ndarray, sr: int) -> float | None:
    """The fundamental (Hz) of a clearly pitched one-shot, or None for drums and noise."""
    import librosa

    mono = shot.mean(axis=1) if shot.ndim == 2 else shot
    head = mono[: int(0.4 * sr)]
    if len(head) < 4096 or np.abs(head).max() < 1e-4:
        return None
    f0, voiced, prob = librosa.pyin(head, fmin=40, fmax=1200, sr=sr, frame_length=4096)
    if voiced is None or voiced.mean() < 0.6 or np.nanmedian(prob[voiced]) < 0.6:
        return None
    return float(np.nanmedian(f0[voiced]))


def semitones_to_key(f0: float, key: str | None) -> float:
    """How far (semitones, within +-1) a pitch is from the nearest note of `key` ("D minor")."""
    if not key or " " not in key:
        return 0.0
    tonic, mode = key.split(" ", 1)
    if tonic not in _NOTES or mode not in _SCALES:
        return 0.0
    midi = 69 + 12 * np.log2(f0 / 440.0)
    root = _NOTES.index(tonic)
    targets = [n for n in range(int(midi) - 2, int(midi) + 3) if (n - root) % 12 in _SCALES[mode]]
    return float(min(targets, key=lambda n: abs(n - midi)) - midi)


def repitch(shot: np.ndarray, semitones: float, sr: int) -> np.ndarray:
    """Shift a one-shot's pitch by resampling (like a sampler: it gets a touch shorter or longer)."""
    import librosa

    if abs(semitones) < 1e-3:
        return shot
    target = int(round(sr / 2 ** (semitones / 12)))
    return librosa.resample(np.ascontiguousarray(shot.T), orig_sr=sr, target_sr=target).T.astype(np.float32)
