"""Voice sketch: record an idea with your voice, say what it should become, get it in the song.

A producer sings or hums a tune, or beatboxes, claps or taps a rhythm, then types what it should
be ("warm Rhodes playing this melody", "punchy boom-bap kit"). Stable Audio 3's audio-to-audio
keeps the take's timing (and, for a tune, its melody) and replaces its sound. Before it goes out,
the take is trimmed to its first sound and fitted to the song's tempo; the prompt gets the song's
tempo (and key, for a tune) so the result sits in the song.
"""

from __future__ import annotations

import base64
import binascii
from pathlib import Path

import librosa
import numpy as np

from .context import detect_key
from .media import load_audio
from .music import BEATS_PER_BAR, fit_loop_to_tempo
from .prompt_formula import tidy_free_text
from .stable_audio import MIN_INPUT_SECONDS

VOICE_KINDS = {"auto": "Auto", "tune": "Tune", "beat": "Beat"}
MAX_TAKE_SECONDS = 30.0
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
# Stable Audio strength (0 = give the take back, 1 = ignore it), loose .. tight. A tune keeps more of
# the take than a beat does, or the melody is lost; a beat only needs its timing kept.
STRENGTH = {"tune": (0.75, 0.4), "beat": (0.9, 0.55)}
TUNE_STRETCH_LIMIT = 1.15  # a sung tune is only stretched to the song's tempo when it's this close already


class VoiceError(RuntimeError):
    pass


def save_take(data: str, path: Path) -> Path:
    """The browser's recording (a base64 WAV, optionally a data: URL) written to `path`."""
    if not data:
        raise VoiceError("Record or upload your take first.")
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        raw = base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError) as e:
        raise VoiceError("The recording didn't come through. Try recording it again.") from e
    if len(raw) > MAX_UPLOAD_BYTES:
        raise VoiceError("That take is too long: keep it under 30 seconds.")
    path.write_bytes(raw)
    return path


def strength_for(kind: str, follow: float) -> float:
    loose, tight = STRENGTH["tune" if kind == "tune" else "beat"]
    f = float(np.clip(follow, 0.0, 1.0))
    return round(loose + (tight - loose) * f, 3)


def classify(audio: np.ndarray, sr: int) -> tuple[str, float]:
    """'tune' if most of the take is pitched (singing, humming, whistling), else 'beat'.
    Returns the kind and the share of the sounding take that has a clear pitch."""
    mono = librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=16000)
    f0, voiced, _ = librosa.pyin(mono, fmin=65, fmax=1000, sr=16000, frame_length=1024)
    rms = librosa.feature.rms(y=mono, frame_length=1024, hop_length=256)[0][: len(voiced)]
    sounding = rms > 0.1 * (rms.max() + 1e-9)
    if not sounding.any():
        return "beat", 0.0
    share = float(np.mean(voiced[: len(sounding)][sounding]))
    return ("tune" if share >= 0.45 else "beat"), share


def _first_sound(audio: np.ndarray, sr: int, within: float | None = None) -> float:
    starts = librosa.onset.onset_detect(y=audio.mean(axis=1), sr=sr, units="time", backtrack=True)
    if len(starts) and (within is None or starts[0] < within):
        return float(starts[0])
    return 0.0


def prepare(audio: np.ndarray, sr: int, bpm: float, kind: str) -> tuple[np.ndarray, list[str]]:
    """Trim the take to its first sound and fit it to the song's tempo; at least Stable Audio's
    shortest input long (repeated whole, a bar at a time for a beat). Returns (audio, notes)."""
    notes: list[str] = []
    mono = audio.mean(axis=1)
    loud = np.flatnonzero(np.abs(mono) > 0.05 * (np.abs(mono).max() + 1e-9))
    if len(loud) == 0 or (loud[-1] - loud[0]) / sr < 0.5:
        raise VoiceError("The take is silent or too short. Record at least a couple of seconds.")
    take = audio[max(0, loud[0] - int(0.05 * sr)) : loud[-1] + int(0.3 * sr)]
    take = take[: int(MAX_TAKE_SECONDS * sr)]

    fit = fit_loop_to_tempo(take, sr, bpm)
    period = 60.0 / bpm
    close = bool(fit.measured_bpm) and abs(np.log(bpm / fit.measured_bpm)) <= np.log(TUNE_STRETCH_LIMIT)
    if fit.matched and (kind == "beat" or close):
        take = fit.audio
        if fit.measured_bpm and abs(fit.measured_bpm - bpm) >= 1:
            notes.append(f"Your take was at about {fit.measured_bpm:.0f} BPM; it's been stretched to the song's {bpm:.0f}.")
    elif kind == "beat":
        notes.append(f"Couldn't find a steady tempo in your take, so it's used as recorded (the song is {bpm:.0f} BPM).")
    else:
        notes.append(f"Your tune is used at the speed you sang it; the song is {bpm:.0f} BPM.")
    take = take[int(_first_sound(take, sr, within=period) * sr):]

    if kind == "beat":  # whole bars, so it loops in time
        bar = BEATS_PER_BAR * period
        bars = int(len(take) / sr / bar)
        if bars >= 1:
            take = take[: int(round(bars * bar * sr))]
    if len(take) / sr < MIN_INPUT_SECONDS:  # Stable Audio needs at least this much: repeat the take
        reps = int(np.ceil(MIN_INPUT_SECONDS / (len(take) / sr)))
        take = np.concatenate([take] * reps)
        notes.append(f"Your take is under {MIN_INPUT_SECONDS} s, Stable Audio's shortest input, so it's repeated {reps} times.")
    peak = float(np.abs(take).max())
    return (take * (0.8 / peak) if peak > 0 else take).astype(np.float32), notes


_NOTES = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
          "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def _scale(key: str) -> frozenset[int] | None:
    """The notes of a key like "D minor", as pitch classes."""
    parts = key.split()
    if len(parts) != 2 or parts[0] not in _NOTES:
        return None
    steps = (0, 2, 3, 5, 7, 8, 10) if parts[1].lower() == "minor" else (0, 2, 4, 5, 7, 9, 11)
    return frozenset((_NOTES[parts[0]] + s) % 12 for s in steps)


def key_note(audio: np.ndarray, sr: int, song_key: str | None) -> str | None:
    """A warning when a sung tune seems to be in another key than the song (it isn't retuned)."""
    if not song_key:
        return None
    try:
        sung, conf = detect_key(audio, sr)
    except Exception:  # noqa: BLE001 - a key guess is only advice
        return None
    if sung and conf >= 0.5 and _scale(sung) != _scale(song_key):  # relative major / minor share every note: fine
        return (f"Your tune sounds like {sung}; the song is in {song_key}. Stable Audio is asked for {song_key}, "
                "so it may bend your melody: sing it again in key if it doesn't sit right.")
    return None


def voice_prompt(prompt: str, kind: str, bpm: float, key: str | None) -> str:
    if kind == "tune":
        return tidy_free_text(prompt, "Music", bpm=bpm, key=key)
    return tidy_free_text(prompt, "Instrument", bpm=bpm)


def load_take(path: Path, sr: int) -> np.ndarray:
    try:
        return load_audio(path, sr)
    except Exception as e:  # noqa: BLE001
        raise VoiceError(f"Couldn't read your take ({type(e).__name__}). Try recording it again.") from e
