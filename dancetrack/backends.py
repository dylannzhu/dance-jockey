"""Sound generation backends.

- StabilityBackend: Stable Audio 3 via the Stability API (the real thing).
- OfflineBackend: procedurally synthesised placeholder drums, so the whole pipeline can be
  tested and demoed without spending API credits.

Both return float32 stereo arrays of shape (n, 2) at SAMPLE_RATE and record a ledger of calls.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import butter, sosfilt

from .config import CREDITS_PER_GENERATION, SAMPLE_RATE, stability_api_key
from .media import load_audio
from .stable_audio import StableAudioClient, StableAudioError


class BackendUnsupported(RuntimeError):
    pass


@dataclass
class LedgerEntry:
    kind: str
    prompt: str
    seconds: float
    cached: bool
    credits: int


@dataclass
class Backend:
    name: str = "backend"
    ledger: list[LedgerEntry] = field(default_factory=list)
    # Generated sounds vary by seed, so one that fails the sound check is worth re-rolling.
    # (A plain class attribute, not a dataclass field.)
    reroll_failed_sounds = True

    @property
    def credits_used(self) -> int:
        return sum(e.credits for e in self.ledger)

    def sfx(self, prompt: str, duration: float, seed: int, role: str) -> np.ndarray:
        raise NotImplementedError

    def loop(self, prompt: str, duration: float, bpm: float, seed: int) -> np.ndarray:
        raise NotImplementedError

    def inpaint(self, audio_path: Path, prompt: str, mask_start: float, mask_end: float, seed: int) -> np.ndarray:
        raise BackendUnsupported(f"{self.name} can't inpaint.")

    def guided(self, guide_path: Path, prompt: str, duration: float, strength: float, seed: int) -> np.ndarray:
        """Audio-to-audio: new music that keeps the timing of the rhythm guide."""
        raise BackendUnsupported(f"{self.name} can't follow a rhythm guide.")


class StabilityBackend(Backend):
    def __init__(self, api_key: str, log: Callable[[str], None] | None = None):
        super().__init__(name="Stable Audio 3 (API)")
        self.client = StableAudioClient(api_key, log=log)

    def _record(self, kind: str, prompt: str, seconds: float, cached: bool) -> None:
        self.ledger.append(LedgerEntry(kind, prompt, seconds, cached, 0 if cached else CREDITS_PER_GENERATION))

    def sfx(self, prompt, duration, seed, role):
        res = self.client.text_to_audio(prompt, duration, seed=seed)
        self._record(f"sfx: {role}", prompt, duration, res.cached)
        return load_audio(res.path)

    def loop(self, prompt, duration, bpm, seed):
        res = self.client.text_to_audio(prompt, duration, seed=seed)
        self._record("beat", prompt, duration, res.cached)
        return load_audio(res.path)

    def inpaint(self, audio_path, prompt, mask_start, mask_end, seed):
        res = self.client.inpaint(audio_path, prompt, mask_start, mask_end, seed=seed)
        self._record("inpaint", prompt, mask_end - mask_start, res.cached)
        return load_audio(res.path)

    def guided(self, guide_path, prompt, duration, strength, seed):
        res = self.client.audio_to_audio(guide_path, prompt, strength=strength, duration=duration, seed=seed)
        self._record("beat (audio-to-audio, rhythm guide)", prompt, duration, res.cached)
        return load_audio(res.path)


class OfflineBackend(Backend):
    """Synthesised drums: no network, no credits. Good for testing the pipeline."""

    reroll_failed_sounds = False  # a synthesised drum sounds the same whatever the seed

    def __init__(self):
        super().__init__(name="Offline demo sounds")
        self.sr = SAMPLE_RATE

    def _rng(self, seed: int, salt: str) -> np.random.Generator:
        return np.random.default_rng(seed * 7919 + zlib.crc32(salt.encode()))

    def sfx(self, prompt, duration, seed, role):
        rng = self._rng(seed, role)
        n = int(duration * self.sr)
        synth = {"impact": self._impact, "accent": self._clap, "tick": self._snap}.get(role, self._clap)
        mono = np.zeros(n, np.float32)
        hit = synth(rng)
        mono[: min(n, len(hit))] = hit[:n]
        self.ledger.append(LedgerEntry(f"sfx: {role}", prompt, duration, False, 0))
        return _stereo(mono, rng)

    def loop(self, prompt, duration, bpm, seed):
        rng = self._rng(seed, "loop")
        m = re.search(r"(\d+(?:\.\d+)?)\s*BPM", prompt)
        bpm = float(m.group(1)) if m else bpm
        n = int(duration * self.sr)
        out = np.zeros(n, np.float32)
        beat = 60.0 / bpm
        kick, clap, hat = self._kick(rng), self._clap(rng) * 0.6, self._hat(rng) * 0.35
        t, i = 0.0, 0
        while t < duration:
            _add(out, kick, int(t * self.sr))
            if i % 2 == 1:
                _add(out, clap, int(t * self.sr))
            _add(out, hat, int((t + beat / 2) * self.sr))
            t += beat
            i += 1
        self.ledger.append(LedgerEntry("beat", prompt, duration, False, 0))
        return _stereo(out / (np.abs(out).max() + 1e-9) * 0.8, rng)

    def guided(self, guide_path, prompt, duration, strength, seed):
        """Re-voices the guide's hits with the offline kit (kick under low hits, clap over the rest),
        as Stable Audio would keep its timing. `strength` acts as it does there: tight (low) keeps
        nearly every hit of the guide; loose (high) keeps fewer, and a steady groove of its own at
        the guide's tempo (the prompt's part) takes over."""
        import librosa

        rng = self._rng(seed, "guided")
        guide = load_audio(guide_path, self.sr).mean(axis=1)
        n = int(duration * self.sr)
        out = np.zeros(n, np.float32)
        onsets = librosa.onset.onset_detect(y=guide, sr=self.sr, units="samples", backtrack=False)
        kick, clap, hat = self._kick(rng), self._clap(rng) * 0.6, self._hat(rng) * 0.3
        lows = sosfilt(butter(2, 150, "lowpass", fs=self.sr, output="sos"), guide)
        s = float(np.clip(strength, 0.0, 1.0))
        keep = float(np.clip((1.0 - s) / 0.45, 0.0, 1.0))  # 0.55 (tight) keeps all, 0.9 (loose) ~1 in 5
        for i in onsets:
            if rng.random() > keep:
                continue
            w = slice(i, min(len(guide), i + int(0.03 * self.sr)))
            low = np.abs(lows[w]).max() > 0.5 * np.abs(guide[w]).max()
            _add(out, kick if low else clap, int(i))
            _add(out, hat, int(i))
        own = float(np.clip((s - 0.5) / 0.5, 0.0, 1.0))  # the model's own groove, louder when loose
        if own > 0:
            _, beats = librosa.beat.beat_track(y=guide, sr=self.sr, units="samples")
            for k, b in enumerate(beats):
                _add(out, kick * own, int(b))
                if k % 2:
                    _add(out, clap * own, int(b))
        self.ledger.append(LedgerEntry("beat (audio-to-audio, rhythm guide)", prompt, duration, False, 0))
        return _stereo(out / (np.abs(out).max() + 1e-9) * 0.8, rng)

    # --- drum voices ---------------------------------------------------------

    def _env(self, seconds: float, decay: float) -> tuple[np.ndarray, np.ndarray]:
        t = np.arange(int(seconds * self.sr)) / self.sr
        return t, np.exp(-t * decay)

    def _kick(self, rng) -> np.ndarray:
        t, env = self._env(0.5, 9)
        freq = 48 + 90 * np.exp(-t * 30)
        return (np.sin(2 * np.pi * np.cumsum(freq) / self.sr) * env).astype(np.float32)

    def _impact(self, rng) -> np.ndarray:
        t, env = self._env(1.8, 2.8)
        crash = sosfilt(butter(4, 4000, "highpass", fs=self.sr, output="sos"), rng.normal(size=len(t))) * env * 0.5
        kick = np.zeros_like(t)
        k = self._kick(rng) * 1.2
        kick[: len(k)] = k
        return (kick + crash).astype(np.float32)

    def _clap(self, rng) -> np.ndarray:
        t, env = self._env(0.35, 18)
        noise = sosfilt(butter(2, [900, 2600], "bandpass", fs=self.sr, output="sos"), rng.normal(size=len(t)))
        bursts = np.zeros_like(t)
        for offset in (0.0, 0.011, 0.022):
            s = int(offset * self.sr)
            bursts[s:] += np.exp(-(t[: len(t) - s]) * 140)
        return (noise * (bursts * 0.6 + env) * 0.6).astype(np.float32)

    def _snap(self, rng) -> np.ndarray:
        t, env = self._env(0.12, 90)
        noise = sosfilt(butter(2, [2000, 6000], "bandpass", fs=self.sr, output="sos"), rng.normal(size=len(t)))
        return (noise * env).astype(np.float32)

    def _hat(self, rng) -> np.ndarray:
        t, env = self._env(0.06, 70)
        noise = sosfilt(butter(4, 7000, "highpass", fs=self.sr, output="sos"), rng.normal(size=len(t)))
        return (noise * env).astype(np.float32)


def _add(out: np.ndarray, sound: np.ndarray, start: int) -> None:
    if start >= len(out):
        return
    end = min(len(out), start + len(sound))
    out[start:end] += sound[: end - start]


def _stereo(mono: np.ndarray, rng) -> np.ndarray:
    return np.stack([mono, mono * (0.95 + 0.05 * rng.random())], axis=1).astype(np.float32)


def make_backend(kind: str, log: Callable[[str], None] | None = None) -> Backend:
    if kind == "offline":
        return OfflineBackend()
    key = stability_api_key()
    if not key:
        raise StableAudioError(
            "No Stability API key found. Add STABILITY_API_KEY to .env (then restart the app), or use offline demo sounds."
        )
    return StabilityBackend(key, log=log)
