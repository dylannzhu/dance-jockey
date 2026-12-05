"""AI source separation: split the original song into vocals / drums / bass / other with Demucs.

Demucs (Meta's Hybrid Transformer Demucs, "htdemucs") is a neural network trained to pull a mix
apart into its instruments. Separation takes a while on a CPU, so stems are cached per song.
"""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from .config import CACHE_DIR, SAMPLE_RATE
from .media import load_audio

STEMS = ("vocals", "drums", "bass", "other")
MODEL_NAME = "htdemucs"

_model = None


def _get_model():
    global _model
    if _model is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Windows symlink notice from the model download cache
            from demucs.pretrained import get_model

            _model = get_model(MODEL_NAME)
        _model.eval()
    return _model


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:24]


def separate(
    audio_path: str | Path, progress: Callable[[float, str], None] | None = None
) -> dict[str, np.ndarray] | None:
    """Return {stem: (n, 2) float32 at SAMPLE_RATE}, or None if the audio is silent.

    The stems add back up to (almost exactly) the original; the mixer only ever adds the
    *difference* a stem's level change makes, so untouched audio stays bit-identical.
    """
    audio_path = Path(audio_path)
    cache = CACHE_DIR / "stems" / f"{_digest(audio_path)}_{MODEL_NAME}"
    if all((cache / f"{s}.flac").exists() for s in STEMS):
        return {s: load_audio(cache / f"{s}.flac") for s in STEMS}

    mix = load_audio(audio_path)
    if np.abs(mix).max() < 1e-3:
        return None

    import torch
    from demucs.apply import apply_model

    model = _get_model()
    if model.samplerate != SAMPLE_RATE:
        raise RuntimeError(f"Demucs model runs at {model.samplerate} Hz, expected {SAMPLE_RATE}")
    wav = torch.from_numpy(np.ascontiguousarray(mix.T))  # (2, n)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    total = max(1, int(np.ceil(len(mix) / SAMPLE_RATE / 7.8)))  # htdemucs works in ~7.8 s segments
    done = [0]

    def on_chunk(info: dict) -> None:
        if progress and info.get("state") == "end":
            done[0] += 1
            progress(min(1.0, done[0] / total), "Separating vocals / drums / bass / other (AI)")

    with torch.no_grad():
        out = apply_model(
            model, ((wav - mean) / std)[None], shifts=1, split=True, overlap=0.25,
            device=device(), callback=on_chunk,
        )[0]
    out = out * std + mean
    stems = {name: np.ascontiguousarray(out[i].numpy().T, dtype=np.float32) for i, name in enumerate(model.sources)}

    cache.mkdir(parents=True, exist_ok=True)
    for name, audio in stems.items():
        sf.write(str(cache / f"{name}.flac"), np.clip(audio, -1, 1), SAMPLE_RATE, subtype="PCM_24")
    # Return what's cached, so the first run and every later run mix exactly the same stems.
    return {s: load_audio(cache / f"{s}.flac") for s in STEMS}
