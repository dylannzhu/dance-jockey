"""AI listening: name the original song's genre, mood and instruments with CLAP.

CLAP (Contrastive Language-Audio Pretraining, LAION) maps audio and text into
the same space, so a song can be scored against descriptions like "a dancehall song" or
"music with steel drums" without the model ever being trained on those exact labels. It runs
locally; the model (~600 MB) downloads once, and tags are cached per song.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import librosa
import numpy as np

from .config import CACHE_DIR
from .media import load_audio

MODEL_NAME = "laion/clap-htsat-unfused"
CLAP_SR = 48000
WINDOW_S = 10.0
MAX_WINDOWS = 6

GENRES = [
    "house", "deep house", "techno", "disco", "funk", "hip hop", "boom bap hip hop", "trap", "drill",
    "R&B", "pop", "dance pop", "K-pop", "afrobeats", "amapiano", "dancehall", "reggaeton", "latin pop",
    "jersey club", "electro", "dubstep", "drum and bass", "jazz", "soul", "rock", "classical", "ambient",
    "lo-fi hip hop", "gospel", "ballroom vogue beat", "breakbeat", "cinematic orchestral",
]
MOODS = [
    "energetic", "aggressive", "dark", "euphoric", "happy", "uplifting", "romantic", "melancholic", "chill",
    "dreamy", "tense", "playful", "epic", "sensual", "groovy",
]
INSTRUMENTS = [
    "male vocals", "female vocals", "rap vocals", "808 bass", "synth bass", "electric bass guitar", "kick drum",
    "snare drum", "hand claps", "hi-hats", "shakers", "congas", "talking drum", "steel drums", "log drum", "piano",
    "electric piano", "organ", "synth pads", "synth lead", "plucked synth", "strings", "brass", "saxophone",
    "electric guitar", "acoustic guitar", "vocal chops", "marimba", "bells",
]

_model = None
_processor = None


@dataclass
class SongTags:
    genres: list[tuple[str, float]] = field(default_factory=list)  # (label, probability), best first
    moods: list[tuple[str, float]] = field(default_factory=list)
    instruments: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if not self.genres:
            return ""
        g = ", ".join(name for name, _ in self.genres[:2])
        m = ", ".join(name for name, _ in self.moods[:2])
        i = ", ".join(self.instruments[:4])
        return f"{g}; {m}" + (f"; {i}" if i else "")


def _load():
    global _model, _processor
    if _model is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from transformers import ClapModel, ClapProcessor

            _processor = ClapProcessor.from_pretrained(MODEL_NAME)
            _model = ClapModel.from_pretrained(MODEL_NAME).eval()
    return _model, _processor


def _features(out) -> "torch.Tensor":  # noqa: F821
    """transformers returns either a tensor or an output object, depending on the version."""
    for attr in ("pooler_output", "audio_embeds", "text_embeds"):
        if hasattr(out, attr) and getattr(out, attr) is not None:
            out = getattr(out, attr)
            break
    return out / out.norm(dim=-1, keepdim=True)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:24]


def tag_song(audio_path: str | Path, progress: Callable[[float, str], None] | None = None) -> SongTags | None:
    """Genre / mood / instrument tags for a song, or None if it's silent."""
    audio_path = Path(audio_path)
    cache = CACHE_DIR / "tags" / f"{_digest(audio_path)}_{MODEL_NAME.split('/')[-1]}.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        return SongTags([tuple(g) for g in data["genres"]], [tuple(m) for m in data["moods"]], data["instruments"])

    mix = load_audio(audio_path)
    if np.abs(mix).max() < 1e-3:
        return None
    if progress:
        progress(0.0, "Listening to the song (AI)")
    import torch

    model, processor = _load()
    mono = librosa.resample(mix.mean(axis=1), orig_sr=44100, target_sr=CLAP_SR)
    win = int(WINDOW_S * CLAP_SR)
    if len(mono) <= win:
        windows = [np.pad(mono, (0, win - len(mono)))]
    else:
        starts = np.linspace(0, len(mono) - win, min(MAX_WINDOWS, int(np.ceil(len(mono) / win)))).astype(int)
        windows = [mono[s : s + win] for s in starts]

    with torch.no_grad():
        inputs = processor(audio=windows, sampling_rate=CLAP_SR, return_tensors="pt")
        audio_emb = _features(model.get_audio_features(**inputs)).mean(dim=0, keepdim=True)
        audio_emb = audio_emb / audio_emb.norm(dim=-1, keepdim=True)
        scale = float(model.logit_scale_a.exp()) if hasattr(model, "logit_scale_a") else 100.0

        def score(labels: list[str], template: str) -> np.ndarray:
            text = processor(text=[template.format(x) for x in labels], return_tensors="pt", padding=True)
            emb = _features(model.get_text_features(**text))
            return (audio_emb @ emb.T)[0].numpy() * scale

        def ranked(labels: list[str], template: str, k: int) -> list[tuple[str, float]]:
            logits = score(labels, template)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            order = np.argsort(-p)[:k]
            return [(labels[i], round(float(p[i]), 3)) for i in order]

        genres = ranked(GENRES, "This is a {} song.", 3)
        moods = ranked(MOODS, "This music is {}.", 3)
        inst_logits = score(INSTRUMENTS, "Music featuring {}.")
        top = np.argsort(-inst_logits)
        instruments = [INSTRUMENTS[i] for i in top[:5] if inst_logits[i] >= inst_logits[top[0]] - 3.0]

    tags = SongTags(genres, moods, instruments)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(asdict(tags)), encoding="utf-8")
    if progress:
        progress(1.0, "Listening to the song (AI)")
    return tags
