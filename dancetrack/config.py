"""Paths, constants and environment settings shared by the whole app."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "cache"
OUTPUT_DIR = ROOT / "outputs"
for _d in (MODELS_DIR, CACHE_DIR, OUTPUT_DIR):
    _d.mkdir(exist_ok=True)

# Audio
SAMPLE_RATE = 44100  # mixing / output rate (Stable Audio 3 outputs 44.1 kHz stereo)
ANALYSIS_SR = 22050  # librosa analysis rate

# Pose tracking
POSE_MODEL = os.getenv("POSE_MODEL", "lite").strip().lower()  # lite | full | heavy
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
)
MAX_ANALYSIS_FPS = 30  # frames analysed per second of video
POSE_MAX_SIDE = 640  # frames are downscaled to this before pose detection

# Stable Audio
STABILITY_API_HOST = "https://api.stability.ai"
CREDITS_PER_GENERATION = 8  # Stable Audio 3: flat 8 credits ($0.08) per successful call


def stability_api_key() -> str | None:
    """STABILITY_API_KEY from the environment / .env."""
    return os.getenv("STABILITY_API_KEY", "").strip() or None
