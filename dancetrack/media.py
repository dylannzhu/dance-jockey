"""Video/audio I/O: ffmpeg (bundled by imageio-ffmpeg) for extraction and muxing."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import librosa
import numpy as np
import soundfile as sf

from .config import SAMPLE_RATE

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


class MediaError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    duration: float
    fps: float
    frame_count: int
    width: int
    height: int
    has_audio: bool
    video_codec: str | None


def _ffmpeg(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [FFMPEG, "-hide_banner", "-y", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def probe_video(path: str | Path) -> VideoInfo:
    path = str(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise MediaError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    # `ffmpeg -i` with no output prints stream info to stderr (and exits non-zero; that's expected).
    info = _ffmpeg(["-i", path]).stderr
    has_audio = bool(re.search(r"Stream #.*Audio:", info))
    codec_match = re.search(r"Stream #.*Video: (\w+)", info)
    dur_match = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    if dur_match:
        h, m, s = dur_match.groups()
        duration = int(h) * 3600 + int(m) * 60 + float(s)
    else:
        duration = frames / fps if frames else 0.0
    if duration <= 0:
        raise MediaError("Could not determine the video's duration.")
    return VideoInfo(
        duration=duration,
        fps=fps,
        frame_count=frames,
        width=width,
        height=height,
        has_audio=has_audio,
        video_codec=codec_match.group(1) if codec_match else None,
    )


def extract_audio(video: str | Path, out_wav: str | Path, info: VideoInfo) -> Path:
    """Extract the soundtrack as 44.1 kHz stereo WAV. Videos without audio get silence."""
    out_wav = Path(out_wav)
    if info.has_audio:
        proc = _ffmpeg(
            ["-i", str(video), "-vn", "-ac", "2", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(out_wav)]
        )
        if proc.returncode != 0:
            raise MediaError(f"ffmpeg failed to extract audio:\n{proc.stderr[-1500:]}")
    else:
        write_wav(out_wav, np.zeros((int(info.duration * SAMPLE_RATE), 2), dtype=np.float32))
    return out_wav


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load any audio file as float32 stereo, shape (n_samples, 2), at `sr`."""
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if file_sr != sr:
        data = librosa.resample(data.T, orig_sr=file_sr, target_sr=sr).T
    return np.ascontiguousarray(data, dtype=np.float32)


def write_wav(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE, bits: int = 16) -> Path:
    """Write 16- or 24-bit PCM, quantising exactly.

    soundfile reads PCM back as int / 2^(bits-1), but its own float -> PCM conversion scales by
    2^(bits-1) - 1, which shifts samples by one step on every round trip. Quantising here with
    the read scale makes load -> save -> load lossless (16-bit audio survives 24-bit exactly).
    """
    x = np.asarray(audio, dtype=np.float64)
    if bits == 24:
        q = np.clip(np.round(x * 2.0**23), -(2**23), 2**23 - 1).astype(np.int32) * 256  # top 24 bits of int32
        sf.write(str(path), q, sr, subtype="PCM_24")
    else:
        q = np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)
        sf.write(str(path), q, sr, subtype="PCM_16")
    return Path(path)


def mux_video(video: str | Path, audio_wav: str | Path, out_path: str | Path, info: VideoInfo) -> Path:
    """Replace the video's soundtrack. Copies H.264 video as-is, re-encodes anything else."""
    out_path = Path(out_path)
    common_in = ["-i", str(video), "-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0"]
    common_out = ["-c:a", "aac", "-b:a", "320k", "-shortest", "-movflags", "+faststart", str(out_path)]
    reencode = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]

    if info.video_codec == "h264":
        proc = _ffmpeg(common_in + ["-c:v", "copy"] + common_out)
        if proc.returncode == 0:
            return out_path
    proc = _ffmpeg(common_in + reencode + common_out)
    if proc.returncode != 0:
        raise MediaError(f"ffmpeg failed to write the output video:\n{proc.stderr[-1500:]}")
    return out_path
