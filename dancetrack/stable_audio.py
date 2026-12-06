"""Stability AI Stable Audio 3 REST client.

Stable Audio 3 is asynchronous: POST a generation, receive {"id"}, then poll
GET /v2beta/audio/results/{id} (202 = still running, 200 = audio bytes).
Every successful call costs 8 credits, so results are cached on disk by request.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests

from .config import CACHE_DIR, STABILITY_API_HOST

ENDPOINTS = {
    "text-to-audio": "/v2beta/audio/stable-audio/text-to-audio",
    "audio-to-audio": "/v2beta/audio/stable-audio/audio-to-audio",
    "inpaint": "/v2beta/audio/stable-audio/inpaint",
}
RESULT_ENDPOINT = "/v2beta/audio/results/{id}"
MAX_SECONDS = 380
MIN_INPUT_SECONDS = 6

_ERROR_HINTS = {
    401: "The Stability API key was rejected. Check STABILITY_API_KEY in .env.",
    402: "The Stability account is out of credits. Switch to offline demo sounds or top up.",
    403: "The prompt was flagged by content moderation. Try rewording it.",
    422: "Stability rejected the request.",
    429: "Rate limited by Stability. Wait a few seconds and try again.",
}
COPYRIGHT_REFUSAL = ("Stability AI refused this song: it matched copyrighted music, and Stability only inpaints "
                     "or transforms music you have the rights to.")


class StableAudioError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, name: str | None = None, copyright: bool = False):
        super().__init__(message)
        self.status = status
        self.name = name
        self.copyright = copyright  # refused because the audio sent matched copyrighted music


# Songs Stability has refused as copyrighted, remembered so they aren't sent again (keyed by content).
REFUSALS_DIR = CACHE_DIR / "stable_audio" / "refused"


def _song_key(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:32]


def remember_refusal(song: str | Path, message: str) -> None:
    REFUSALS_DIR.mkdir(parents=True, exist_ok=True)
    (REFUSALS_DIR / f"{_song_key(song)}.json").write_text(
        json.dumps({"message": message, "when": time.strftime("%Y-%m-%d %H:%M")}), encoding="utf-8")


def refused_before(song: str | Path) -> str | None:
    """When Stability refused this song as copyrighted before, when that was; else None."""
    try:
        path = REFUSALS_DIR / f"{_song_key(song)}.json"
        return json.loads(path.read_text(encoding="utf-8")).get("when", "before") if path.exists() else None
    except (OSError, ValueError):
        return None


@dataclass
class GenerationResult:
    path: Path
    cached: bool


class StableAudioClient:
    def __init__(
        self,
        api_key: str,
        cache_dir: Path = CACHE_DIR / "stable_audio",
        poll_interval: float = 2.0,
        timeout: float = 600.0,
        log: Callable[[str], None] | None = None,
    ):
        if not api_key:
            raise StableAudioError("No Stability API key. Add STABILITY_API_KEY to .env.")
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.poll_interval = poll_interval
        self.timeout = timeout
        self.log = log or (lambda _msg: None)

    # ------------------------------------------------------------------ public API

    def text_to_audio(
        self, prompt: str, duration: float, seed: int = 0, steps: int = 8, output_format: str = "wav"
    ) -> GenerationResult:
        data = {
            "prompt": prompt,
            "model": "stable-audio-3",
            "duration": round(min(max(duration, 1.0), MAX_SECONDS), 2),
            "seed": int(seed) % 4294967295,
            "steps": steps,
            "output_format": output_format,
        }
        return self._generate("text-to-audio", data, None, output_format)

    def inpaint(
        self,
        audio_path: str | Path,
        prompt: str,
        mask_start: float,
        mask_end: float,
        seed: int = 0,
        steps: int = 8,
        output_format: str = "wav",
    ) -> GenerationResult:
        data = {
            "prompt": prompt,
            "mask_start": round(mask_start, 2),
            "mask_end": round(mask_end, 2),
            "seed": int(seed) % 4294967295,
            "steps": steps,
            "output_format": output_format,
        }
        return self._generate("inpaint", data, Path(audio_path), output_format)

    def audio_to_audio(
        self,
        audio_path: str | Path,
        prompt: str,
        strength: float = 0.6,
        duration: float | None = None,
        seed: int = 0,
        steps: int = 8,
        output_format: str = "wav",
    ) -> GenerationResult:
        data = {
            "prompt": prompt,
            "strength": round(min(max(strength, 0.0), 1.0), 3),
            "seed": int(seed) % 4294967295,
            "steps": steps,
            "output_format": output_format,
        }
        if duration:
            data["duration"] = round(min(max(duration, 1.0), MAX_SECONDS), 2)
        return self._generate("audio-to-audio", data, Path(audio_path), output_format)

    # ------------------------------------------------------------------ internals

    def _generate(self, kind: str, data: dict, audio_path: Path | None, fmt: str) -> GenerationResult:
        cache_path = self._cache_path(kind, data, audio_path, fmt)
        if cache_path.exists():
            return GenerationResult(cache_path, cached=True)

        self.log(f"Stable Audio {kind}: {data['prompt'][:80]}")
        form = {k: str(v) for k, v in data.items()}
        if audio_path is not None:
            with open(audio_path, "rb") as f:
                files = {"audio": (audio_path.name, f.read(), _mime(audio_path))}
        else:
            files = {"none": ""}  # forces multipart/form-data, which the API requires

        resp = self._request("POST", ENDPOINTS[kind], data=form, files=files, timeout=120)
        audio = self._read_audio_or_poll(resp)
        tmp = cache_path.with_suffix(".part")
        tmp.write_bytes(audio)
        tmp.replace(cache_path)
        return GenerationResult(cache_path, cached=False)

    def _cache_path(self, kind: str, data: dict, audio_path: Path | None, fmt: str) -> Path:
        key = {"kind": kind, "data": data}
        if audio_path is not None:
            key["audio"] = hashlib.sha256(audio_path.read_bytes()).hexdigest()
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:32]
        return self.cache_dir / f"{kind}_{digest}.{fmt}"

    def _headers(self) -> dict:
        return {"authorization": f"Bearer {self.api_key}", "accept": "audio/*"}

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        """HTTP call with retries for rate limits and transient server errors."""
        for attempt in range(4):
            try:
                resp = requests.request(method, STABILITY_API_HOST + path, headers=self._headers(), **kwargs)
            except requests.RequestException as e:
                if attempt == 3:
                    raise StableAudioError(f"Couldn't reach the Stability API: {e}") from e
                time.sleep(2**attempt)
                continue
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 ** (attempt + 1))
                continue
            return resp
        raise AssertionError("unreachable")

    def _read_audio_or_poll(self, resp: requests.Response) -> bytes:
        if resp.status_code == 200:
            audio = _audio_from_response(resp)
            if audio is not None:
                return audio
            gen_id = _json(resp).get("id")
        elif resp.status_code == 202:
            gen_id = _json(resp).get("id")
        else:
            raise _error_from(resp)
        if not gen_id:
            raise StableAudioError(f"Unexpected response from Stability: {resp.text[:300]}")
        return self._poll(gen_id)

    def _poll(self, gen_id: str) -> bytes:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            resp = self._request("GET", RESULT_ENDPOINT.format(id=gen_id), timeout=60)
            if resp.status_code == 202:
                time.sleep(self.poll_interval)
                continue
            if resp.status_code == 200:
                audio = _audio_from_response(resp)
                if audio is None:
                    raise StableAudioError(f"Generation finished without audio: {resp.text[:300]}")
                return audio
            raise _error_from(resp)
        raise StableAudioError(f"Timed out waiting for Stable Audio generation {gen_id}.")


def _mime(path: Path) -> str:
    return "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"


def _json(resp: requests.Response) -> dict:
    try:
        body = resp.json()
        return body if isinstance(body, dict) else {}
    except ValueError:
        return {}


def _audio_from_response(resp: requests.Response) -> bytes | None:
    ctype = resp.headers.get("content-type", "")
    if ctype.startswith("audio/") or ctype == "application/octet-stream":
        if resp.headers.get("finish-reason", "SUCCESS") not in ("SUCCESS", ""):
            raise StableAudioError(f"Generation finished with reason {resp.headers['finish-reason']}.")
        return resp.content
    body = _json(resp)
    if "audio" in body:
        return base64.b64decode(body["audio"])
    return None


def _error_from(resp: requests.Response) -> StableAudioError:
    body = _json(resp)
    name = body.get("name")
    details = "; ".join(str(e) for e in body.get("errors", [])) or resp.text[:300]
    copyrighted = "copyright" in f"{name or ''} {details}".lower()
    hint = COPYRIGHT_REFUSAL if copyrighted else _ERROR_HINTS.get(resp.status_code, "Stable Audio request failed.")
    return StableAudioError(f"{hint} (HTTP {resp.status_code}{', ' + name if name else ''}: {details})",
                            resp.status_code, name, copyright=copyrighted)
