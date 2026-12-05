"""The studio: edit a generated soundtrack clip by clip, like a DAW.

A generation becomes a session of tracks (the original song or its stems, sound effects, style
beats, fills) holding clips. The browser timeline sends small edit operations (move, gain, mute,
swap sound, regenerate...); each one updates the session, re-renders a quick preview mix and returns
the new state. Export runs the full mix and master and writes the video.
"""

from __future__ import annotations

import copy
import itertools
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .backends import BackendUnsupported, make_backend
from .config import SAMPLE_RATE
from .mastering import polish_generated
from .media import mux_video, write_wav
from .mixer import Layer, SfxEvent, attack_time
from .pipeline import StudioSeed, _beat_layer, _inpaint_layer, make_sound, mixdown
from .sections import Section, fmt_time
from .stable_audio import StableAudioError
from .styles import SOUND_WEIGHTS

MAX_SESSIONS = 4  # sessions hold the whole song and its stems in memory
MAX_UNDO = 60
STEM_NAMES = {"vocals": "Vocals", "drums": "Drums", "bass": "Bass", "other": "Other / melody", "mix": "Original song"}
LAYER_TRACK = {"beat": "beats", "inpaint": "beats", "fill": "fills"}


class StudioError(RuntimeError):
    pass


@dataclass
class Clip:
    id: str
    track: str  # sfx | beats | fills
    start: float  # seconds; for sound effects, where the audio starts (the hit lands `lead` later)
    gain_db: float = 0.0
    mute: bool = False
    sound_id: str = ""  # sound effects: which palette sound
    variant: int = 0
    layer: Layer | None = None  # beats and fills: the generated audio and how it sits in the mix


@dataclass
class Track:
    id: str  # orig:<stem> | sfx | beats | fills
    name: str
    gain_db: float = 0.0
    mute: bool = False
    solo: bool = False


@dataclass
class Session:
    id: str
    seed: StudioSeed
    dir: Path
    clips: list[Clip]
    tracks: list[Track]
    palette: dict[str, list[np.ndarray]]
    sounds: dict[str, dict]
    undo: list[tuple] = field(default_factory=list)
    redo: list[tuple] = field(default_factory=list)
    version: int = 0
    regen_count: int = 0
    sound_rev: dict[str, int] = field(default_factory=dict)
    preview: Path | None = None
    message: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)
    ids: itertools.count = field(default_factory=itertools.count)

    def clip(self, clip_id: str) -> Clip:
        for c in self.clips:
            if c.id == clip_id:
                return c
        raise StudioError("That clip no longer exists.")

    def track(self, track_id: str) -> Track:
        for t in self.tracks:
            if t.id == track_id:
                return t
        raise StudioError(f"Unknown track {track_id}.")

    def sound_audio(self, c: Clip) -> np.ndarray:
        variants = self.palette[c.sound_id]
        return variants[c.variant % len(variants)]

    def lead(self, c: Clip) -> float:
        return attack_time(self.sound_audio(c)) if c.track == "sfx" else 0.0

    def length(self, c: Clip) -> float:
        audio = self.sound_audio(c) if c.track == "sfx" else c.layer.audio
        return len(audio) / SAMPLE_RATE


SESSIONS: dict[str, Session] = {}
_sessions_lock = threading.Lock()


# --------------------------------------------------------------------------- building a session


def create_session(seed: StudioSeed) -> Session:
    sid = uuid.uuid4().hex[:12]
    sdir = seed.analysis.work_dir / f"studio_{sid}"
    sdir.mkdir(parents=True, exist_ok=True)
    s = Session(sid, seed, sdir, [], [], dict(seed.palette), copy.deepcopy(seed.sounds))
    stem_keys = list(seed.stems) if seed.stems else ["mix"]
    s.tracks = [Track(f"orig:{k}", STEM_NAMES.get(k, k.title())) for k in stem_keys]
    s.tracks += [Track("sfx", "Sound effects"), Track("beats", "Style beats"), Track("fills", "Fills")]
    for ev in seed.events:
        s.clips.append(Clip(_new_id(s), "sfx", ev.time, ev.gain_db, sound_id=ev.sound_id, variant=ev.variant))
    for layer in seed.layers:
        kind = layer.meta.get("kind", "beat")
        s.clips.append(Clip(_new_id(s), LAYER_TRACK.get(kind, "beats"), layer.start, layer.gain_db,
                            layer=replace(layer, gain_db=0.0)))
    for sound_id in s.sounds:
        s.sound_rev[sound_id] = 0
    with _sessions_lock:
        SESSIONS[sid] = s
        while len(SESSIONS) > MAX_SESSIONS:
            _static_cache.pop(SESSIONS.pop(next(iter(SESSIONS))).id, None)
    render_preview(s)
    return s


def get_session(sid: str) -> Session:
    s = SESSIONS.get(sid or "")
    if s is None:
        raise StudioError("This studio session has expired. Generate the soundtrack again to open it in the studio.")
    return s


def _new_id(s: Session) -> str:
    return f"c{next(s.ids)}"


# --------------------------------------------------------------------------- rendering


def _audible(s: Session) -> dict[str, bool]:
    solo = any(t.solo for t in s.tracks)
    return {t.id: (not t.mute) and (t.solo or not solo) for t in s.tracks}


def build_mix_inputs(s: Session) -> tuple[list[SfxEvent], list[Layer], dict[str, float]]:
    audible = _audible(s)
    gains = {t.id: t.gain_db for t in s.tracks}
    events, layers = [], []
    for c in s.clips:
        if c.mute or not audible[c.track]:
            continue
        if c.track == "sfx":
            role = SOUND_WEIGHTS[s.sounds[c.sound_id]["weight"]]["role"]
            events.append(SfxEvent(c.start, s.sound_audio(c), c.gain_db + gains["sfx"], role, c.sound_id, c.variant))
        else:
            layers.append(replace(c.layer, start=c.start, gain_db=c.gain_db + gains[c.track]))
    track_db = {}
    for t in s.tracks:
        if t.id.startswith("orig:"):
            track_db[t.id[5:]] = -120.0 if not audible[t.id] else t.gain_db
    return events, layers, track_db


def render_preview(s: Session) -> Path:
    """Quick mix (peak-safe, no loudness mastering) for listening while editing."""
    seed = s.seed
    events, layers, track_db = build_mix_inputs(s)
    mix, _, _ = mixdown(seed.base, events, layers, seed.stems, seed.regions, seed.whole, None,
                        SAMPLE_RATE, track_db=track_db, preview=True)
    s.version += 1
    path = write_wav(s.dir / f"preview_{s.version}.wav", mix)
    old, s.preview = s.preview, path
    if old is not None and old != path:
        old.unlink(missing_ok=True)
    return path


def export(s: Session) -> dict:
    """The full mix and master, plus the video and the generated-only file."""
    seed = s.seed
    with s.lock:
        events, layers, track_db = build_mix_inputs(s)
        mix, bus, info = mixdown(seed.base, events, layers, seed.stems, seed.regions, seed.whole,
                                 seed.settings.master_target, SAMPLE_RATE, track_db=track_db)
    tag = time.strftime("%H%M%S")
    audio = write_wav(s.dir / f"studio_mix_{tag}.wav", mix, bits=24)
    generated = write_wav(s.dir / f"studio_generated_only_{tag}.wav", bus, bits=24)
    video = mux_video(seed.analysis.video_path, audio, s.dir / f"studio_mix_{tag}.mp4", seed.analysis.info)
    loud = f"{info.loudness_lufs:.1f} LUFS" if info.loudness_lufs is not None else "n/a"
    sfx = sum(1 for e in events)
    report = (
        f"### Studio export\n- **Clips:** {sfx} sound effects, {len(layers)} beats/fills\n"
        f"- **Output:** 24-bit WAV, {loud}, true peak {info.true_peak_db:.1f} dBTP"
    )
    return {"video": str(video), "audio": str(audio), "generated": str(generated), "report": report}


# --------------------------------------------------------------------------- edits


def _snapshot(s: Session) -> tuple:
    clips = [replace(c, layer=replace(c.layer) if c.layer else None) for c in s.clips]
    tracks = [replace(t) for t in s.tracks]
    return clips, tracks, dict(s.palette), copy.deepcopy(s.sounds), dict(s.sound_rev)


def _restore(s: Session, snap: tuple) -> None:
    s.clips, s.tracks, s.palette, s.sounds, s.sound_rev = snap


def apply_edit(sid: str, op: dict) -> dict:
    """Apply one edit from the timeline and return the new state (with a fresh preview)."""
    s = get_session(sid)
    with s.lock:
        s.message = ""
        kind = op.get("op")
        try:
            if kind == "undo":
                if not s.undo:
                    raise StudioError("Nothing to undo.")
                s.redo.append(_snapshot(s))
                _restore(s, s.undo.pop())
            elif kind == "redo":
                if not s.redo:
                    raise StudioError("Nothing to redo.")
                s.undo.append(_snapshot(s))
                _restore(s, s.redo.pop())
            else:
                before = _snapshot(s)
                _apply(s, kind, op)
                s.undo.append(before)
                del s.undo[:-MAX_UNDO]
                s.redo.clear()
        except (StudioError, StableAudioError, BackendUnsupported) as e:
            return state(s, error=str(e))
        render_preview(s)
        return state(s)


def _apply(s: Session, kind: str, op: dict) -> None:
    duration = s.seed.analysis.duration
    if kind == "move":
        for item in op.get("clips") or [{"id": op["id"], "start": op["start"]}]:
            c = s.clip(item["id"])
            c.start = float(np.clip(float(item["start"]), -s.lead(c), duration - 0.05))
    elif kind == "gain":
        s.clip(op["id"]).gain_db = float(np.clip(float(op["db"]), -40, 12))
    elif kind == "mute":
        c = s.clip(op["id"])
        c.mute = bool(op.get("value", not c.mute))
    elif kind == "delete":
        ids = set(op.get("ids") or [op["id"]])
        s.clips = [c for c in s.clips if c.id not in ids]
    elif kind == "duplicate":
        src = s.clip(op["id"])
        new = replace(src, id=_new_id(s), layer=replace(src.layer) if src.layer else None)
        if "hit" in op:  # sound effects are placed by where they hit, not where their audio starts
            new.start = float(op["hit"]) - s.lead(new)
        else:
            new.start = float(op.get("start", src.start + s.length(src)))
        if src.track == "sfx":
            new.variant = src.variant + 1
        s.clips.append(new)
        s.message = f"Duplicated at {fmt_time(max(0.0, new.start + s.lead(new)))}"
    elif kind == "add_sound":
        sound_id = op["sound"]
        if sound_id not in s.palette:
            raise StudioError("Unknown sound.")
        same = [c for c in s.clips if c.sound_id == sound_id]
        gain = float(np.median([c.gain_db for c in same])) if same else s.seed.settings.sfx_level_db
        new = Clip(_new_id(s), "sfx", 0.0, gain, sound_id=sound_id, variant=len(same))
        new.start = float(op["hit"]) - s.lead(new)
        s.clips.append(new)
        s.message = f"Added '{sound_id}' at {fmt_time(max(0.0, float(op['hit'])))}"
    elif kind == "swap":
        c = s.clip(op["id"])
        if c.track != "sfx" or op["sound"] not in s.palette:
            raise StudioError("Only sound-effect clips can swap sounds.")
        hit = c.start + s.lead(c)
        c.sound_id = op["sound"]
        c.start = hit - s.lead(c)
    elif kind == "fade":
        c = s.clip(op["id"])
        if c.layer is None:
            raise StudioError("Fades are for beats and fills.")
        if "fade_in" in op:
            c.layer.fade_in = float(np.clip(float(op["fade_in"]), 0.0, 8.0))
        if "fade_out" in op:
            c.layer.fade_out = float(np.clip(float(op["fade_out"]), 0.0, 8.0))
    elif kind == "under":  # how far each part of the original song goes down underneath a beat
        c = s.clip(op["id"])
        if c.layer is None:
            raise StudioError("Only beats and fills change the song underneath.")
        db = float(np.clip(float(op["db"]), -120, 0))
        if not s.seed.stems:  # one song, ducked as a whole
            c.layer.duck_db, c.layer.replace = abs(db), db <= -90
        else:
            stems = [t.id[5:] for t in s.tracks if t.id.startswith("orig:")]
            if c.layer.stem_db is None:
                full = -120.0 if c.layer.replace else -abs(c.layer.duck_db)
                c.layer.stem_db = {k: full for k in stems}
            c.layer.stem_db = {**c.layer.stem_db, op["stem"]: db}
            c.layer.replace = False
    elif kind == "track":
        t = s.track(op["track"])
        if "gain_db" in op:
            t.gain_db = float(np.clip(float(op["gain_db"]), -40, 12))
        if "mute" in op:
            t.mute = bool(op["mute"])
        if "solo" in op:
            t.solo = bool(op["solo"])
    elif kind == "regen_sound":
        _regen_sound(s, op["sound"], (op.get("prompt") or "").strip())
    elif kind == "regen_clip":
        _regen_layer(s, s.clip(op["id"]), (op.get("prompt") or "").strip())
    else:
        raise StudioError(f"Unknown edit '{kind}'.")


def _next_seed(s: Session) -> int:
    s.regen_count += 1
    return int(s.seed.settings.seed) + 7919 * s.regen_count


def _regen_sound(s: Session, sound_id: str, prompt: str) -> None:
    """New take of a palette sound (optionally with a rewritten prompt); every clip using it updates."""
    if sound_id not in s.palette:
        raise StudioError("Unknown sound.")
    info = s.sounds[sound_id]
    prompt = prompt or info["prompt"]
    hits = {c.id: c.start + s.lead(c) for c in s.clips if c.sound_id == sound_id}
    notes: list[str] = []
    backend = make_backend(s.seed.settings.backend)
    s.palette[sound_id] = make_sound(backend, sound_id, prompt, info["weight"], _next_seed(s), s.seed.ref_lufs,
                                     SAMPLE_RATE, notes.append)
    s.sounds[sound_id] = {**info, "prompt": prompt}
    s.sound_rev[sound_id] = s.sound_rev.get(sound_id, 0) + 1
    for c in s.clips:
        if c.id in hits:  # keep each hit where it was: the new sound's attack may differ
            c.start = hits[c.id] - s.lead(c)
    s.message = " ".join(notes) or f"New take of '{sound_id}' on {len(hits)} clip{'s' if len(hits) != 1 else ''}."


def _regen_layer(s: Session, c: Clip, prompt: str) -> None:
    """New take of a beat or fill at the clip's current position."""
    if c.layer is None:
        raise StudioError("Regenerate sound effects from the sound list instead.")
    seed, analysis, layer = s.seed, s.seed.analysis, c.layer
    prompt = prompt or layer.prompt
    span_len = (layer.span[1] - layer.span[0]) if layer.span else s.length(c)
    span = Section(max(0.0, c.start), min(analysis.duration, c.start + span_len))
    backend = make_backend(seed.settings.backend)
    notes: list[str] = []
    kind = layer.meta.get("kind", "beat")
    if kind == "inpaint":
        new = _inpaint_layer(backend, prompt, analysis, span, seed.base, _next_seed(s), SAMPLE_RATE)
    else:
        level = layer.level_lufs if layer.level_lufs is not None else seed.ref_lufs
        new = _beat_layer(backend, prompt, analysis, span, _next_seed(s), SAMPLE_RATE, level_lufs=level,
                          duck_db=layer.duck_db, label=layer.label, say=notes.append,
                          song=seed.base if kind == "beat" else None)
        new.audio = polish_generated(new.audio, SAMPLE_RATE, carve_vocals=bool(layer.meta.get("carve")))
    c.layer = replace(layer, audio=new.audio, prompt=prompt, span=(span.start, span.end),
                      fade_in=layer.fade_in, fade_out=layer.fade_out, replace=new.replace or layer.replace)
    c.start = new.start
    s.message = " ".join(notes) or f"New take of the {layer.label} at {fmt_time(span.start)}."


# --------------------------------------------------------------------------- state for the browser


def _url(path: Path) -> str:
    return "gradio_api/file=" + quote(str(path).replace("\\", "/"), safe="/:")


def _peaks(audio: np.ndarray, buckets: int) -> list[float]:
    if audio.size == 0:
        return []
    level = np.abs(audio).max(axis=1)
    buckets = max(1, min(buckets, len(level)))
    edges = np.linspace(0, len(level), buckets + 1).astype(int)
    out = np.maximum.reduceat(level, edges[:-1])
    top = max(float(out.max()), 1e-6)
    return [round(float(v) / top, 3) for v in out]


def _sound_file(s: Session, sound_id: str) -> Path:
    path = s.dir / f"sound_{sound_id}_{s.sound_rev.get(sound_id, 0)}.wav"
    if not path.exists():
        write_wav(path, s.palette[sound_id][0])
    return path


_static_cache: dict[str, dict] = {}


def _static(s: Session) -> dict:
    """The parts of the state that never change in a session (song waveforms, beat grid)."""
    if s.id in _static_cache:
        return _static_cache[s.id]
    seed = s.seed
    sources = seed.stems if seed.stems else {"mix": seed.base}
    duration = seed.analysis.duration
    buckets = int(min(4000, max(400, duration * 40)))
    locked = []
    if not seed.whole:
        t = 0.0
        for r in sorted(seed.regions, key=lambda r: r.start):
            if r.start > t:
                locked.append([t, r.start])
            t = max(t, r.end)
        if t < duration:
            locked.append([t, duration])
    out = {
        "duration": duration,
        "tempo": seed.analysis.tempo,
        "beats": [round(float(b), 3) for b in seed.analysis.grid],
        "locked": locked,
        "video_url": _url(Path(seed.video_path)),
        "orig_peaks": {f"orig:{k}": _peaks(v, buckets) for k, v in sources.items()},
        "hits": [[round(h.time, 3), round(h.strength, 2)] for h in seed.analysis.hits],
    }
    _static_cache[s.id] = out
    return out


def state(s: Session, error: str = "") -> dict:
    clips = []
    for c in s.clips:
        length = s.length(c)
        if c.track == "sfx":
            info = s.sounds[c.sound_id]
            label, peaks = c.sound_id, _peaks(s.sound_audio(c), 40)
            extra = {"sound": c.sound_id, "weight": info["weight"]}
        else:
            label, peaks = c.layer.label, _peaks(c.layer.audio, int(min(900, max(40, length * 30))))
            extra = {
                "prompt": c.layer.prompt,
                "kind": c.layer.meta.get("kind", "beat"),
                "fade_in": c.layer.fade_in,
                "fade_out": c.layer.fade_out,
                "under": (c.layer.stem_db if (s.seed.stems and c.layer.stem_db is not None)
                          else {"mix": -120.0 if c.layer.replace else -abs(c.layer.duck_db)}),
            }
        clips.append({"id": c.id, "track": c.track, "start": round(c.start, 4), "length": round(length, 4),
                      "lead": round(s.lead(c), 4), "gain_db": round(c.gain_db, 2), "mute": c.mute, "label": label,
                      "peaks": peaks, **extra})
    sounds = [
        {"id": k, "prompt": v["prompt"], "weight": v["weight"], "used_for": v.get("used_for", ""),
         "count": sum(1 for c in s.clips if c.sound_id == k), "url": _url(_sound_file(s, k))}
        for k, v in s.sounds.items()
    ]
    return {
        "sid": s.id,
        "version": s.version,
        **_static(s),
        "preview_url": _url(s.preview) if s.preview else "",
        "tracks": [{"id": t.id, "name": t.name, "gain_db": t.gain_db, "mute": t.mute, "solo": t.solo} for t in s.tracks],
        "clips": clips,
        "sounds": sounds,
        "can_undo": bool(s.undo),
        "can_redo": bool(s.redo),
        "backend": s.seed.settings.backend,
        "message": s.message,
        "error": error,
    }
