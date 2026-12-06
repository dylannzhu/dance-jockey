"""The studio: edit a generated soundtrack clip by clip, like a DAW.

A generation becomes a session of tracks (the original song or its stems, sound effects, style
beats, fills) holding clips. The browser timeline sends small edit operations (move, gain, mute,
swap sound, regenerate...); each one updates the session, re-renders a quick preview mix and returns
the new state. Export runs the full mix and master and writes the video.
"""

from __future__ import annotations

import copy
import itertools
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .backends import BackendUnsupported, make_backend
from .config import SAMPLE_RATE
from .mastering import match_loudness, polish_generated
from .media import mux_video, write_wav
from .mixer import Layer, SfxEvent, _fade_shape, attack_time, db_to_gain
from .music import fit_loop_to_tempo
from .prompt_formula import tidy_free_text
from .pipeline import (
    INTENSITY, StudioSeed, _beat_layer, _fit_section, _follow_song, _highpass, _inpaint_layer, freeze_cuts, make_sound, mixdown,
)
from .sections import Section, fmt_time
from .stable_audio import StableAudioError
from .styles import SOUND_WEIGHTS
from . import voice_sketch

MAX_SESSIONS = 4  # sessions hold the whole song and its stems in memory
MAX_UNDO = 60
MIN_CLIP = 0.02  # shortest clip a trim or split may leave, seconds
DECLICK = 0.005
STEM_NAMES = {"vocals": "Vocals", "drums": "Drums", "bass": "Bass", "other": "Other / melody", "mix": "Original song"}
LAYER_TRACK = {"beat": "beats", "inpaint": "beats", "fill": "fills", "custom": "custom"}
LAYER_TRACKS = ("beats", "fills", "custom")
# What the studio's "Create" tab can ask Stable Audio for.
ASSET_KINDS = {
    "hit": "One-shot hit",  # trimmed to a tight one-shot, lands on the sound-effects lane
    "loop": "Loop / beat",  # stretched to the song's tempo, starts on its first beat
    "sound": "Sound / texture",  # kept whole: risers, ambiences, vocal chops, swells...
    "voice": "Voice sketch",  # a sung tune or beatboxed rhythm, turned into the prompted sound (audio-to-audio)
}
MAX_ASSET_SECONDS = 30.0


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
    # Non-destructive trim: the clip plays its source from `offset` seconds for `dur` seconds (None: to the end).
    offset: float = 0.0
    dur: float | None = None
    # Fades for sound-effect clips (beats and fills keep theirs on the layer).
    fade_in: float = 0.0
    fade_out: float = 0.0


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
    clipboard: list[Clip] = field(default_factory=list)  # copied clips (not part of undo)
    # Sounds made in the Create tab. Generating costs credits, so they outlive undo.
    library: list[dict] = field(default_factory=list)
    # Add the Edit tab's music notes to what's prompted in the studio (Create, new takes).
    use_notes: bool = True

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

    def source(self, c: Clip) -> np.ndarray:
        """The clip's whole, untrimmed audio."""
        return self.sound_audio(c) if c.track == "sfx" else c.layer.audio

    def src_len(self, c: Clip) -> float:
        return len(self.source(c)) / SAMPLE_RATE

    def audio(self, c: Clip) -> np.ndarray:
        """The part of the source the clip plays, after trimming."""
        src = self.source(c)
        a = min(len(src), int(round(c.offset * SAMPLE_RATE)))
        b = len(src) if c.dur is None else min(len(src), a + int(round(c.dur * SAMPLE_RATE)))
        return src[a:b]

    def lead(self, c: Clip) -> float:
        """Seconds from the clip's start to its hit (sound effects); 0 if the hit was trimmed away."""
        return max(0.0, attack_time(self.sound_audio(c)) - c.offset) if c.track == "sfx" else 0.0

    def length(self, c: Clip) -> float:
        return len(self.audio(c)) / SAMPLE_RATE

    def end(self, c: Clip) -> float:
        return c.start + self.length(c)

    def fades(self, c: Clip) -> tuple[float, float]:
        return (c.layer.fade_in, c.layer.fade_out) if c.layer else (c.fade_in, c.fade_out)

    def set_fades(self, c: Clip, fade_in: float | None = None, fade_out: float | None = None) -> None:
        target = c.layer if c.layer else c
        if fade_in is not None:
            target.fade_in = float(np.clip(fade_in, 0.0, 8.0))
        if fade_out is not None:
            target.fade_out = float(np.clip(fade_out, 0.0, 8.0))

    def trimmed(self, c: Clip) -> bool:
        return c.offset > 1e-6 or c.dur is not None


SESSIONS: dict[str, Session] = {}
_sessions_lock = threading.Lock()


# --------------------------------------------------------------------------- building a session


def create_session(seed: StudioSeed) -> Session:
    sid = uuid.uuid4().hex[:12]
    sdir = seed.analysis.work_dir / f"studio_{sid}"
    sdir.mkdir(parents=True, exist_ok=True)
    s = Session(sid, seed, sdir, [], [], dict(seed.palette), copy.deepcopy(seed.sounds))
    stem_keys = list(seed.stems) if seed.stems else ["mix"]
    replaced = getattr(seed.analysis, "replaced_song", False)  # a new track from the dance: the song is left out
    s.tracks = [Track(f"orig:{k}", "Your song (not used)" if replaced else STEM_NAMES.get(k, k.title())) for k in stem_keys]
    # With no song (none in the video, or a new track), the fill is the music bed under everything.
    s.tracks += [Track("sfx", "Sound effects"), Track("beats", "Style beats"),
                 Track("fills", "Music bed" if seed.analysis.music.silent else "Fills"), Track("custom", "Your sounds")]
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
    events, lane_layers, track_db = mix_parts(s)
    return events, [layer for _, layer in lane_layers], track_db


def mix_parts(s: Session) -> tuple[list[SfxEvent], list[tuple[str, Layer]], dict[str, float]]:
    """Like build_mix_inputs, but each layer comes with the track it's on (for the DAW export)."""
    audible = _audible(s)
    gains = {t.id: t.gain_db for t in s.tracks}
    events, layers = [], []
    for c in s.clips:
        if c.mute or not audible[c.track]:
            continue
        audio = s.audio(c)
        if len(audio) == 0:
            continue
        # Cut edges get at least a few milliseconds of fade so splits and trims never click.
        declick = DECLICK if s.trimmed(c) else 0.0
        fade_in, fade_out = s.fades(c)
        if c.track == "sfx":
            start = c.start
            if start < 0:  # starts before the video: drop the part before 0
                audio, start = audio[int(round(-start * SAMPLE_RATE)):], 0.0
            if fade_in or fade_out or declick:
                audio = audio * _fade_shape(len(audio), int(max(fade_in, declick) * SAMPLE_RATE),
                                            int(max(fade_out, declick) * SAMPLE_RATE))[:, None]
            role = SOUND_WEIGHTS[s.sounds[c.sound_id]["weight"]]["role"]
            events.append(SfxEvent(start, audio, c.gain_db + gains["sfx"], role, c.sound_id, c.variant))
        else:
            layers.append((c.track, replace(c.layer, audio=audio, start=c.start, gain_db=c.gain_db + gains[c.track],
                                  fade_in=max(fade_in, declick), fade_out=max(fade_out, declick))))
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
                        SAMPLE_RATE, track_db=track_db, preview=True,
                        cuts=freeze_cuts(seed.settings, seed.freezes), cut_style=seed.settings.freeze_cuts,
                        dense=seed.settings.adventure in INTENSITY)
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
                                 seed.settings.master_target, SAMPLE_RATE, track_db=track_db,
                                 cuts=freeze_cuts(seed.settings, seed.freezes), cut_style=seed.settings.freeze_cuts,
                        dense=seed.settings.adventure in INTENSITY)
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
    _keep_library_sounds(s)


def _keep_library_sounds(s: Session) -> None:
    """Hits made in the Create tab stay in the palette even when undo goes back before them."""
    for a in s.library:
        if a["kind"] == "hit" and a["sound_id"] not in s.palette:
            s.palette[a["sound_id"]] = a["variants"]
            s.sounds[a["sound_id"]] = {"prompt": a["prompt"], "weight": a["weight"], "used_for": "made in the studio"}
            s.sound_rev.setdefault(a["sound_id"], 0)


def apply_edit(sid: str, op: dict) -> dict:
    """Apply one edit from the timeline and return the new state (with a fresh preview)."""
    s = get_session(sid)
    with s.lock:
        s.message = ""
        kind = op.get("op")
        try:
            if kind == "copy":  # changes nothing in the mix: no undo step, no new preview
                _copy(s, op.get("ids") or [])
                return state(s)
            if kind == "create":  # adds to the library only (the mix is unchanged until it's placed)
                asset = _create_asset(s, op)
                if op.get("place_at") is None:
                    return state(s)
                op = {"op": "place", "asset": asset["id"], "time": op["place_at"], "made": s.message}
                kind = "place"
            if kind == "use_notes":  # a preference, not an edit: no undo step, no new preview
                s.use_notes = bool(op.get("on"))
                s.message = (f"Your music notes ('{_notes(s)}') are added to what you prompt here." if s.use_notes
                             else "Prompts here use only what you type.")
                return state(s)
            if kind == "drop_asset":
                s.library = [a for a in s.library if a["id"] != op.get("asset")]
                s.message = "Removed from your sounds (clips already placed keep playing)."
                return state(s)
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
    elif kind == "gain":  # {"id", "db"} | {"clips": [{"id", "db"}]} | {"ids", "delta"}
        if "ids" in op:
            items = [(s.clip(i), s.clip(i).gain_db + float(op["delta"])) for i in op["ids"]]
        else:
            items = [(s.clip(it["id"]), float(it["db"])) for it in (op.get("clips") or [op])]
        for c, value in items:
            c.gain_db = float(np.clip(value, -40, 12))
    elif kind == "mute":
        cs = [s.clip(i) for i in (op.get("ids") or [op["id"]])]
        value = op.get("value", not all(c.mute for c in cs))
        for c in cs:
            c.mute = bool(value)
    elif kind == "split":
        _split(s, float(op["time"]), op.get("ids"))
    elif kind == "trim":
        _trim(s, s.clip(op["id"]), op)
    elif kind == "cut":
        _copy(s, op["ids"])
        ids = set(op["ids"])
        s.clips = [c for c in s.clips if c.id not in ids]
        s.message = f"Cut {len(ids)} clip{'s' if len(ids) != 1 else ''}"
    elif kind == "paste":
        _paste(s, float(op["time"]))
    elif kind == "place":
        _place(s, op["asset"], float(op["time"]), op.get("track"))
        made = (op.get("made") or "").replace(": drag it onto the timeline.", ".")
        if made:  # generate & place: keep what the generation said (e.g. a voice take's tempo and key notes)
            s.message = f"{made} {s.message}."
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
        c.offset, c.dur = 0.0, None  # a different sound has a different length
        c.start = hit - s.lead(c)
    elif kind == "fade":
        for i in op.get("ids") or [op["id"]]:
            c = s.clip(i)
            s.set_fades(c, float(op["fade_in"]) if "fade_in" in op else None,
                        float(op["fade_out"]) if "fade_out" in op else None)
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


def _clone(s: Session, c: Clip, **changes) -> Clip:
    return replace(c, id=_new_id(s), layer=replace(c.layer) if c.layer else None, **changes)


def _split(s: Session, t: float, ids: list[str] | None) -> None:
    """Cut clips in two at time t: the selected ones, or every clip under t when none are given."""
    targets = [s.clip(i) for i in ids] if ids else list(s.clips)
    done = 0
    for c in targets:
        cut = t - c.start
        length = s.length(c)
        if cut < MIN_CLIP or cut > length - MIN_CLIP:
            continue
        fade_in, fade_out = s.fades(c)
        right = _clone(s, c, start=t, offset=c.offset + cut, dur=length - cut)
        c.dur = cut
        s.set_fades(c, fade_in, 0.0)  # the cut edges only get the short de-click fade
        s.set_fades(right, 0.0, fade_out)
        s.clips.insert(s.clips.index(c) + 1, right)
        done += 1
    if not done:
        raise StudioError("Nothing to split there: put the playhead inside a clip"
                          + (" you selected." if ids else "."))
    s.message = f"Split {done} clip{'s' if done != 1 else ''} at {fmt_time(t)}"


def _trim(s: Session, c: Clip, op: dict) -> None:
    """Move a clip's start or end edge (non-destructive), or restore its full length."""
    if op.get("reset"):
        c.start -= c.offset
        c.offset, c.dur = 0.0, None
        return
    src_len, end = s.src_len(c), s.end(c)
    t = float(op["time"])
    if op.get("edge") == "start":
        t = float(np.clip(t, c.start - c.offset, end - MIN_CLIP))
        c.offset += t - c.start
        c.start = t
        c.dur = end - t
    else:
        c.dur = float(np.clip(t - c.start, MIN_CLIP, src_len - c.offset))
    if c.offset <= 1e-6 and c.dur is not None and c.dur >= src_len - 1e-4:
        c.offset, c.dur = 0.0, None  # back to full length


def _copy(s: Session, ids: list[str]) -> None:
    clips = [s.clip(i) for i in ids]
    if not clips:
        raise StudioError("Select clips to copy first.")
    s.clipboard = [replace(c, layer=replace(c.layer) if c.layer else None) for c in clips]
    s.message = f"Copied {len(clips)} clip{'s' if len(clips) != 1 else ''}"


def _paste(s: Session, t: float) -> None:
    """Paste the clipboard so its first hit (or start) lands at t, keeping the clips' spacing."""
    if not s.clipboard:
        raise StudioError("Nothing to paste: copy or cut clips first.")
    anchor = min(c.start + s.lead(c) for c in s.clipboard)
    duration = s.seed.analysis.duration
    for src in s.clipboard:
        new = _clone(s, src, start=src.start + (t - anchor))
        if new.track == "sfx" and new.sound_id not in s.palette:
            continue
        new.start = float(np.clip(new.start, -s.lead(new), duration - 0.05))
        s.clips.append(new)
    n = len(s.clipboard)
    s.message = f"Pasted {n} clip{'s' if n != 1 else ''} at {fmt_time(max(0.0, t))}"


def _notes(s: Session) -> str:
    return " ".join((s.seed.settings.extra_prompt or "").split())


def with_notes(s: Session, prompt: str) -> str:
    """The prompt with the producer's music notes added (once), when they're switched on. The notes
    go before the tempo and key, which tidy_free_text adds at the end."""
    notes = _notes(s)
    if not (s.use_notes and notes) or notes.lower() in prompt.lower():
        return prompt
    return f"{prompt.rstrip(' ,.')}, {notes}"


def _label(prompt: str) -> str:
    words = prompt.split()
    return " ".join(words[:5]) + ("…" if len(words) > 5 else "")


def _sound_id(s: Session, prompt: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", " ".join(prompt.lower().split()[:3])).strip("_")[:24] or "sound"
    sid, n = base, 2
    while sid in s.palette or any(a.get("sound_id") == sid for a in s.library):
        sid, n = f"{base}_{n}", n + 1
    return sid


def _generate_audio(s: Session, kind: str, prompt: str, seconds: float) -> np.ndarray:
    """A loop (on the song's tempo, starting on its first beat) or a whole sound, levelled to the song."""
    backend = make_backend(s.seed.settings.backend)
    ref = s.seed.ref_lufs
    if kind == "loop":
        bpm = float(s.seed.analysis.tempo)
        text = tidy_free_text(prompt, "Music", bpm=bpm, key=getattr(s.seed.analysis, "key", None))
        raw = backend.loop(text, seconds + 1.0, bpm, _next_seed(s))
        fit = fit_loop_to_tempo(raw, SAMPLE_RATE, bpm)
        if not fit.matched:
            s.message = (f"The loop came back at {fit.measured_bpm or 0:.0f} BPM, too far from {bpm:.0f} to stretch "
                         "cleanly, so it may drift off the beat. Try a new take.")
        audio = fit.audio[int(round(fit.phase * SAMPLE_RATE)):]  # starts on its first beat
        audio = audio[: int(seconds * SAMPLE_RATE)]
        audio = match_loudness(audio, ref - 3.0, SAMPLE_RATE)
    else:
        raw = backend.sfx(tidy_free_text(prompt, "SFX"), seconds, _next_seed(s), "texture")
        audio = match_loudness(_highpass(raw, SAMPLE_RATE), ref - 6.0, SAMPLE_RATE)
    return polish_generated(audio.astype(np.float32), SAMPLE_RATE)


def _create_asset(s: Session, op: dict) -> dict:
    """Prompt Stable Audio for a new sound and keep it in the library, ready to drag onto the timeline."""
    prompt = " ".join((op.get("prompt") or "").split())
    if not prompt:
        raise StudioError("Describe the sound you want first.")
    prompt = with_notes(s, prompt)
    op = {**op, "prompt": prompt}  # everything below (a voice take too) uses the prompt with the notes
    kind = op.get("kind", "hit")
    if kind not in ASSET_KINDS:
        raise StudioError(f"Unknown kind of sound '{kind}'.")
    aid = f"a{len(s.library) + 1}_{uuid.uuid4().hex[:4]}"
    asset = {"id": aid, "kind": kind, "prompt": prompt}
    if kind == "voice":
        voice, audio, notes = _voice_take(s, aid, op)
        asset.update(seconds=len(audio) / SAMPLE_RATE, audio=audio, voice=voice)
        s.message = " ".join(notes + [f"Made '{_label(prompt)}' from your {voice['kind']}: drag it onto the timeline."])
    elif kind == "hit":
        weight = op.get("weight") if op.get("weight") in SOUND_WEIGHTS else "medium"
        sound_id = _sound_id(s, prompt)
        notes: list[str] = []
        variants = make_sound(make_backend(s.seed.settings.backend), sound_id, prompt, weight, _next_seed(s),
                              s.seed.ref_lufs, SAMPLE_RATE, notes.append, tone=s.seed.tone,
                              key=getattr(s.seed.analysis, "key", None))
        asset.update(sound_id=sound_id, weight=weight, variants=variants, audio=variants[0])
        _keep_library_sounds_one(s, asset)
        s.message = " ".join(notes) or f"Made '{sound_id}': drag it onto the timeline."
    else:
        seconds = float(np.clip(float(op.get("seconds") or 8.0), 1.0, MAX_ASSET_SECONDS))
        s.message = ""
        asset.update(seconds=seconds, audio=_generate_audio(s, kind, prompt, seconds))
        s.message = s.message or f"Made '{_label(prompt)}': drag it onto the timeline."
    asset["path"] = write_wav(s.dir / f"asset_{aid}.wav", asset["audio"])
    s.library.insert(0, asset)
    return asset


def _voice_take(s: Session, aid: str, op: dict) -> tuple[dict, np.ndarray, list[str]]:
    """Save the recorded take, fit it to the song and turn it into the prompted sound."""
    try:
        path = voice_sketch.save_take(op.get("audio") or "", s.dir / f"voice_{aid}_raw.wav")
        take = voice_sketch.load_take(path, SAMPLE_RATE)
        kind = op.get("voice_kind") if op.get("voice_kind") in ("tune", "beat") else None
        notes: list[str] = []
        if kind is None:
            kind, share = voice_sketch.classify(take, SAMPLE_RATE)
            notes.append(f"Heard a {kind} ({share:.0%} of it has a clear pitch).")
        bpm = float(s.seed.analysis.tempo)
        fitted, fit_notes = voice_sketch.prepare(take, SAMPLE_RATE, bpm, kind)
        notes += fit_notes
    except voice_sketch.VoiceError as e:
        raise StudioError(str(e)) from None
    song_key = getattr(s.seed.analysis, "key", None)
    if kind == "tune":
        warn = voice_sketch.key_note(fitted, SAMPLE_RATE, song_key)
        if warn:
            notes.append(warn)
    guide = write_wav(s.dir / f"voice_{aid}.wav", fitted)
    voice = {"path": str(guide), "kind": kind, "strength": voice_sketch.strength_for(kind, float(op.get("follow", 0.5)))}
    return voice, _voice_audio(s, op.get("prompt", ""), voice), notes


def _voice_audio(s: Session, prompt: str, voice: dict) -> np.ndarray:
    """Stable Audio audio-to-audio from a fitted voice take: its timing (and melody), the prompt's sound."""
    a = s.seed.analysis
    text = voice_sketch.voice_prompt(prompt, voice["kind"], float(a.tempo), getattr(a, "key", None))
    path = Path(voice["path"])
    seconds = sf_seconds(path)
    raw = make_backend(s.seed.settings.backend).guided(path, text, seconds, voice["strength"], _next_seed(s))
    audio = raw[: int(round(seconds * SAMPLE_RATE))]
    audio = match_loudness(_highpass(audio, SAMPLE_RATE), s.seed.ref_lufs - 3.0, SAMPLE_RATE)
    return polish_generated(audio.astype(np.float32), SAMPLE_RATE)


def sf_seconds(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return info.frames / info.samplerate


def _keep_library_sounds_one(s: Session, a: dict) -> None:
    s.palette[a["sound_id"]] = a["variants"]
    s.sounds[a["sound_id"]] = {"prompt": a["prompt"], "weight": a["weight"], "used_for": "made in the studio"}
    s.sound_rev[a["sound_id"]] = s.sound_rev.get(a["sound_id"], -1) + 1


def _place(s: Session, asset_id: str, t: float, track: str | None) -> None:
    """Put a library sound on the timeline at t (for hits: where the hit lands)."""
    a = next((x for x in s.library if x["id"] == asset_id), None)
    if a is None:
        raise StudioError("That sound is no longer in your library.")
    duration = s.seed.analysis.duration
    if a["kind"] == "hit":
        _keep_library_sounds(s)
        new = Clip(_new_id(s), "sfx", 0.0, 0.0, sound_id=a["sound_id"])
        new.start = float(np.clip(t - s.lead(new), -s.lead(new), duration - 0.05))
        s.clips.append(new)
        s.message = f"Placed '{a['sound_id']}' at {fmt_time(max(0.0, t))}"
        return
    track = track if track in LAYER_TRACKS else "custom"
    t = float(np.clip(t, 0.0, duration - 0.05))
    length = len(a["audio"]) / SAMPLE_RATE
    layer = Layer(start=t, audio=a["audio"], fade_in=0.0 if a["kind"] == "loop" else 0.02, fade_out=0.3, duck_db=0.0,
                  label=_label(a["prompt"]), prompt=a["prompt"], span=(t, t + length),
                  meta={"kind": "custom", "asset_kind": a["kind"], "seconds": a["seconds"], "asset": a["id"],
                        **({"voice": a["voice"]} if a.get("voice") else {})})
    s.clips.append(Clip(_new_id(s), track, t, layer=layer))
    s.message = f"Placed '{_label(a['prompt'])}' at {fmt_time(t)}"


def _next_seed(s: Session) -> int:
    s.regen_count += 1
    return int(s.seed.settings.seed) + 7919 * s.regen_count


def _regen_sound(s: Session, sound_id: str, prompt: str) -> None:
    """New take of a palette sound (optionally with a rewritten prompt); every clip using it updates."""
    if sound_id not in s.palette:
        raise StudioError("Unknown sound.")
    info = s.sounds[sound_id]
    prompt = with_notes(s, prompt) if prompt else info["prompt"]
    hits = {c.id: c.start + s.lead(c) for c in s.clips if c.sound_id == sound_id}
    notes: list[str] = []
    backend = make_backend(s.seed.settings.backend)
    s.palette[sound_id] = make_sound(backend, sound_id, prompt, info["weight"], _next_seed(s), s.seed.ref_lufs,
                                     SAMPLE_RATE, notes.append, tone=s.seed.tone,
                                     key=getattr(s.seed.analysis, "key", None))
    s.sounds[sound_id] = {**info, "prompt": prompt}
    s.sound_rev[sound_id] = s.sound_rev.get(sound_id, 0) + 1
    for c in s.clips:
        if c.id in hits:  # keep each hit where it was: the new sound's attack may differ
            c.offset, c.dur = 0.0, None
            c.start = hits[c.id] - s.lead(c)
    s.message = " ".join(notes) or f"New take of '{sound_id}' on {len(hits)} clip{'s' if len(hits) != 1 else ''}."


def _regen_layer(s: Session, c: Clip, prompt: str) -> None:
    """New take of a beat or fill at the clip's current position."""
    if c.layer is None:
        raise StudioError("Regenerate sound effects from the sound list instead.")
    seed, analysis, layer = s.seed, s.seed.analysis, c.layer
    prompt = with_notes(s, prompt) if prompt else layer.prompt
    # A remix section is the dance's full music (the song switches style there), not drums alone.
    remix = layer.meta.get("mode") in ("remix", "switch")
    if layer.meta.get("kind") in ("beat", "fill"):  # a typed prompt gets the formula's tag and tempo
        bed = layer.meta.get("kind") == "fill" and analysis.music.silent
        prompt = tidy_free_text(prompt, "Music" if (bed or remix) else "Instrument", bpm=analysis.tempo,
                                key=getattr(analysis, "key", None) if remix else None)
    span_len = (layer.span[1] - layer.span[0]) if layer.span else s.length(c)
    lead_in = float(layer.meta.get("preroll", 0.0))  # a beat's clip starts this far before its bar line
    span = Section(max(0.0, c.start + lead_in), min(analysis.duration, c.start + lead_in + span_len))
    backend = make_backend(seed.settings.backend)
    notes: list[str] = []
    kind = layer.meta.get("kind", "beat")
    if kind == "custom":
        akind = layer.meta.get("asset_kind", "sound")
        seconds = float(layer.meta.get("seconds", s.src_len(c)))
        if akind == "voice" and layer.meta.get("voice"):  # a new take from the same recording
            audio = _voice_audio(s, prompt, layer.meta["voice"])
        else:
            audio = _generate_audio(s, akind, prompt, seconds)
        c.layer = replace(layer, audio=audio, prompt=prompt, label=_label(prompt))
        c.offset, c.dur = 0.0, None
        s.message = f"New take of '{_label(prompt)}'."
        return
    if kind == "inpaint":
        new = _inpaint_layer(backend, prompt, analysis, span, seed.base, _next_seed(s), SAMPLE_RATE)
    else:
        level = layer.level_lufs if layer.level_lufs is not None else seed.ref_lufs
        new = _beat_layer(backend, prompt, analysis, span, _next_seed(s), SAMPLE_RATE, level_lufs=level,
                          duck_db=layer.duck_db, label=layer.label, say=notes.append,
                          song=seed.base if kind == "beat" else None,
                          tone=None if (remix or (kind == "fill" and analysis.music.silent)) else seed.tone,
                          drums_only=seed.stems is not None and not remix,
                          guide=layer.meta.get("guide_cfg"))  # a new take follows the same rhythm guide
        new.audio = polish_generated(new.audio, SAMPLE_RATE, carve_vocals=bool(layer.meta.get("carve")))
    audio = new.audio
    if kind == "beat" and not analysis.music.silent:
        # Fit the new take where it'll play, like the first one was (level, and no peakier than the
        # song there). The clip's gain already holds the first take's fit plus any fader move, so
        # only the difference goes into the audio and the fader move is kept.
        fit = replace(layer, audio=audio, start=new.start, gain_db=0.0, meta=dict(layer.meta))
        music = seed.base if seed.stems is None else seed.stems["drums"] + seed.stems["bass"] + seed.stems["other"]
        _follow_song(fit, music, SAMPLE_RATE, 60.0 / analysis.tempo)
        _fit_section(fit, seed.base, seed.stems, SAMPLE_RATE)
        audio = fit.audio * db_to_gain(fit.gain_db - float(layer.meta.get("fit_db", 0.0)))
    c.layer = replace(layer, audio=audio, prompt=prompt, span=(span.start, span.end),
                      fade_in=layer.fade_in, fade_out=layer.fade_out, replace=new.replace or layer.replace)
    c.start = new.start
    c.offset, c.dur = 0.0, None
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
        length, src_len = s.length(c), s.src_len(c)
        fade_in, fade_out = s.fades(c)
        common = {"offset": round(c.offset, 4), "src_len": round(src_len, 4), "fade_in": fade_in, "fade_out": fade_out}
        if c.track == "sfx":
            info = s.sounds[c.sound_id]
            label, peaks = c.sound_id, _peaks(s.sound_audio(c), 60)
            extra = {"sound": c.sound_id, "weight": info["weight"]}
        else:
            # Peaks of the whole source, so the browser can show a trim as a window onto it.
            label, peaks = c.layer.label, _peaks(c.layer.audio, int(min(900, max(40, src_len * 30))))
            extra = {
                "prompt": c.layer.prompt,
                "kind": c.layer.meta.get("kind", "beat"),
                "under": (c.layer.stem_db if (s.seed.stems and c.layer.stem_db is not None)
                          else {"mix": -120.0 if c.layer.replace else -abs(c.layer.duck_db)}),
            }
        clips.append({"id": c.id, "track": c.track, "start": round(c.start, 4), "length": round(length, 4),
                      "lead": round(s.lead(c), 4), "gain_db": round(c.gain_db, 2), "mute": c.mute, "label": label,
                      "peaks": peaks, **common, **extra})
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
        "clipboard": len(s.clipboard),
        "library": [
            {"id": a["id"], "kind": a["kind"], "prompt": a["prompt"],
             "kind_name": ASSET_KINDS[a["kind"]] + (f" ({a['voice']['kind']})" if a.get("voice") else ""),
             "label": a.get("sound_id") or _label(a["prompt"]), "weight": a.get("weight", ""),
             "seconds": round(len(a["audio"]) / SAMPLE_RATE, 3),
             "lead": round(attack_time(a["audio"]), 4) if a["kind"] == "hit" else 0.0,
             "peaks": _peaks(a["audio"], 80), "url": _url(a["path"])}
            for a in s.library
        ],
        "backend": s.seed.settings.backend,
        "notes": _notes(s),
        "use_notes": s.use_notes,
        "message": s.message,
        "error": error,
    }
