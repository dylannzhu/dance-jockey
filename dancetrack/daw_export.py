"""Export a studio session for a DAW: the producer finishes the track in their own tools.

The zip holds:
- Audio/: one WAV per track (each part of the original song, sound effects, style beats, fills,
  your sounds), every one starting at 0:00 and at the level it plays in the mix, so dropping them
  all into Ableton / Logic / FL at bar 1 rebuilds the mix. They are unmastered (no limiter).
- Kit/: every sound-effect one-shot, named with the MIDI note it's on in hits.mid, for a sampler.
- hits.mid: the dancer's hits (a drum note per kind of move, velocity = how hard it hits), the
  sound effects as placed (one note per kit sound) and markers for the style sections.
- Reference mix.wav and README.txt (tempo, key, every prompt, so more can be generated in style).

export_midi() gives the MIDI on its own (see its docstring): for a producer who wants the dance's
rhythm and arrangement to remix with their own sounds.
"""

from __future__ import annotations

import re
import shutil
import struct
import time
import zipfile
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE
from .context import describe_hit
from .media import write_wav
from .mixer import render_mix
from .pipeline import bar_beat, freeze_cuts
from .sections import fmt_time
from .studio import STEM_NAMES, Session, mix_parts

PPQ = 480
DRUM_CHANNEL = 9  # General MIDI drums
KIT_FIRST_NOTE = 60  # kit sound n plays on C3 + n
# The dancer's moves on a General MIDI drum map, so the hit track plays back sensibly on any kit.
MOVE_NOTES = {
    "drop": 36, "jump landing": 35, "stomp": 41, "footwork hit": 45, "turn": 49,
    "arm strike": 38, "arm snap": 37, "hands frame the face": 39, "body hit": 40,
    "leg hit": 41, "arm hit": 38, "hit": 42,
}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
LANE_NAMES = {"sfx": "Sound effects", "beats": "Style beats", "fills": "Fills", "custom": "Your sounds"}


def lane_names(s: Session) -> dict[str, str]:
    """The lanes' names for this session: with no song (none in the video, or a new track from the
    dance), the fill is the music bed under everything."""
    return {**LANE_NAMES, "fills": "Music bed"} if s.seed.analysis.music.silent else LANE_NAMES


def _note_name(n: int) -> str:
    return f"{NOTE_NAMES[n % 12]}{n // 12 - 2}"  # Ableton / FL naming: note 60 = C3


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9 #._-]+", "", text).strip()[:60] or "sound"


# --------------------------------------------------------------------------- MIDI


def _varlen(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _track(events: list[tuple[int, bytes]], name: str) -> bytes:
    """One MTrk chunk from (absolute tick, event bytes); a name first, end-of-track last."""
    title = name.encode("ascii", "replace")
    data = bytearray(b"\x00\xff\x03" + _varlen(len(title)) + title)
    last = 0
    for tick, ev in sorted(events, key=lambda e: (e[0], e[1][0] & 0xF0 != 0x80)):  # note-offs first
        data += _varlen(tick - last) + ev
        last = tick
    data += b"\x00\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + bytes(data)


def _notes(hits: list[tuple], tempo: float, channel: int) -> list[tuple[int, bytes]]:
    """(seconds, note, velocity[, length in seconds[, text]]) -> note on/offs at a fixed tempo. Notes
    are a 16th long unless a length is given; a text event (a move's name, a clip's label) goes with each."""
    per_sec = PPQ * tempo / 60.0
    out = []
    for h in hits:
        t, note, vel = h[:3]
        tick = max(0, int(round(t * per_sec)))
        length = max(PPQ // 16, int(round(h[3] * per_sec))) if len(h) > 3 and h[3] else PPQ // 4
        out.append((tick, bytes([0x90 | channel, note, int(np.clip(vel, 1, 127))])))
        out.append((tick + length, bytes([0x80 | channel, note, 0])))
        if len(h) > 4 and h[4]:
            text = str(h[4]).encode("ascii", "replace")[:60]
            out.append((tick, b"\xff\x01" + _varlen(len(text)) + text))
    return out


def write_midi(path: Path, tempo: float, hits: list[tuple], sfx: list[tuple], markers: list[tuple[float, str]],
               extra: list[tuple[str, int, list[tuple]]] = ()) -> Path:
    """A type-1 MIDI file: conductor (tempo, 4/4, markers), the dancer's hits on the GM drum channel,
    the sound effects, then any `extra` (track name, channel, notes) tracks."""
    per_sec = PPQ * tempo / 60.0
    usec = int(round(60_000_000 / tempo))
    conductor = [
        (0, b"\xff\x51\x03" + usec.to_bytes(3, "big")),
        (0, b"\xff\x58\x04\x04\x02\x18\x08"),  # 4/4
    ]
    for t, text in markers:
        b = text.encode("ascii", "replace")
        conductor.append((int(round(t * per_sec)), b"\xff\x06" + _varlen(len(b)) + b))
    chunks = [
        _track(conductor, "DanceTrack"),
        _track(_notes(hits, tempo, DRUM_CHANNEL), "Dancer hits"),
        _track(_notes(sfx, tempo, 0), "Sound effects (Kit)"),
    ]
    chunks += [_track(_notes(notes, tempo, ch), name) for name, ch, notes in extra if notes]
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), PPQ)
    path.write_bytes(header + b"".join(chunks))
    return path


def _velocity(strength: float) -> int:
    return int(np.clip(30 + 97 * strength, 1, 127))


def _gain_velocity(db: float) -> int:
    return int(np.clip(round(100 * 10 ** (db / 20)), 1, 127))


def snap_to_grid(times: np.ndarray, grid: np.ndarray, tempo: float, division: int = 4) -> np.ndarray:
    """Each time moved to the nearest 1/`division` of a beat on the song's own beat grid (16ths by
    default), following the grid where it drifts; past its ends, the tempo carries it on."""
    times = np.asarray(times, dtype=float)
    grid = np.asarray(grid, dtype=float)
    beat = 60.0 / tempo
    if len(grid) < 2:
        return np.round(times / (beat / division)) * (beat / division)
    idx = np.arange(len(grid), dtype=float)

    def to_beats(t):
        b = np.interp(t, grid, idx)
        return np.where(t < grid[0], (t - grid[0]) / beat, np.where(t > grid[-1], idx[-1] + (t - grid[-1]) / beat, b))

    def to_time(b):
        t = np.interp(b, idx, grid)
        return np.where(b < 0, grid[0] + b * beat, np.where(b > idx[-1], grid[-1] + (b - idx[-1]) * beat, t))

    return to_time(np.round(to_beats(times) * division) / division)


def dancer_moves(a) -> list[str]:
    return [describe_hit(a.motion, h.time, h.body_part, h.strength)["move"] for h in a.hits]


def _kit_notes(s: Session, sfx_clips) -> dict[str, int]:
    """Kit sounds in the order they're used most, on consecutive notes from C3."""
    used: dict[str, int] = {}
    for c in sfx_clips:
        used[c.sound_id] = used.get(c.sound_id, 0) + 1
    order = sorted((k for k in s.sounds if k in s.palette), key=lambda k: -used.get(k, 0))
    return {sid: KIT_FIRST_NOTE + i for i, sid in enumerate(order[:60])}


def session_midi(s: Session, path: Path, quantised: bool = True) -> dict:
    """The MIDI for a session, as it stands after the producer's edits."""
    seed = s.seed
    a = seed.analysis
    tempo = float(a.tempo)
    style = getattr(a, "style", None)
    with s.lock:
        sfx_clips = [c for c in s.clips if c.track == "sfx" and not c.mute]
        kit_note = _kit_notes(s, sfx_clips)
        sfx = [(c.start + s.lead(c), kit_note[c.sound_id], _gain_velocity(c.gain_db), None, c.sound_id)
               for c in sfx_clips if c.sound_id in kit_note]
        lanes: dict[str, list[tuple]] = {"beats": [], "fills": [], "custom": []}
        for c in s.clips:
            if c.layer is not None and not c.mute and c.track in lanes:
                lanes[c.track].append((c.start, 60, _gain_velocity(c.gain_db), s.length(c), c.layer.label))
    moves = dancer_moves(a)
    times = np.array([h.time for h in a.hits], dtype=float)
    dancer = [(h.time, MOVE_NOTES.get(m, 42), _velocity(h.strength), None, m) for h, m in zip(a.hits, moves)]
    extra = []
    if quantised and len(times):
        snapped = snap_to_grid(times, a.grid, tempo)
        extra.append(("Dancer hits (on the grid)", DRUM_CHANNEL,
                      [(t, n, v, None, m) for t, (_, n, v, _, m) in zip(snapped, dancer)]))
    for i, (lane, notes) in enumerate(lanes.items(), 1):
        extra.append((f"{lane_names(s)[lane]} (clips)", i, notes))
    markers = [(sec.start, f"{style.name if style else 'Style'} section") for sec in seed.settings.sections]
    write_midi(path, tempo, dancer, sfx, markers, extra)
    return {"path": path, "tempo": tempo, "dancer": dancer, "moves": moves, "sfx": sfx, "kit_note": kit_note,
            "lanes": {k: len(v) for k, v in lanes.items()}}


def export_midi(s: Session) -> dict:
    """Just the MIDI, for remixing with your own sounds. Tracks:
    - Dancer hits: every move the dancer hits, exactly when it lands, on a General MIDI drum map
      (drops on the kick, arm strikes on the snare, turns on a crash...), velocity = how hard it hits,
      each named with its move.
    - Dancer hits (on the grid): the same, snapped to the song's 16th notes.
    - Sound effects (Kit): every sound effect as placed in the studio (one note per kit sound from C3,
      velocity from the clip's volume; the DAW export has the samples).
    - Style beats / Fills / Your sounds (clips): one note per clip, as long as the clip, to trigger
      your own loops on the same arrangement.
    Plus the tempo, 4/4 and a marker at each style section. Time 0 is the start of the video."""
    a = s.seed.analysis
    key = getattr(a, "key", None)
    name = _safe(f"DanceTrack {Path(a.video_path).stem} {float(a.tempo):.0f}bpm{' ' + key if key else ''}")
    out = session_midi(s, s.dir / f"{name} {time.strftime('%H%M%S')}.mid")
    lanes = ", ".join(f"{n} {lane_names(s)[k].lower()}" for k, n in out["lanes"].items() if n)
    report = (
        f"### MIDI\n- **{len(out['dancer'])} dancer hits** (as danced, and snapped to 16ths), "
        f"**{len(out['sfx'])} sound effects**{', ' + lanes + ' clips' if lanes else ''}\n"
        f"- Set your project to **{out['tempo']:.2f} BPM**{f', key **{key}**' if key else ''} and drop it in at bar 1 "
        "(0:00 = the start of the video). The dancer hits play on any drum kit (General MIDI map)."
    )
    return {"midi": str(out["path"]), "report": report}


# --------------------------------------------------------------------------- audio


def _render_tracks(s: Session) -> list[tuple[str, np.ndarray]]:
    """Every audible track as it plays in the mix (unlimited), each from 0:00."""
    seed = s.seed
    events, lane_layers, track_db = mix_parts(s)
    layers = [layer for _, layer in lane_layers]
    cuts = freeze_cuts(seed.settings, seed.freezes)
    style = seed.settings.freeze_cuts
    out: list[tuple[str, np.ndarray]] = []

    # Each part of the original: mute every other part, keep the generated parts in so the ducking
    # under them is the same, then take the generated bus back out.
    def song_part(levels: dict[str, float]) -> np.ndarray:
        mix, bus = render_mix(seed.base, events, layers, SAMPLE_RATE, stems=seed.stems, track_db=levels,
                              cuts=cuts, cut_style=style)
        return mix - bus

    # The stems never add up exactly to the song; the mix always carries that leftover, once. Each
    # solo render carries it too, so take it out of every part and give it to the last one.
    leftover = song_part({k: -120.0 for k in track_db}) if seed.stems else None
    parts = []
    for key, db in track_db.items():
        if db <= -90:
            continue
        audio = song_part({k: (v if k == key else -120.0) for k, v in track_db.items()})
        parts.append([STEM_NAMES.get(key, key.title()), audio - leftover if leftover is not None else audio])
    if leftover is not None:
        if parts:
            parts[-1][1] = parts[-1][1] + leftover
        else:
            parts.append(["Original song", leftover])
    # A new track from the dance leaves the song out (and a video may have none): no empty song track.
    out += [(n, x) for n, x in parts if float(np.max(np.abs(x), initial=0.0)) > 1e-6]

    lanes = [("sfx", events, [])]
    for lane in ("beats", "fills", "custom"):
        lanes.append((lane, [], [layer for t, layer in lane_layers if t == lane]))
    for lane, evs, lys in lanes:
        if not evs and not lys:
            continue
        _, bus = render_mix(seed.base, evs, lys, SAMPLE_RATE, stems=None, cuts=cuts, cut_style=style)
        out.append((lane_names(s)[lane], bus))
    return out


# --------------------------------------------------------------------------- the export


def export_daw(s: Session) -> dict:
    seed = s.seed
    a = seed.analysis
    tempo = float(a.tempo)
    key = getattr(a, "key", None)
    style = getattr(a, "style", None)
    tag = time.strftime("%H%M%S")
    name = _safe(f"DanceTrack {Path(a.video_path).stem} {tempo:.0f}bpm{' ' + key if key else ''}")
    root = s.dir / f"daw_{tag}" / name
    (root / "Audio").mkdir(parents=True, exist_ok=True)
    (root / "Kit").mkdir(exist_ok=True)

    with s.lock:
        tracks = _render_tracks(s)
        sounds = {k: dict(v) for k, v in s.sounds.items()}
        kit_audio = {k: s.palette[k][0] for k in s.sounds if k in s.palette}
        layer_rows = [(c.track, c.start, c.layer) for c in s.clips if c.layer is not None and not c.mute]
        used = {}
        for c in s.clips:
            if c.track == "sfx" and not c.mute:
                used[c.sound_id] = used.get(c.sound_id, 0) + 1
        preview = s.preview

    # One shared gain if any track would clip, so the balance between them is kept.
    peak = max((float(np.max(np.abs(x))) for _, x in tracks if len(x)), default=0.0)
    trim_db = 0.0
    if peak > 0.98:
        gain = 0.98 / peak
        trim_db = 20 * np.log10(gain)
        tracks = [(n, x * gain) for n, x in tracks]
    files = []
    for i, (track_name, audio) in enumerate(tracks, 1):
        fname = f"{i:02d} {track_name.replace('/', '-')}.wav"
        write_wav(root / "Audio" / fname, audio.astype(np.float32), bits=24)
        files.append(fname)

    # MIDI: every hit the dancer makes (as danced and on the grid), the sound effects as placed, the
    # beat / fill clips, and the style sections. The kit's samples go on the notes it uses.
    midi = session_midi(s, root / "hits.mid")
    kit_note, dancer, moves, sfx_notes = midi["kit_note"], midi["dancer"], midi["moves"], midi["sfx"]
    for sid, note in kit_note.items():
        write_wav(root / "Kit" / f"{note} {_note_name(note)} - {_safe(sid)}.wav", kit_audio[sid], bits=24)

    if preview is not None and Path(preview).exists():
        shutil.copy(preview, root / "Reference mix.wav")

    # README: what a producer needs to line it all up and to generate more in the same style.
    first_bar = float(a.bars[0]) if len(a.bars) else 0.0
    lines = [
        f"DanceTrack export: {Path(a.video_path).name}",
        "",
        f"Tempo: {tempo:.2f} BPM   Key: {key or 'unclear'}   Time signature: 4/4",
        f"Dance style: {style.name + (' (set by producer)' if style.chosen else ' (detected)') if style else 'n/a'}",
        f"Sound source: {seed.settings.backend}   Seed: {seed.settings.seed}",
        "",
        "HOW TO OPEN",
        f"1. Set your project tempo to {tempo:.2f} BPM.",
        "2. Drag everything in Audio/ onto separate tracks, all starting at bar 1 (0:00). Together they",
        "   rebuild the studio mix, unmastered: put your own limiter on the master.",
        "3. Drag hits.mid in at bar 1 as well. 'Dancer hits' is every move the dancer hits, on a GM drum",
        "   map ('on the grid': the same, snapped to 16ths); 'Sound effects (Kit)' triggers Kit/ (load it",
        "   into a sampler: file names give the note); the '(clips)' tracks have a note per beat / fill clip.",
        f"   The song's first downbeat is at {first_bar:.3f} s ({fmt_time(first_bar)}): shift your grid by",
        "   that much if you want bars to line up with the song.",
    ]
    if trim_db < 0:
        lines.append(f"\nAll audio files were turned down by {-trim_db:.1f} dB together so none clips.")
    lines += ["", "AUDIO", *[f"  Audio/{f}" for f in files], "", "DANCER HITS (bar.beat, time, move, strength, MIDI note)"]
    for h, m, (_, note, *_) in zip(a.hits, moves, dancer):
        lines.append(f"  {bar_beat(a, h.time):>6}  {fmt_time(h.time):>6}  {m:<22} {h.strength:.2f}  {note} {_note_name(note)}")
    lines += ["", "KIT SOUNDS (note, sound, times used, Stable Audio prompt)"]
    for sid, note in kit_note.items():
        lines.append(f"  {note} {_note_name(note)}  {sid}  x{used.get(sid, 0)}  {sounds[sid].get('prompt', '')}")
    lines += ["", "BEATS, FILLS AND YOUR SOUNDS (track, start, bar.beat, prompt)"]
    for lane, start, layer in sorted(layer_rows, key=lambda r: r[1]):
        lines.append(f"  {lane_names(s).get(lane, lane)}  {fmt_time(start)}  {bar_beat(a, start)}  "
                     f"{layer.label}: {layer.prompt}")
    (root / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    zip_path = s.dir / f"{name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(root.parent).as_posix())
    shutil.rmtree(root.parent, ignore_errors=True)

    report = (
        f"### DAW export\n- **{len(files)} tracks** in Audio/ (each from 0:00, unmastered), "
        f"**{len(kit_note)} kit sounds**, **hits.mid** with {len(dancer)} dancer hits and {len(sfx_notes)} sound effects\n"
        f"- Set your project to **{tempo:.2f} BPM**{f', key **{key}**' if key else ''}, drag it all in at bar 1. "
        "README.txt has every prompt."
    )
    return {"zip": str(zip_path), "report": report}
