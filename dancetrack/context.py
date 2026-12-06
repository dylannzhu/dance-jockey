"""What the prompt writer gets to know about a video: the song and the dancer, measured.

Song: tempo, key, loudness, brightness, how busy the drums are, whether there's a vocal, plus
the genre / mood / instrument tags from AI listening. Per section: how loud and how busy it is
compared with the rest, and whether it builds or drops.

Dancer: for every move that gets a sound, what kind of move it is (a drop, a jump landing, a
turn, an arm strike, hands framing the face, a stomp, a body pop), how hard it is, how fast the
dancer came into it and how long they hold it after. Per section: energy, how staccato or
flowing the movement is, which part of the body leads, and how much is on the floor.

All of it is plain numbers and short phrases, so it can go to Claude as JSON or be turned into
words by the built-in writer.
"""

from __future__ import annotations

import librosa
import numpy as np

from .accents import Accent
from .config import ANALYSIS_SR, SAMPLE_RATE
from .listening import SongTags
from .mastering import loudness_lufs
from .motion import L_ANKLE, L_HIP, L_SHOULDER, L_WRIST, R_ANKLE, R_HIP, R_SHOULDER, R_WRIST, MotionAnalysis
from .sections import Section, fmt_time
from .styles import PRESETS

# Krumhansl-Kessler key profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


# --------------------------------------------------------------------------- song


def detect_key(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[str | None, float]:
    """Most likely key (e.g. "A minor") and how clear it is (0..1); None if it's ambiguous."""
    mono = librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)
    harmonic = librosa.effects.harmonic(mono)
    if np.abs(harmonic).max() < 1e-3:
        return None, 0.0
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=ANALYSIS_SR).mean(axis=1)
    scores = []
    for tonic in range(12):
        for mode, profile in (("major", _MAJOR), ("minor", _MINOR)):
            scores.append((float(np.corrcoef(chroma, np.roll(profile, tonic))[0, 1]), f"{_NOTES[tonic]} {mode}"))
    scores.sort(reverse=True)
    best = scores[0]
    clarity = float(np.clip(best[0], 0, 1))
    # A relative major/minor pair (C major / A minor) often scores almost the same; that's fine,
    # they share every note. Only a weak best match means there's no clear key.
    return (best[1] if best[0] >= 0.5 else None), clarity


def _brightness(audio: np.ndarray, sr: int) -> str:
    mono = audio.mean(axis=1)
    centroid = float(np.median(librosa.feature.spectral_centroid(y=mono[:: 2], sr=sr // 2)))
    return "dark" if centroid < 1400 else "warm" if centroid < 2400 else "balanced" if centroid < 3400 else "bright"


def _onset_rate(x: np.ndarray, sr: int, period: float) -> float:
    """Drum hits per beat."""
    if x is None or len(x) < sr // 2 or np.abs(x).max() < 1e-3:
        return 0.0
    mono = librosa.resample(x.mean(axis=1), orig_sr=sr, target_sr=ANALYSIS_SR)
    onsets = librosa.onset.onset_detect(y=mono, sr=ANALYSIS_SR, units="time")
    return len(onsets) / max(1e-6, len(x) / sr / period)


def _busy(per_beat: float) -> str:
    return "sparse" if per_beat < 1.2 else "steady" if per_beat < 2.5 else "busy"


# Bands of a drum part: kick, snare / clap, hi-hats (Hz).
_KICK_BAND, _SNARE_BAND, _HAT_BAND = (35, 150), (180, 3500), (6000, 11000)
# The four sixteenths of a beat, as windows in fractions of the beat. The windows are wide enough
# to catch a swung note (an off-beat eighth pushed from 0.5 to 0.67 is still "the and").
_WINDOWS = ((-0.08, 0.08), (0.18, 0.40), (0.42, 0.70), (0.72, 0.88))
_HIT = 0.35  # a hit, on the band's own scale (its strongest hits are ~1)


def _band_flux(spec: np.ndarray, freqs: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """How hard each frame hits in one band (positive spectral flux), scaled so a strong hit is ~1."""
    rows = (freqs >= band[0]) & (freqs < band[1])
    flux = np.maximum(0.0, np.diff(np.log1p(100 * spec[rows]), axis=1)).sum(axis=0)
    flux = np.concatenate([[0.0], flux])
    top = np.percentile(flux, 98) if flux.any() else 0.0
    return flux / top if top > 0 else flux


def drum_groove(drums: np.ndarray | None, sr: int, beats: np.ndarray, bar_start: int = 0) -> dict:
    """Where the song's own drums hit, from its separated drum part on the beat grid, in words a
    drum prompt can use: whether the kick is on every beat, where the snare or clap lands, how the
    hi-hats move and whether the groove swings. Empty when there's too little drumming to tell."""
    if drums is None or len(beats) < 9 or np.abs(drums).max() < 1e-3:
        return {}
    mono = drums.mean(axis=1) if drums.ndim == 2 else drums
    y = librosa.resample(mono, orig_sr=sr, target_sr=ANALYSIS_SR)
    hop = 128
    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=ANALYSIS_SR, n_fft=1024)
    bands = {name: _band_flux(spec, freqs, b) for name, b in
             (("kick", _KICK_BAND), ("snare", _SNARE_BAND), ("hat", _HAT_BAND))}
    every = bands["kick"] + bands["snare"] + bands["hat"]
    frame_s, n = hop / ANALYSIS_SR, spec.shape[1]

    def span(t0: float, t1: float) -> slice:
        return slice(max(0, int(t0 / frame_s)), min(n, int(t1 / frame_s) + 1))

    def peak_at(t0: float, t1: float) -> float | None:
        win = span(t0, t1)
        seg = every[win]
        if seg.size == 0 or seg.max() < 0.3:
            return None
        return (win.start + int(seg.argmax())) * frame_s

    # How hard each band hits in each sixteenth of each beat, and where the off-beat notes fall
    # relative to the hit on the beat (the tracked beat time can sit a few ms off the drums).
    grid = {k: [] for k in bands}
    swing8, swing16 = [], []
    for i in range(len(beats) - 1):
        t0, period = float(beats[i]), float(beats[i + 1] - beats[i])
        if not 0.2 < period < 1.5:
            continue
        for k, curve in bands.items():
            row = []
            for a, b in _WINDOWS:
                seg = curve[span(t0 + a * period, t0 + b * period)]
                row.append(float(seg.max()) if seg.size else 0.0)
            grid[k].append(row)
        on = peak_at(t0 - 0.1 * period, t0 + 0.1 * period)
        if on is None:
            continue
        eighth = peak_at(on + 0.4 * period, on + 0.7 * period)  # straight 0.5, swung up to 0.67
        if eighth is not None:
            swing8.append((eighth - on) / period)
        sixteenth = peak_at(on + 0.18 * period, on + 0.4 * period)  # straight 0.25, swung ~0.33
        if sixteenth is not None:
            swing16.append((sixteenth - on) / period)
    if len(grid["kick"]) < 8:
        return {}
    g = {k: np.array(v) for k, v in grid.items()}  # beats x 4 sixteenths

    def typical(x: np.ndarray) -> np.ndarray:  # on the scale of a typical hit in this band
        top = np.percentile(x, 95)
        return x / top if top > 1e-9 else x

    g = {k: typical(v) for k, v in g.items()}
    # A kick's click reaches up into the snare band. How much, measured on this song's kicks (the
    # quieter ones are kicks alone; the louder ones have a snare or clap with them), is taken out.
    with_kick = g["kick"] > _HIT
    ratios = g["snare"][with_kick] / g["kick"][with_kick]
    leak = float(np.percentile(ratios, 25)) if ratios.size >= 4 else 0.5
    g["snare"] = typical(np.clip(g["snare"] - leak * g["kick"], 0, None))
    pos = (np.arange(len(g["kick"])) - bar_start) % 4  # each beat's place in the bar

    def by_bar_place(hits: np.ndarray) -> np.ndarray:
        return np.array([hits[pos == p].mean() if (pos == p).any() else 0.0 for p in range(4)])

    out: dict = {}
    words: list[str] = []

    # Kick: on every beat (four-on-the-floor), also off the beat (syncopated), or on one and three.
    kick = g["kick"] > _HIT
    kick_places = by_bar_place(kick[:, 0])
    kick_off = kick[:, 1:].any(axis=1).mean()  # share of beats with a kick between them
    if kick_places.max() >= 0.5:
        if kick_places.min() >= 0.7 and kick_off < 0.2:
            out["kick"] = "four-on-the-floor"
            words.append("four-on-the-floor kick")
        elif kick_off >= 0.2:
            out["kick"] = "syncopated"
            words.append("syncopated kick")
        elif sorted(kick_places)[1] < 0.3:
            out["kick"] = "once a bar"
            words.append("sparse kick")
        else:
            out["kick"] = "one and three"
            words.append("kick on one and three")

    # Snare / clap: on alternate beats (a backbeat), once a bar (half-time), and/or off the beat.
    # Judged on how hard it hits at each place in the bar, so a little leftover kick doesn't count.
    snare = g["snare"] > _HIT
    places = by_bar_place(g["snare"][:, 0])
    pairs = sorted(((places[a] + places[b]) / 2, min(places[a], places[b]), max(places[a], places[b]))
                   for a, b in ((0, 2), (1, 3)))
    (lo, _, _), (hi, hi_min, hi_max) = pairs
    order = np.sort(places)[::-1]
    if hi >= 0.4 and hi_min >= 0.6 * hi_max and lo <= 0.5 * hi:
        out["snare"] = "backbeat"
        words.append("snare on two and four")
    elif order[0] >= 0.4 and order[1] <= 0.5 * order[0]:
        out["snare"] = "half-time"
        words.append("half-time snare")
    if snare[:, 1:].any(axis=1).mean() >= 0.3:
        out["snare_syncopated"] = True
        words.append("syncopated percussion")

    # Hi-hats: sixteenths, eighths, or only on the off-beat. A snare or clap also rings in the
    # hi-hat band, so each sixteenth is judged on the beats where no snare hits it.
    hat = g["hat"] > _HIT
    rate = []
    for p in range(4):
        free = ~snare[:, p]
        rate.append(hat[free, p].mean() if free.sum() >= 4 else hat[:, p].mean())
    if max(rate) >= 0.5:
        if min(rate[1], rate[3]) >= 0.6:
            out["hats"] = "sixteenths"
            words.append("busy sixteenth-note hi-hats")
        elif rate[2] >= 0.6 and rate[0] <= 0.3:
            out["hats"] = "offbeat"
            words.append("off-beat open hi-hats")
        elif rate[0] >= 0.5 and rate[2] >= 0.5:
            out["hats"] = "eighths"
            words.append("steady eighth-note hi-hats")

    # Swing: the off-beat eighth pushed late (straight 0.5 of a beat, triplet swing 0.67), or the
    # in-between sixteenths pushed late (straight 0.25, swung ~0.33).
    s8 = float(np.median(swing8)) if len(swing8) >= 8 else None
    s16 = float(np.median(swing16)) if len(swing16) >= 8 else None
    out["offbeat_at"] = None if s8 is None else round(s8, 2)
    if (s8 is not None and s8 > 0.57) or (s16 is not None and s16 > 0.3 and out.get("hats") == "sixteenths"):
        out["swing"] = True
        words.append("swung groove")
    elif s8 is not None:
        out["swing"] = False
        words.append("straight groove")
    out["words"] = words
    return out


def song_context(
    base: np.ndarray, sr: int, tempo: float, tags: SongTags | None, stems: dict[str, np.ndarray] | None,
    silent: bool, key: str | None = None, beats: np.ndarray | None = None, bar_start: int = 0,
    replaced: bool = False,
) -> dict:
    if silent and replaced:
        return {"silent": True, "replaced": True, "tempo_bpm": round(tempo),
                "note": "the dancer's song isn't royalty-free, so it's replaced by a new original track: the generated "
                        "parts are the whole soundtrack, on the song's tempo and bar lines (nothing else of the song)"}
    if silent:
        return {"silent": True, "note": "the video has no music; the generated parts are the whole soundtrack",
                "tempo_bpm": round(tempo)}
    period = 60.0 / tempo
    song_lufs = loudness_lufs(base, sr)
    ctx: dict = {
        "silent": False,
        "tempo_bpm": round(tempo, 1),
        "key": key or "unclear",
        "loudness_lufs": round(song_lufs, 1) if song_lufs is not None else None,
        "brightness": _brightness(base, sr),
    }
    if tags is not None and tags.genres:
        ctx["ai_listening"] = {
            "note": "zero-shot guesses by an audio model (CLAP); treat as hints, the probabilities show how sure it is",
            "genres": [{"label": g, "p": p} for g, p in tags.genres],
            "moods": [{"label": m, "p": p} for m, p in tags.moods],
            "instruments": tags.instruments,
        }
    if stems is not None:
        levels = {k: loudness_lufs(v, sr) for k, v in stems.items()}
        ctx["parts"] = {k: (round(v - song_lufs, 1) if (v is not None and song_lufs is not None) else "absent")
                        for k, v in levels.items()}
        ctx["parts_note"] = "loudness of each separated part vs the whole song, dB"
        ctx["has_lead_vocal"] = levels.get("vocals") is not None and song_lufs is not None and levels["vocals"] - song_lufs > -14
        ctx["drums"] = _busy(_onset_rate(stems.get("drums"), sr, period))
        if beats is not None:
            groove = drum_groove(stems.get("drums"), sr, np.asarray(beats), bar_start)
            if groove.get("words"):
                ctx["groove"] = groove
                ctx["groove_note"] = "where the song's own drums hit, measured on its beat grid"
    return ctx


def section_song_context(base: np.ndarray, sr: int, sec: Section, song_lufs: float | None,
                         stems: dict[str, np.ndarray] | None, tempo: float) -> dict:
    a, b = int(sec.start * sr), int(sec.end * sr)
    seg = base[a:b]
    out: dict = {}
    lufs = loudness_lufs(seg, sr)
    if lufs is None or song_lufs is None or lufs < -50:
        return {"music": "silent here"}
    out["loudness_vs_song_db"] = round(lufs - song_lufs, 1)
    half = (b - a) // 2
    first, second = loudness_lufs(seg[:half], sr), loudness_lufs(seg[half:], sr)
    if first is not None and second is not None:
        out["shape"] = "builds" if second - first > 2 else "drops" if first - second > 2 else "level"
    if stems is not None:
        v = loudness_lufs(stems["vocals"][a:b], sr)
        out["vocal_here"] = v is not None and v - lufs > -14
        out["drums_here"] = _busy(_onset_rate(stems["drums"][a:b], sr, 60.0 / tempo))
    return out


# --------------------------------------------------------------------------- dancer


def describe_hit(m: MotionAnalysis, t: float, body_part: str, strength: float) -> dict:
    """What kind of move lands at time `t`, in words a sound designer can use."""
    fps = m.fps
    i = int(np.clip(round(t * fps), 0, len(m.times) - 1))
    pre = max(0, i - int(0.6 * fps))
    post = min(len(m.times), i + int(0.8 * fps))
    details: list[str] = []
    move = {"arms": "arm hit", "legs": "leg hit", "body": "body hit"}.get(body_part, "hit")

    standing = float(np.nanpercentile(m.hip_height, 75)) or 1.0
    hip_now = float(m.hip_height[i])
    hip_before = float(np.nanmax(m.hip_height[pre : i + 1]))
    dropped = (hip_before - hip_now) / standing
    low = hip_now < 0.6 * standing

    pos = m.pos
    turned = jumped = extended = False
    if pos is not None:
        sh = pos[pre : i + 1, R_SHOULDER] - pos[pre : i + 1, L_SHOULDER]
        width = np.abs(sh[:, 0])
        turned = bool(np.any(np.sign(sh[:, 0]) != np.sign(sh[-1, 0]))) and width.min() < 0.35
        hip_y = (pos[pre : i + 1, L_HIP, 1] + pos[pre : i + 1, R_HIP, 1]) / 2
        feet_y = (pos[pre : i + 1, L_ANKLE, 1] + pos[pre : i + 1, R_ANKLE, 1]) / 2
        rise = float(hip_y[-1] - hip_y.min())  # y points down: the hips were this much higher before
        feet_rise = float(feet_y.max() - feet_y.min())
        jumped = rise > 0.35 and feet_rise > 0.25 and not low
        reach = max(np.linalg.norm(pos[i, L_WRIST] - pos[i, L_SHOULDER]), np.linalg.norm(pos[i, R_WRIST] - pos[i, R_SHOULDER]))
        extended = reach > 1.1

    if turned:
        move = "turn"
        details.append("comes out of a turn/spin")
    if jumped:
        move = "jump landing"
        details.append("lands from a jump")
    elif dropped > 0.35 or (low and dropped > 0.2):
        move = "drop"
        details.append("drops low, like a dip or a fall to the floor")
    elif low:
        details.append("down at floor level")
    if m.hands_near_head[i] > 0.5 and body_part == "arms":
        move = "hands frame the face" if move == "arm hit" else move
        details.append("hands framing the face")
    elif body_part == "arms" and move == "arm hit":
        move = "arm strike" if extended else "arm snap"
        details.append("arm fully extended" if extended else "short sharp arm snap")
    if body_part == "legs" and move == "leg hit":
        move = "stomp" if not low else "footwork hit"
    if m.torso_tilt[i] > 40 and not low:
        details.append("body tilted off-axis")

    peak_before = float(np.max(m.speed[pre : i + 1]))
    typical = float(np.percentile(m.speed, 90)) or 1.0
    details.append("whips in fast" if peak_before > 1.2 * typical else "controlled approach")
    after = m.speed[i:post]
    still = after < 0.3 * max(peak_before, 1e-6)
    hold = 0.0
    if still.size and still[min(len(still) - 1, int(0.1 * fps))]:
        run = np.argmax(~still[int(0.1 * fps):]) if (~still[int(0.1 * fps):]).any() else len(still) - int(0.1 * fps)
        hold = (int(0.1 * fps) + run) / fps
    if hold >= 0.4:
        details.append(f"holds still for {hold:.1f}s after (a freeze/pose)")
    return {
        "time": fmt_time(t),
        "move": move,
        "strength": round(strength, 2),
        "intensity": "hard" if strength >= 0.8 else "medium" if strength >= 0.55 else "light",
        "details": details,
        "hold_s": round(hold, 1),
    }


def section_dance_context(m: MotionAnalysis, sec: Section, tempo: float) -> dict:
    sel = (m.times >= sec.start) & (m.times < sec.end)
    if sel.sum() < 3:
        return {}
    speed = m.speed[sel]
    overall = float(np.median(m.speed)) or 1e-6
    energy = float(np.mean(speed) / overall)
    hits = [h for h in m.hits if sec.start <= h.time < sec.end]
    beats = max(1e-6, sec.length * tempo / 60)
    hits_per_beat = len(hits) / beats
    arms, legs, core = float(np.mean(m.arm_speed[sel])), float(np.mean(m.leg_speed[sel])), float(np.mean(m.core_speed[sel]))
    lead = max((("arms", arms), ("legs", legs), ("whole body", core * 1.3)), key=lambda kv: kv[1])[0]
    standing = float(np.nanpercentile(m.hip_height, 75)) or 1.0
    floor = float(np.mean(m.hip_height[sel] < 0.6 * standing))
    half = int(sel.sum() // 2)
    trend = float(np.mean(speed[half:]) - np.mean(speed[:half])) / overall
    return {
        "energy_vs_rest": "high" if energy > 1.3 else "low" if energy < 0.8 else "similar",
        "movement_quality": "staccato, hard-hitting" if hits_per_beat > 0.9 else
                            "punctuated" if hits_per_beat > 0.45 else "flowing, smooth",
        "hits_per_beat": round(hits_per_beat, 2),
        "led_by": lead,
        "floorwork_share": round(floor, 2),
        "hands_framing_face_share": round(float(np.mean(m.hands_near_head[sel])), 2),
        "energy_trend": "rising" if trend > 0.3 else "falling" if trend < -0.3 else "steady",
    }


def build_context(analysis, plan, style, extra: str, base: np.ndarray, sr: int,
                  stems: dict[str, np.ndarray] | None, tags: SongTags | None, key: str | None,
                  section_styles: list | None = None) -> dict:
    """Everything the prompt writer needs, as JSON-able data."""
    m = analysis.motion
    song = song_context(base, sr, analysis.tempo, tags, stems, analysis.music.silent, key,
                        beats=getattr(analysis, "grid", None), bar_start=getattr(analysis, "bar_phase", None) or 0,
                        replaced=getattr(analysis, "replaced_song", False))
    song_lufs = song.get("loudness_lufs")
    accents: list[Accent] = plan.accents
    ctx = {
        "requested_style": {"name": style.name, "culture": style.culture, "user_notes": extra.strip() or None,
                            **({"genre": style.genre} if style.genre else {}),
                            **({"music": style.music} if style.music else {}),
                            **({"drums": style.drums} if style.drums else {}),
                            **({"sound_vocabulary": dict(style.sounds)} if style.sounds else {})},
        "song": song,
        "video_seconds": round(analysis.duration, 1),
        "sections": [
            {"index": i, "time": f"{fmt_time(s.start)}-{fmt_time(s.end)}", "seconds": round(s.length, 1),
             "song_here": section_song_context(base, sr, s, song_lufs, stems, analysis.tempo) if not analysis.music.silent else {},
             "dancer_here": section_dance_context(m, s, analysis.tempo),
             **({"dance_style_here": {"key": section_styles[i].key, "name": section_styles[i].name,
                                      "confidence": round(section_styles[i].confidence, 2),
                                      "drums": getattr(PRESETS.get(section_styles[i].key), "drums", ""),
                                      "music": getattr(PRESETS.get(section_styles[i].key), "music", "")}}
                if section_styles and i < len(section_styles) else {})}
            for i, s in enumerate(plan.sections)
        ],
        "fills": [{"time": f"{fmt_time(q.start)}-{fmt_time(q.end)}", "dancer_here": section_dance_context(m, q, analysis.tempo)}
                  for q in plan.fills],
        "accents": [
            {"index": i, **describe_hit(m, a.hit.time, a.hit.body_part, a.hit.strength),
             "in_section": a.hit.in_section, "music_already_hits_here": a.hit.covered}
            for i, a in enumerate(accents)
        ],
    }
    return _plain(ctx)


def _plain(obj):
    """numpy scalars -> plain Python, so the context serialises to JSON."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj
