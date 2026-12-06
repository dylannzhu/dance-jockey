"""End to end: analyse a dance video, then generate and mix its re-scored soundtrack.

    analysis = analyze("dance.mp4")  # the dance style is detected from the movement
    result = generate(analysis, GenerateSettings(sections=analysis.suggestions))
"""

from __future__ import annotations

import hashlib
import re
import time
import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
from pedalboard import time_stretch
from scipy.ndimage import uniform_filter1d

from .accents import AMOUNTS, Accent, _snap, select_accents
from .automix import SectionMix, decide_section, mix_table
from .backends import Backend, BackendUnsupported, LedgerEntry, make_backend
from .blend import (
    ToneRef, fit_one_shot, match_punch, match_tone, pitch_of, repitch, semitones_to_key, song_tone,
    tone_reference,
)
from .config import OUTPUT_DIR, SAMPLE_RATE
from .context import build_context, describe_hit, detect_key
from .listening import SongTags, tag_song
from .media import VideoInfo, extract_audio, load_audio, mux_video, probe_video, write_wav
from .mixer import (
    Layer, SfxEvent, _fade_shape, attack_time, db_to_gain, one_shot_problem, prepare_one_shot, render_mix,
    restrict_to_regions,
)
from .mastering import (
    LOUDNESS_TARGETS, MasterInfo, glue_mix, hit_loudness, limit_true_peak, limiter_gain, loudness_lufs, master, match_loudness, polish_generated,
    true_peak_db,
)
from .motion import Hit, MotionAnalysis, compute_motion, extract_landmarks, find_freezes
from .music import (
    BEATS_PER_BAR, MusicAnalysis, analyze_music, bar_lines, bar_phase, bar_phase_from_hits, beat_grid, choose_tempo,
    fit_loop_to_tempo, local_beat_line, match_hits, nudge_to_song, quiet_regions,
)
from .sections import (
    Section, fmt_time, format_sections, intersect_sections, snap_to_bars, subtract_sections, suggest_sections,
)
from .prompt_writer import MAX_SOUNDS, PromptPlan, write_prompts
from .prompt_formula import tidy_free_text
from .stems import STEMS, separate
from .stable_audio import MAX_SECONDS, MIN_INPUT_SECONDS, StableAudioError, refused_before, remember_refusal
from .style_detect import StyleGuess, detect_section_styles, detect_style
from .styles import PRESETS, ROLES, SOUND_WEIGHTS, get_style
from .rhythm_guide import GuideError, build_guide, strength_for

Progress = Callable[[float, str], None]
MAX_FILLS = 4


def _noop(*_args) -> None:
    pass


# --------------------------------------------------------------------------- analysis


@dataclass
class Analysis:
    video_path: Path
    info: VideoInfo
    work_dir: Path
    audio_path: Path
    motion: MotionAnalysis
    music: MusicAnalysis
    tempo: float
    tempo_source: str  # music | dance | default
    grid: np.ndarray  # beat times used to align generated beats
    quiet: list[Section]
    suggestions: list[Section]
    tags: SongTags | None = None  # genre / mood / instruments, from AI listening
    key: str | None = None  # e.g. "A minor"; None when there's no clear key
    listening_error: str | None = None
    style: StyleGuess | None = None  # the style the music is made for: detected, or chosen by the user
    detected_style: StyleGuess | None = None  # what the AI detected, kept when the user overrides it
    bar_phase: int | None = None  # which beat of the grid starts each bar (see music.bar_phase)

    @property
    def duration(self) -> float:
        return self.info.duration

    @property
    def bars(self) -> np.ndarray:
        """Bar lines (the one of each bar): generated parts start and stop on these."""
        if self.bar_phase is None:  # analyses made before bar lines were tracked
            self.bar_phase = (bar_phase_from_hits(self.grid, self.motion.hits) if self.music.silent
                              else bar_phase(load_audio(self.audio_path), SAMPLE_RATE, self.grid))
        return bar_lines(self.grid, self.bar_phase)

    @property
    def style_key(self) -> str:
        return self.style.key if self.style is not None else "hiphop"

    @property
    def hits(self) -> list[Hit]:
        return self.motion.hits


def analyze(
    video_path: str | Path,
    extra_prompt: str = "",
    sensitivity: float = 0.5,
    progress: Progress | None = None,
    style_key: str | None = None,
) -> Analysis:
    """Analyse the video. The dance style is detected unless `style_key` names one."""
    progress = progress or _noop
    video_path = Path(video_path)
    progress(0.0, "Reading video")
    info = probe_video(video_path)
    work_dir = OUTPUT_DIR / f"{_slug(video_path.stem)}_{time.strftime('%Y%m%d-%H%M%S')}"
    work_dir.mkdir(parents=True, exist_ok=True)
    audio_path = extract_audio(video_path, work_dir / "original.wav", info)

    progress(0.03, "Analysing the music")
    music = analyze_music(audio_path)
    coords, vis, fps = extract_landmarks(video_path, progress=lambda f, d: progress(0.08 + 0.85 * f, d))

    tags, key, listening_error = None, None, None
    if not music.silent:
        progress(0.93, "Listening to the song (AI)")
        try:
            tags = tag_song(audio_path)
        except Exception as e:  # noqa: BLE001 - listening adds context; the edit works without it
            listening_error = f"{type(e).__name__}: {str(e)[:120]}"
        key, _ = detect_key(load_audio(audio_path))

    progress(0.96, "Finding hits")
    motion = compute_motion(coords, vis, fps, sensitivity)
    match_hits(motion.hits, music)
    tempo, tempo_source = choose_tempo(music, motion)
    grid = beat_grid(music, tempo, info.duration, motion.hits)
    bars_at = (bar_phase_from_hits(grid, motion.hits) if music.silent
               else bar_phase(load_audio(audio_path), SAMPLE_RATE, grid))
    progress(0.98, "Recognising the dance style")
    detected = detect_style(motion)  # from the moves alone: the music may be restyled to fit them
    style = chosen_style(style_key, detected) if style_key in PRESETS else detected
    analysis = Analysis(
        video_path=video_path,
        info=info,
        work_dir=work_dir,
        audio_path=audio_path,
        motion=motion,
        music=music,
        tempo=tempo,
        tempo_source=tempo_source,
        grid=grid,
        quiet=quiet_regions(music, motion),
        suggestions=suggest_sections(motion, PRESETS[style.key]),
        tags=tags,
        key=key,
        listening_error=listening_error,
        style=style,
        detected_style=detected,
        bar_phase=bars_at,
    )
    progress(1.0, "Analysis done")
    return analysis


def chosen_style(key: str, detected: StyleGuess | None) -> StyleGuess:
    """A style picked by the user; it overrides the detection for the whole video."""
    return StyleGuess(key, PRESETS[key].name, 1.0, [(key, 1.0)], ["chosen by you"], chosen=True,
                      model=detected.model if detected else [])


def set_style(analysis: Analysis, key: str) -> Analysis:
    """Use the detected style ("auto") or the user's choice, and re-place the style sections for it."""
    detected = getattr(analysis, "detected_style", None) or analysis.style
    analysis.detected_style = detected
    analysis.style = chosen_style(key, detected) if key in PRESETS else detected
    resuggest(analysis)
    return analysis


def resuggest(analysis: Analysis) -> list[Section]:
    """Suggest style sections again: where the dance shows its detected style most strongly."""
    analysis.suggestions = suggest_sections(analysis.motion, PRESETS[analysis.style_key])
    return analysis.suggestions


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text)[:40] or "video"


# --------------------------------------------------------------------------- planning


@dataclass
class GenerateSettings:
    style_key: str = ""  # empty: the style detected in the video
    extra_prompt: str = ""  # the user's music notes, added to the prompts
    sections: list[Section] = field(default_factory=list)
    edit_regions: list[Section] = field(default_factory=list)  # only these parts change; empty = whole video
    sfx_mode: str = "gaps"  # gaps | all | sections | off
    sfx_amount: str = "balanced"  # minimal | balanced | busy: how many of the moves get a sound
    sfx_level_db: float = -4.0  # relative to the song's loudness (0 = as loud as the music)
    section_beat: bool = True
    # What a style section does to the song (over a song; a video with no music is scored instead):
    # remix  - the song switches to the dance's style there, like a crew's show edit: its vocal
    #          carries on over a full instrumental in the style, its drums, bass and chords give way;
    # switch - the same, and the vocal gives way too;
    # drums  - the song plays on and only its drums are swapped for drums that follow its groove.
    section_mode: str = "remix"
    # The soundtrack: edit - the dancer's song, restyled and accented; new - a new original track by
    # Stable Audio 3 on the song's tempo, bar lines and breaks, so every hit still lands where the
    # dancer put it. For a song that isn't royalty-free (Stability won't rewrite those): the song
    # itself is never uploaded and isn't in the result.
    soundtrack: str = "edit"
    base_level_in_section_db: float = -9.0
    fill_quiet: bool = True
    # When the dancer freezes: off (the music plays on) | cut (it stops dead) | tapestop (it winds
    # down). Either way it comes back, in time, when they move: the classic show-mix freeze edit.
    freeze_cuts: str = "off"
    inpaint: bool = False
    backend: str = "stability"  # stability | offline
    seed: int = 1
    separate_stems: bool = True  # split the song with AI so each part can have its own level
    stem_mode: str = "auto"  # auto (the auto-mixer decides) | manual (stem_levels_db)
    stem_levels_db: dict[str, float] = field(default_factory=lambda: {"vocals": 0.0, "drums": -12.0, "bass": -6.0, "other": -4.0})
    master_target: str | None = "stage"  # key of LOUDNESS_TARGETS, or None to keep the level (peak-safe only)
    # Rhythm guide (Stable Audio audio-to-audio): off | dancer (a rough drum track of the dancer's hits)
    # | recording (the producer's own recorded rhythm). Beats and fills then follow its timing.
    rhythm_guide: str = "off"
    guide_recording: str = ""  # path of the recorded rhythm
    guide_follow: float = 0.5  # 0 loose .. 1 tight (see rhythm_guide.strength_for)
    prompt_writer: str = "builtin"  # the built-in writer; "auto" would ask Claude when a key is set (unused)
    # How adventurous the generated audio is: faithful (fits the song and style) | bold (a crossover and
    # a twist on each sound) | experimental (left-field sources and textures, not shaped to the song).
    adventure: str = "faithful"
    intensified: bool = False  # the adventure level's overrides are in (see intensify)


@dataclass
class Plan:
    accents: list[Accent]  # the moves that get a sound effect, and where it lands
    candidates: int  # moves that could have had one
    sound_estimate: int  # distinct sounds likely to be generated (the prompt writer decides)
    sections: list[Section]
    fills: list[Section]  # quiet stretches to fill with a generated beat
    regions: list[Section]  # parts of the video that may change; the rest keeps the original audio
    api_calls: int
    freezes: list[Section] = field(default_factory=list)  # held freezes in the parts being edited


# How far each adventure level oversteps the song (GenerateSettings.adventure). Faithful is the
# settings as given. Each step adds more sound effects (and more distinct sounds, so dense hits don't
# repeat one), louder; turns the song further down under the style beats; and edits the song itself
# on the dance: it cuts out on freezes, and (experimental) drops out for the half-beat before each
# big hit, so the hit lands with the music slamming back in. Timing is unchanged: every sound is
# still quantized onto the music, and the drops sit on the grid.
INTENSITY = {
    "bold": {"sfx_mode": "all", "sfx_amount": "busy", "sfx_db": 2.0, "section_db": -12.0, "freeze": "cut",
             "max_sounds": 4, "drops": False},
    "experimental": {"sfx_mode": "all", "sfx_amount": "max", "sfx_db": 3.0, "section_db": -18.0,
                     "freeze": "tapestop", "max_sounds": 5, "drops": True},
}
TICK_DB = -4.0  # the lightest hits (ticks) sit under the rest, like ghost notes


def intensify(settings: GenerateSettings) -> GenerateSettings:
    """`settings` with its adventure level's overrides (once; faithful leaves them as given)."""
    lvl = INTENSITY.get(settings.adventure)
    if lvl is None or settings.intensified:
        return settings
    return replace(
        settings, intensified=True,
        sfx_mode="all" if settings.sfx_mode != "off" else "off", sfx_amount=lvl["sfx_amount"],
        sfx_level_db=settings.sfx_level_db + lvl["sfx_db"],
        base_level_in_section_db=min(settings.base_level_in_section_db, lvl["section_db"]),
        freeze_cuts=settings.freeze_cuts if settings.freeze_cuts != "off" else lvl["freeze"],
    )


def max_sounds(settings: GenerateSettings) -> int:
    return INTENSITY.get(settings.adventure, {}).get("max_sounds", MAX_SOUNDS)


def drop_spans(accents: list[Accent], tempo: float, regions: list[Section], taken: list[Section]) -> list[Section]:
    """Experimental: the song drops out for the half-beat before each big hit (an impact), the
    classic show-edit break, so the hit lands with the music coming back. Not over a freeze."""
    half = 0.5 * 60.0 / tempo
    out = []
    for a in accents:
        if a.role != "impact":
            continue
        span = Section(a.time - half, a.time, "drop")
        if span.start <= 0 or not any(r.start <= span.start and a.time <= r.end for r in regions):
            continue
        if any(f.start < span.end + half and span.start < f.end + half for f in [*taken, *out]):
            continue
        out.append(span)
    return out


def plan_generation(analysis: Analysis, settings: GenerateSettings) -> Plan:
    settings = intensify(settings)
    new = settings.soundtrack == "new"
    regions = edit_regions(analysis, settings)
    sections = intersect_sections(settings.sections, regions, min_len=0.5)
    # Generated beats come in on the one and stop at the end of a bar, like a real arrangement.
    sections = snap_to_bars(sections, analysis.bars, regions)
    for h in analysis.hits:
        h.in_section = any(sec.contains(h.time) for sec in sections)
    editable = [h for h in analysis.hits if any(r.contains(h.time) for r in regions)]

    mode = settings.sfx_mode
    if mode == "off":
        hits = []
    elif mode == "sections":
        hits = [h for h in editable if h.in_section]
    elif mode == "all":
        hits = editable
    else:  # gaps: hits the music doesn't already accent, plus every hit inside a style section
        # (with a new track, the song's own accents are gone: any hit may get one)
        hits = [h for h in editable if h.in_section or new or not h.covered]

    accents = select_accents(hits, analysis.tempo, analysis.grid, settings.sfx_amount)
    kinds = {describe_hit(analysis.motion, a.hit.time, a.hit.body_part, a.hit.strength)["move"] for a in accents}
    sound_estimate = min(max_sounds(settings), len(kinds))
    fills: list[Section] = []
    if new:  # the new track's music bed runs through the whole video, bar line to bar line
        fills = snap_to_bars(regions, analysis.bars, regions)
    elif settings.fill_quiet:
        fills = snap_to_bars(intersect_sections(analysis.quiet, regions, min_len=1.5), analysis.bars, regions)
        if not analysis.music.silent:  # over a song, a fill only plays where no style beat does
            fills = subtract_sections(fills, sections, min_len=1.5)
        # With no song, the fill is the music bed for the whole video, and the style beats drop in on it.
        fills = sorted(sorted(fills, key=lambda q: q.length, reverse=True)[:MAX_FILLS], key=lambda q: q.start)
    section_calls = len(sections) if (settings.section_beat or settings.inpaint) else 0
    freezes = freeze_spans(analysis, regions)
    if INTENSITY.get(settings.adventure, {}).get("drops"):
        freezes = sorted(freezes + drop_spans(accents, analysis.tempo, regions, freezes), key=lambda f: f.start)
    return Plan(accents, len(hits), sound_estimate, sections, fills, regions, sound_estimate + section_calls + len(fills),
                freezes)


def freeze_spans(analysis: Analysis, regions: list[Section]) -> list[Section]:
    """Where the dancer holds a freeze, inside the parts being edited: from the hit they stop on
    (put on the beat the way a sound effect would be) to the moment they move again."""
    beat = 60.0 / analysis.tempo
    spans = []
    for start, end in find_freezes(analysis.motion, beat):
        start = _snap(start, analysis.grid, beat)[0]
        for r in regions:
            if r.contains(start) and min(end, r.end) - start >= 0.5:
                spans.append(Section(start, min(end, r.end), "freeze"))
    return spans


def freeze_cuts(settings: GenerateSettings, freezes: list[Section]) -> list[tuple[float, float]]:
    """The spans the music cuts out over, with the current settings (none when it plays on)."""
    return [(f.start, f.end) for f in freezes] if settings.freeze_cuts in ("cut", "tapestop") else []


def edit_regions(analysis: Analysis, settings: GenerateSettings) -> list[Section]:
    """The parts of the video the edit may touch (the whole video when none are set, or for a new
    track, which is the whole soundtrack)."""
    if settings.soundtrack == "new":
        return [Section(0.0, analysis.duration)]
    return list(settings.edit_regions) or [Section(0.0, analysis.duration)]


def new_track(analysis: Analysis, settings: GenerateSettings) -> bool:
    """A new original track instead of the song (a video with no music gets one anyway)."""
    return settings.soundtrack == "new" and not analysis.music.silent


def _without_song(analysis: Analysis) -> Analysis:
    """The analysis as a new track's generation sees it: the song's timing (tempo, beats, bar lines)
    but no song to hear, shape to, split or upload, the way a video with no music is scored."""
    view = copy.copy(analysis)
    view.music = replace(analysis.music, silent=True)
    view.key = None  # the new track isn't in the song's key: sounds aren't tuned to it
    view.replaced_song = True
    return view


class _SongRefused(Exception):
    """Stability refused the song as copyrighted part-way through an edit: it becomes a new track."""


def whole_video(analysis: Analysis, regions: list[Section]) -> bool:
    return len(regions) == 1 and regions[0].start <= 0.0 and regions[0].end >= analysis.duration


# --------------------------------------------------------------------------- generation


@dataclass
class GenerateResult:
    video_path: Path
    audio_path: Path
    report: str
    events: list[SfxEvent]
    layers: list[Layer]
    ledger: list[LedgerEntry]
    generated_path: Path | None = None  # the generated audio on its own, same timing and level
    mixes: list[SectionMix] = field(default_factory=list)
    master_info: MasterInfo | None = None
    studio: "StudioSeed | None" = None  # everything the studio needs to edit this result clip by clip
    warnings: list[str] = field(default_factory=list)  # things the user should know first (e.g. a refused song)


@dataclass
class StudioSeed:
    """The parts of a generation the studio edits: the song (and its stems), the clips, the sounds."""
    analysis: Analysis
    settings: GenerateSettings
    base: np.ndarray
    stems: dict[str, np.ndarray] | None
    events: list[SfxEvent]
    layers: list[Layer]
    palette: dict[str, list[np.ndarray]]  # sound id -> pitch variants
    sounds: dict[str, dict]  # sound id -> {"prompt", "weight", "used_for"}
    ref_lufs: float
    regions: list[Section]
    whole: bool
    video_path: Path
    tone: ToneRef | None = None  # what every generated part is shaped towards (see blend.py)
    freezes: list[Section] = field(default_factory=list)  # where the music cuts out if freeze cuts are on


def make_sound(
    backend: Backend, sound_id: str, prompt: str, weight: str, seed: int, ref_lufs: float,
    sr: int = SAMPLE_RATE, say: Callable[[str], None] = _noop, tone: ToneRef | None = None, key: str | None = None,
) -> list[np.ndarray]:
    """Generate one palette sound: checked (and re-rolled once if it would sound bad), trimmed to a
    one-shot, its top end brought into line with the song (`tone`), tuned to the song's `key` if it
    has a clear pitch, set to its loudness relative to the song, in three slight variants."""
    cfg = SOUND_WEIGHTS[weight]
    role = cfg["role"]
    prompt = tidy_free_text(prompt, "SFX")  # a typed prompt gets the formula's tag; written ones are unchanged
    raw = backend.sfx(prompt, cfg["duration"], seed, role)
    problem = one_shot_problem(raw, role, sr) if backend.reroll_failed_sounds else None
    if problem:
        retry = backend.sfx(prompt, cfg["duration"], seed + 1009, role)
        if one_shot_problem(retry, role, sr) is None:
            raw = retry
            say(f"The first '{sound_id}' sound was {problem}, so it was generated again; the new one passed the check.")
        else:
            say(f"The '{sound_id}' sound was {problem} on two tries; it's cut short to keep it tidy. Try another seed.")
    shot = prepare_one_shot(fit_one_shot(_highpass(raw, sr), tone, sr), sr, cfg["max_len"])
    f0 = pitch_of(shot, sr)
    if f0 is not None and key:
        shift = semitones_to_key(f0, key)
        if abs(shift) >= 0.15:  # more than ~15 cents out: audible against the song
            shot = repitch(shot, shift, sr)
            say(f"The '{sound_id}' sound was tuned {shift:+.1f} semitones to sit in {key}.")
    loud = hit_loudness(shot, sr)
    if loud is not None:  # every sound lands at a set loudness relative to the song
        shot = shot * db_to_gain(ref_lufs + cfg["offset_db"] - loud)
    return _variants(shot.astype(np.float32), sr, pitched=f0 is not None)


def mixdown(
    base: np.ndarray, events: list[SfxEvent], layers: list[Layer], stems: dict[str, np.ndarray] | None,
    regions: list[Section], whole: bool, master_target: str | None, sr: int = SAMPLE_RATE,
    track_db: dict[str, float] | None = None, preview: bool = False,
    cuts: list[tuple[float, float]] | None = None, cut_style: str = "cut", dense: bool = False,
) -> tuple[np.ndarray, np.ndarray, MasterInfo]:
    """Mix, then master (whole video) or limit and splice into the untouched original (parts only).

    Returns (mix, generated-only bus at the same gain, info). `preview` skips loudness mastering
    (it's slow) and only makes peaks safe, for quick listening in the studio.
    """
    mix, bus = render_mix(base, events, layers, sr, stems=stems, track_db=track_db, cuts=cuts, cut_style=cut_style)
    if whole and not np.any(base):  # a new track: no mastered song to carry it, so glue it first
        mix = glue_mix(mix, sr, dense=dense)
        bus = mix.copy()
    spans = [(r.start, r.end) for r in regions]
    if whole and not preview:
        target = LOUDNESS_TARGETS.get(master_target) if master_target else None
        mix, info = master(mix, sr, target)
        curve = info.curve
    else:
        curve = limiter_gain(mix, sr)
        mix = mix * curve[:, None]
        if not whole:
            # Only the edited parts may change: splice the limited edit into the untouched original.
            mix = restrict_to_regions(mix, base, spans, sr)
            bus = restrict_to_regions(bus, np.zeros_like(bus), spans, sr)
        reduction = -20 * float(np.log10(max(float(curve.min()), 1e-9)))
        if preview:
            info = MasterInfo(None, 0.0, 0.0, reduction)
        else:
            info = MasterInfo(loudness_lufs(mix, sr), true_peak_db(mix), 0.0, reduction)
    # The generated-only file gets exactly the gain the full mix got, so it lines up with it in level.
    bus = (bus * curve[:, None]).astype(np.float32)
    if not preview and true_peak_db(bus) > -1.0:  # alone it can still peak higher than in the mix (rare)
        bus, _ = limit_true_peak(bus, sr)
    return mix.astype(np.float32), bus, info


def generate(
    analysis: Analysis,
    settings: GenerateSettings,
    progress: Progress | None = None,
    log: Callable[[str], None] | None = None,
) -> GenerateResult:
    """Score the dance. If Stability refuses the song as copyrighted part-way through an edit, the
    video gets a new track from the dance instead (the song's timing, none of the song)."""
    settings = intensify(settings)
    try:
        return _generate(analysis, settings, progress, log)
    except _SongRefused:
        result = _generate(analysis, replace(settings, soundtrack="new"), progress, log)
        result.warnings.insert(0, switch_warning())
        return result


def _generate(
    analysis: Analysis,
    settings: GenerateSettings,
    progress: Progress | None = None,
    log: Callable[[str], None] | None = None,
) -> GenerateResult:
    progress = progress or _noop
    notes: list[str] = []

    def say(msg: str) -> None:
        notes.append(msg)
        (log or _noop)(msg)

    # A new track: generated as for a video with no music, on the song's tempo and bar lines; the
    # song is only listened to here, for where it drops back (its breaks), and never uploaded.
    new = new_track(analysis, settings)
    if new:
        analysis = _without_song(analysis)
    style = get_style(settings.style_key or analysis.style_key, settings.extra_prompt)
    plan = plan_generation(analysis, settings)
    # The style of each section, so a routine that changes style mid-way gets music to match each part.
    section_styles = detect_section_styles(analysis.motion, [(s.start, s.end) for s in plan.sections])
    if analysis.style is not None and analysis.style.chosen:  # the user's choice holds in every section
        section_styles = [analysis.style] * len(section_styles)
    backend = make_backend(settings.backend)
    sr = SAMPLE_RATE
    base = load_audio(analysis.audio_path)
    song = None
    if new:  # the song is left out of the mix entirely
        song, base = base, np.zeros_like(base)
    # Everything generated is levelled by perceived loudness (LUFS) against the song.
    song_lufs = loudness_lufs(base, sr)
    ref_lufs = song_lufs if (song_lufs is not None and song_lufs > -45 and not analysis.music.silent) else -16.0

    # 0. Split the original song into vocals / drums / bass / other, so the mix can keep the voice
    #    up while the parts that clash with the new audio go down.
    stems = None
    gen_start = 0.0
    if settings.separate_stems and not analysis.music.silent and (plan.sections or plan.accents):
        try:
            stems = separate(analysis.audio_path, progress=lambda f, d: progress(0.25 * f, d))
            if stems is not None:
                stems = {k: _fit_length(v, len(base)) for k, v in stems.items()}
            gen_start = 0.25
        except Exception as e:  # noqa: BLE001 - separation is an enhancement; never fail the edit over it
            say(f"Stem separation unavailable ({type(e).__name__}: {e}); the song is turned down as a whole instead.")

    # Every generated part is shaped towards one sound: the song's instrumental (or the whole song),
    # so the new parts blend with the song and with each other. With no music, the first generated
    # beat sets the sound the others follow.
    tone = None if analysis.music.silent else song_tone(base, stems, sr)

    # 1. Prompts written for this video: the song and the dancer's moves, measured, go to Claude
    #    (or the built-in writer), which writes every Stable Audio prompt below.
    progress(gen_start, "Writing prompts for this video")
    context = build_context(analysis, plan, style, settings.extra_prompt, base, sr, stems,
                            getattr(analysis, "tags", None), getattr(analysis, "key", None), section_styles)
    mode = settings.section_mode if settings.section_mode in ("remix", "switch", "drums") else "remix"
    remix = mode != "drums" and not analysis.music.silent
    context["section_mode"] = mode if remix else "drums"
    if settings.adventure in ("bold", "experimental"):  # (left out when faithful, so earlier prompts stay cached)
        context["adventure"] = {"level": settings.adventure, "seed": settings.seed}
        context["max_sounds"] = max_sounds(settings)
    prompts = write_prompts(context, style, analysis.tempo, settings.seed,
                            prefer_claude=settings.prompt_writer != "builtin", log=log)
    used_ids = {prompts.accent_sound.get(i) for i in range(len(plan.accents))}
    sounds = [sp for sp in prompts.sounds if sp.id in used_ids]

    total = max(1, len(sounds) + (len(plan.sections) if (settings.section_beat or settings.inpaint) else 0) + len(plan.fills))
    done = 0

    def step(desc: str) -> None:
        nonlocal done
        progress(min(0.9, gen_start + (0.9 - gen_start) * done / total), desc)
        done += 1

    # 2. The sound palette, reused (with small pitch variations) on the moves assigned to each sound.
    #    Each sound is checked, and generated once more with another seed if it would sound bad.
    palette: dict[str, list[np.ndarray]] = {}
    for spec in sounds:
        step(f"Generating sound: {spec.id}")
        palette[spec.id] = make_sound(backend, spec.id, spec.prompt, spec.weight, settings.seed, ref_lufs, sr, say,
                                      tone=tone, key=getattr(analysis, "key", None))

    rng = np.random.default_rng(settings.seed)
    used = {sid: 0 for sid in palette}
    events = []
    for i, acc in enumerate(plan.accents):
        spec = prompts.sound(prompts.accent_sound.get(i, ""))
        variants = palette[spec.id]
        variant = used[spec.id] % len(variants)
        audio = variants[variant]
        used[spec.id] += 1
        lead = attack_time(audio, sr)  # start the sound early by its attack, so it peaks on the hit
        gain = settings.sfx_level_db + 20 * np.log10(0.6 + 0.4 * acc.hit.strength) + rng.uniform(-0.5, 0.5)
        if acc.hit.covered and not new:
            gain -= 2  # the music already accents this one
        if acc.role == "tick":
            gain += TICK_DB
        events.append(SfxEvent(acc.time - lead, audio, gain, SOUND_WEIGHTS[spec.weight]["role"], spec.id, variant))

    # 3. Style sections: inpaint the song itself, or layer a generated beat on top.
    layers: list[Layer] = []
    mixes: list[SectionMix] = []
    manual = settings.stem_levels_db if settings.stem_mode == "manual" else None
    inpaint_ok = settings.inpaint and not new
    warnings: list[str] = []
    if inpaint_ok and not analysis.music.silent and plan.sections:
        when = refused_before(analysis.audio_path)
        if when:  # refused as copyrighted before: don't upload it again, say so straight away
            inpaint_ok = False
            warnings.append(refusal_warning(when))
    # Sections danced in the same style play one generation (one prompt, long enough for the longest
    # of them), so they share one kit and a style that comes back costs nothing more.
    style_of = [section_styles[i].name if i < len(section_styles) else style.name for i in range(len(plan.sections))]
    guide = rhythm_guide_of(settings)
    shared: dict[str, tuple[str, float]] = {}
    for i, sec in enumerate(plan.sections):
        first, longest = shared.get(style_of[i], (prompts.section_beats[i][0], 0.0))
        shared[style_of[i]] = (first, max(longest, sec.length))
    for idx, sec in enumerate(plan.sections):
        span = f"{fmt_time(sec.start)}-{fmt_time(sec.end)}"
        beat_prompt = prompts.section_beats[idx][0]
        if inpaint_ok:
            step(f"Inpainting {span}")
            try:
                layer = _inpaint_layer(backend, beat_prompt, analysis, sec, base, settings.seed, sr)
                layer.prompt, layer.span, layer.meta = beat_prompt, (sec.start, sec.end), {"kind": "inpaint"}
                if stems is not None:
                    # Keep the singer over the restyled music: the AI regenerates the instrumental.
                    decision = decide_section(stems, layer.audio, sec.start, sec.end, sr, "inpaint", manual)
                    if manual is None:
                        keep = decision.carve_vocals
                        layer.stem_db = {k: (0.0 if (k == "vocals" and keep) else -120.0) for k in STEMS}
                        for k in STEMS:
                            decision.decisions[k].gain_db = layer.stem_db[k]
                            decision.decisions[k].reason = (
                                "lead vocal kept on top of the restyled section" if k == "vocals" and keep
                                else "replaced by the restyled (inpainted) music"
                            )
                    else:
                        layer.stem_db = {k: d.gain_db for k, d in decision.decisions.items()}
                    layer.audio = polish_generated(layer.audio, sr, carve_vocals=decision.carve_vocals and layer.stem_db["vocals"] > -90)
                    mixes.append(decision)
                layers.append(layer)
                continue
            except (StableAudioError, BackendUnsupported) as e:
                inpaint_ok = False
                if getattr(e, "copyright", False):
                    remember_refusal(analysis.audio_path, str(e))
                    raise _SongRefused() from e  # first found out now: it becomes a new track
                else:
                    say(f"Inpainting skipped ({e}). Using separately generated music instead.")
        if settings.section_beat or settings.inpaint:
            sec_style = style_of[idx]
            beat_prompt, longest = shared[sec_style]
            what = "remix" if remix else "beat"
            step(f"Generating {sec_style} {what} for {span}")
            section_lufs = loudness_lufs(base[int(sec.start * sr) : int(sec.end * sr)], sr)
            if section_lufs is None or section_lufs < -45 or analysis.music.silent:
                section_lufs = ref_lufs
            # A remix is the dance's own music, so it keeps its own sound (no shaping towards the
            # song's drums) and its bass and chords (they replace the song's).
            layer = _beat_layer(
                backend, beat_prompt, analysis, sec, settings.seed, sr,
                level_lufs=section_lufs, duck_db=-settings.base_level_in_section_db, label=f"{sec_style} {what}", say=say,
                song=base, tone=None if remix else tone, drums_only=stems is not None and not remix, gen_seconds=longest,
                guide=guide,
            )
            if tone is None and not remix:
                tone = tone_reference(layer.audio, sr, "the first generated beat")
            carve = False
            if stems is not None:
                decision = decide_section(stems, layer.audio, layer.start, sec.end, sr, layer.label, manual,
                                          drums_only=not remix, mode=mode if remix else "")
                layer.stem_db = {k: d.gain_db for k, d in decision.decisions.items()}
                carve = decision.carve_vocals and layer.stem_db["vocals"] > -6
                mixes.append(decision)
            elif remix:  # the song isn't split into parts, so its vocal can't be kept on its own
                layer.replace = True
                if idx == 0:
                    say("The song couldn't be split into parts, so the style sections replace it entirely, vocal included.")
            layer.audio = polish_generated(layer.audio, sr, carve_vocals=carve)
            if not analysis.music.silent:  # as loud as the song was here, and no peakier: no jump, no dip
                _follow_song(layer, base if stems is None else stems["drums"] + stems["bass"] + stems["other"], sr,
                             60.0 / analysis.tempo)
                _fit_section(layer, base, stems, sr)
            layer.prompt, layer.span, layer.level_lufs = beat_prompt, (sec.start, sec.end), section_lufs
            layer.meta = {**layer.meta, "kind": "beat", "carve": carve, "fit_db": layer.gain_db,
                          "mode": mode if remix else "drums"}
            layers.append(layer)

    # 4. Quiet stretches where the dancer keeps moving: a stripped-back groove at the same tempo, so
    #    the style sections still stand out against it. With no song, the music bed for the whole video.
    bed = analysis.music.silent
    for q in plan.fills:
        step(f"Generating {'the music bed' if bed else 'fill'} for {fmt_time(q.start)}-{fmt_time(q.end)}")
        layers.append(
            _beat_layer(
                backend, prompts.fill_prompt, analysis, q, settings.seed, sr,
                level_lufs=ref_lufs - 2, duck_db=0, label="music bed" if bed else "fill", say=say,
                tone=None if bed else tone,  # a full track isn't shaped like the style's drums
                drums_only=stems is not None,
                guide=guide,
            )
        )
        if tone is None and not bed:
            tone = tone_reference(layers[-1].audio, sr, "the first generated beat")
        layers[-1].audio = polish_generated(layers[-1].audio, sr)
        layers[-1].prompt, layers[-1].span, layers[-1].level_lufs = prompts.fill_prompt, (q.start, q.end), ref_lufs - 2
        layers[-1].meta = {**layers[-1].meta, "kind": "fill", "carve": False}
        if new:  # on the song's beats; and it drops back where the song did (its breaks)
            _lock_bed(layers[-1], song, np.asarray(analysis.grid, dtype=float), 60.0 / analysis.tempo, sr, say)
            _follow_song(layers[-1], song, sr, 60.0 / analysis.tempo, depth_db=NEW_TRACK_FOLLOW_DB)

    followed = [l for l in layers if l.meta.get("guide")]
    if followed:
        source = "the dancer's hits" if guide["kind"] == "dancer" else "your recorded rhythm"
        say(f"Rhythm guide: {len(followed)} beat{'s' if len(followed) != 1 else ''} made with Stable Audio "
            f"audio-to-audio from {source} (strength {guide['strength']:.2f}), so they hit where the guide does.")

    progress(0.92, "Mixing and mastering")
    whole = whole_video(analysis, plan.regions)
    mix, bus, info = mixdown(base, events, layers, stems, plan.regions, whole, settings.master_target, sr,
                             cuts=freeze_cuts(settings, plan.freezes), cut_style=settings.freeze_cuts,
                             dense=settings.adventure in INTENSITY)

    tag = time.strftime("%H%M%S")
    audio_out = write_wav(analysis.work_dir / f"edited_{tag}.wav", mix, bits=24)
    generated_out = write_wav(analysis.work_dir / f"generated_only_{tag}.wav", bus, bits=24)
    progress(0.96, "Writing video")
    video_out = mux_video(analysis.video_path, audio_out, analysis.work_dir / f"edited_{tag}.mp4", analysis.info)
    progress(1.0, "Done")
    shaped = "fills and sound effects" if remix else "beats, fills and sound effects"
    blend = ("" if tone is None else
             (f"{shaped} shaped towards the sound of {tone.source}" if tone.profile is not None
              else f"{shaped} kept to the song's bandwidth")
             + (f" (it stops at {tone.bandwidth / 1000:.1f} kHz, so they do too)" if tone.bandwidth < 18000 else "")
             + ("; in the style sections the song switches to the dance's own music, which comes in on the one and "
                "hands back at the end of a bar, level matched to the song" if remix and plan.sections else
                "; beats come in on the one and hand back at the end of a bar, with level matched to the song")
             + _fit_note(layers))
    report = _report(backend, plan, events, layers, notes, mixes, info, settings, stems is not None, base, whole, prompts,
                     blend, warnings, soundtrack=_new_track_line(analysis, layers) if new else "")
    sound_info = {sp.id: {"prompt": sp.prompt, "weight": sp.weight, "used_for": sp.used_for} for sp in sounds}
    seed_ = StudioSeed(analysis, settings, base, stems, events, layers, palette, sound_info, ref_lufs,
                       list(plan.regions), whole, video_out, tone, list(plan.freezes))
    return GenerateResult(video_out, audio_out, report, events, layers, backend.ledger, generated_out, mixes, info, seed_,
                          warnings)


def _fit_length(audio: np.ndarray, n: int) -> np.ndarray:
    if len(audio) >= n:
        return audio[:n]
    return np.pad(audio, ((0, n - len(audio)), (0, 0)))


def _highpass(audio: np.ndarray, sr: int, hz: float = 30.0) -> np.ndarray:
    """Remove sub-sonic rumble (inaudible, but it eats a PA's headroom)."""
    from pedalboard import HighpassFilter

    out = HighpassFilter(cutoff_frequency_hz=hz)(np.ascontiguousarray(audio.T, dtype=np.float32), sr)
    return np.ascontiguousarray(out.T, dtype=np.float32)


TONAL_SHARE = 0.10  # a beat with more of its sound than this in bass / chords / melody gets split


def _keep_drums(raw: np.ndarray, sr: int, work_dir: Path, label: str, say: Callable[[str], None] = _noop) -> np.ndarray:
    """Over a song, a style beat is drums and percussion only: the song's own bass, chords and melody
    keep playing, and a second set would clash with them. The prompt asks for drums only; if the
    generation came back with its own bass or chords anyway, Demucs splits it and only its drums
    are kept. A beat that's already (nearly) all drums is left untouched, with no separation artefacts."""
    try:
        path = write_wav(Path(work_dir) / f"beat_{hashlib.sha1(raw.tobytes()).hexdigest()[:16]}.wav", raw, sr, bits=24)
        parts = separate(path)
    except Exception as e:  # noqa: BLE001 - separation is a safety net; never fail the edit over it
        say(f"Couldn't check the {label} for bass or chords ({type(e).__name__}); it's used as generated.")
        return raw
    if parts is None:
        return raw
    parts = {k: _fit_length(v, len(raw)) for k, v in parts.items()}
    total = sum(float(np.mean(np.square(v))) for v in parts.values()) + 1e-12
    tonal = sum(float(np.mean(np.square(parts[k]))) for k in ("bass", "other", "vocals")) / total
    if tonal < TONAL_SHARE:
        return raw
    say(f"The {label} came with its own bass or chords ({tonal:.0%} of its sound), so only its drums are used: "
        "the song's own parts keep playing under it.")
    return parts["drums"].astype(np.float32)


def _beat_layer(
    backend: Backend,
    prompt: str,
    analysis: Analysis,
    span: Section,
    seed: int,
    sr: int,
    level_lufs: float,
    duck_db: float,
    label: str,
    say: Callable[[str], None] = _noop,
    song: np.ndarray | None = None,
    tone: ToneRef | None = None,
    drums_only: bool = False,
    gen_seconds: float | None = None,
    guide: dict | None = None,
) -> Layer:
    """Generate a beat at the song's tempo, stretch it to match and lock it onto the song's bars.

    `guide` ({"kind", "recording", "strength"}): generate with audio-to-audio from a rhythm guide
    instead (see _guided_take), so the beat follows the guide's timing; text-to-audio if that fails.

    `drums_only`: over a song, only the beat's drums and percussion are kept (see _keep_drums).
    `gen_seconds`: generate for this long a span (sections in one style share one generation).

    `span` starts and ends on bar lines (see plan_generation). The generated groove's own "one"
    lands on the song's: it comes in on the bar line (fading in over a fraction of a beat just
    before it, so its first hit is at full level) and hands back to the song at the end of a bar,
    fading out over the last half beat. With `tone`, it's shaped towards the song's sound first.
    """
    # The song's exact local tempo around this span (from the tracked beats).
    period, _ = local_beat_line(analysis.grid, span.start, span.end, analysis.tempo)
    bpm = 60.0 / period
    preroll = min(PREROLL_BEATS * period, MAX_PREROLL)
    guided = None
    if guide and guide.get("kind") in ("dancer", "recording"):
        try:
            guided = _guided_take(backend, prompt, analysis, span, seed, sr, guide, period, preroll,
                                  drums_only, label, say)
        except (StableAudioError, BackendUnsupported, GuideError) as e:
            say(f"The rhythm guide for {fmt_time(span.start)}-{fmt_time(span.end)} couldn't be used ({e}); "
                f"that {label} was generated from the prompt alone.")
    if guided is not None:
        loop, downbeat, guide_meta = guided
    else:
        loop, downbeat = _prompted_take(backend, prompt, analysis, span, seed, sr, period, bpm, preroll, label, say,
                                        song, drums_only, gen_seconds)
        guide_meta = {}
    a = int(round((downbeat - preroll) * sr))
    audio = loop[a : a + int(round((span.length + preroll) * sr))]
    if len(audio) < int(round((span.length + preroll) * sr)):  # a short take: silence, not a wrong length
        audio = _fit_length(audio, int(round((span.length + preroll) * sr)))
    if tone is not None:  # shaped on the part that's used, not the intro that was skipped
        audio, _ = match_tone(audio, tone, sr)
        audio, _ = match_punch(audio, tone, sr)
    audio = match_loudness(audio, level_lufs, sr)
    return Layer(start=span.start - preroll, audio=audio, fade_in=preroll, fade_out=min(0.5 * period, 0.3),
                 duck_db=duck_db, label=label, meta={"preroll": preroll, **guide_meta})


def _guided_take(
    backend: Backend, prompt: str, analysis: Analysis, span: Section, seed: int, sr: int, guide: dict,
    period: float, preroll: float, drums_only: bool, label: str, say: Callable[[str], None],
) -> tuple[np.ndarray, float, dict]:
    """Audio-to-audio from a rhythm guide: (take, where the span's start is in it, layer meta).

    The guide starts a bar before the span (so the groove is going by the one) and is at least as
    long as Stable Audio's shortest input. The take keeps the guide's timing, so it lines up with
    the video as the guide does; a fine nudge against the guide's onsets takes out any offset.
    """
    lead = min(span.start, BEATS_PER_BAR * period)
    g0 = span.start - lead
    g1 = min(g0 + MAX_SECONDS, max(span.end + period, g0 + MIN_INPUT_SECONDS))
    guide_audio = build_guide(analysis, guide["kind"], guide.get("recording"), g0, g1, sr)
    digest = hashlib.sha1(guide_audio.tobytes()).hexdigest()[:12]
    path = write_wav(analysis.work_dir / f"guide_{guide['kind']}_{digest}.wav", guide_audio, sr)
    strength = float(guide.get("strength", strength_for(0.5)))
    raw = backend.guided(path, prompt, g1 - g0, strength, seed)
    if drums_only:
        raw = _keep_drums(raw, sr, analysis.work_dir, label, say)
    raw = _fit_length(raw, max(len(raw), len(guide_audio)))
    followed, chance = guide_followed(raw, guide_audio, sr)
    if followed - chance >= GUIDE_FOLLOW_MIN:
        seg = guide_audio[int(lead * sr) : int((lead + span.length) * sr)]
        nudge = nudge_to_song(raw, lead, seg, sr, 0.25 * period)
        downbeat = lead + (nudge or 0.0)
    else:
        # It played its own groove instead (measured at strength 0.9: 6% of the dancer's hits, fewer
        # than chance, and ~100 ms off the song's beat). Lining it up with the guide would leave it
        # off the beat: put its own beat on the song's instead.
        lag = beat_lag(raw[: len(guide_audio)], g0, np.asarray(analysis.grid, dtype=float), period, sr)
        nudge = lag
        downbeat = lead + (lag or 0.0)
        say(f"Stable Audio didn't follow the rhythm guide for {fmt_time(span.start)}-{fmt_time(span.end)} "
            f"({followed:.0%} of its hits, {chance:.0%} by chance), so the {label} was put on the song's beat "
            "instead. Set 'How tightly' tighter to make it follow the dance.")
    if downbeat < preroll:  # the span starts the video: room for the fade-in before the one
        raw = np.pad(raw, ((int(round((preroll - downbeat) * sr)), 0), (0, 0)))
        downbeat = preroll
    meta = {"guide": str(path), "guide_kind": guide["kind"], "guide_strength": strength,
            "guide_cfg": dict(guide), "guide_nudge_ms": round(1000 * (nudge or 0.0)),
            "guide_followed": round(followed, 2), "guide_chance": round(chance, 2)}
    if followed - chance < GUIDE_FOLLOW_MIN:
        meta.pop("guide")  # not counted as following the guide in the report
    return raw, downbeat, meta


GUIDE_FOLLOW_MIN = 0.25  # a take follows its guide if it hits this much more of the guide's hits than chance


def guide_followed(take: np.ndarray, guide: np.ndarray, sr: int, window: float = 0.05) -> tuple[float, float]:
    """How closely an audio-to-audio take kept its guide's timing: (share of the guide's onsets the
    take has an onset within `window` s of, the share a take with as many onsets at random would get).
    Measured live: strength 0.725 kept 94% (chance 32%), 0.55 kept 100% (37%), 0.9 kept 6% (22%)."""
    def onsets(x: np.ndarray) -> np.ndarray:
        m = x.mean(axis=1) if x.ndim == 2 else x
        return librosa.onset.onset_detect(y=m.astype(np.float32), sr=sr, units="time")
    n = min(len(take), len(guide))
    mine, theirs = onsets(take[:n]), onsets(guide[:n])
    if len(theirs) == 0 or len(mine) == 0:
        return 0.0, 0.0
    hit = float(np.mean([np.min(np.abs(mine - t)) < window for t in theirs]))
    probe = np.linspace(0.0, n / sr, 1000)
    chance = float(np.mean([np.min(np.abs(mine - t)) < window for t in probe]))
    return hit, chance


def _prompted_take(
    backend: Backend, prompt: str, analysis: Analysis, span: Section, seed: int, sr: int, period: float, bpm: float,
    preroll: float, label: str, say: Callable[[str], None], song: np.ndarray | None, drums_only: bool,
    gen_seconds: float | None,
) -> tuple[np.ndarray, float]:
    """Text-to-audio: a loop at the song's tempo, stretched to it, and where its bar to use starts."""
    gen_len = min(MAX_SECONDS, max(span.length, gen_seconds or 0.0) + 4.0)
    raw = backend.loop(prompt, gen_len, bpm, seed)
    if drums_only:
        raw = _keep_drums(raw, sr, analysis.work_dir, label, say)
    fit = fit_loop_to_tempo(raw, sr, bpm)
    if not fit.matched:
        measured = f"{fit.measured_bpm:.0f}" if fit.measured_bpm else "an unclear"
        say(
            f"The {label} for {fmt_time(span.start)}-{fmt_time(span.end)} came back at {measured} BPM instead of "
            f"{bpm:.0f}, too far to stretch cleanly, so it may drift off the beat. Try another seed."
        )
    loop = fit.audio

    # Stable Audio starts a generation on a bar line, so the loop's bars start at its first beat
    # (tested: the low end, the best bar cue, agrees on 17 of 26 generations, chance is 6 or 7).
    # The first bar is often a soft intro, so it's skipped when the loop is long enough.
    loop_period = period if fit.matched else 60.0 / (fit.measured_bpm or bpm)
    first = fit.phase if fit.phase < 0.5 * loop_period else fit.phase - loop_period
    first = max(0.0, first)
    total = len(loop) / sr
    bar_starts = first + BEATS_PER_BAR * loop_period * np.arange(8)
    usable = [t for t in bar_starts if t >= preroll and t + span.length <= total]
    downbeat = usable[1] if len(usable) > 1 else usable[0] if usable else max(preroll, first)
    # Fine timing against the song's own rhythm (tens of ms), so kicks and snares land together.
    if song is not None:
        nudge = nudge_to_song(loop, downbeat, song[int(span.start * sr) : int(span.end * sr)], sr, 0.25 * period)
        if nudge is not None and downbeat + nudge >= preroll:
            downbeat += nudge
    return loop, downbeat


PREROLL_BEATS = 0.25  # a beat fades in over this much of a beat before its bar line...
MAX_PREROLL = 0.12  # ...but no more than this, so it lands on the one rather than swelling in


MAX_BEAT_LIMIT_DB = 3.0  # at most this much peak limiting on a section's beat


def _fit_note(layers: list[Layer]) -> str:
    """The report's word on how the section beats were fitted (see _follow_song, _fit_section)."""
    beats = [l for l in layers if l.meta.get("kind") == "beat"]
    follow = max((l.meta.get("follow_db", 0.0) for l in beats), default=0.0)
    limit = max((l.meta.get("limit_db", 0.0) for l in beats), default=0.0)
    parts = []
    if follow >= 1.0:
        parts.append(f"they drop away where the song does (up to {follow:.0f} dB)")
    if limit >= 0.5:
        parts.append(f"their peaks are kept to the song's (up to {limit:.1f} dB of limiting), so the master doesn't squash those sections")
    return "; " + " and ".join(parts) if parts else ""


def _follow_song(layer: Layer, music: np.ndarray, sr: int, period: float, depth_db: float = 12.0) -> float:
    """Let a section's beat fall away where the song does (a break, a stop before a drop), instead
    of playing straight through it.

    `music` is the original's instrumental (or the whole song). Its level is taken a beat at a
    time, so the rhythm itself doesn't count, only the phrasing. Dips of more than 2 dB below its
    usual level (its 75th percentile in the section) are followed dB for dB, at most `depth_db`,
    eased in and out over a quarter beat. Returns the deepest dip put on the beat (dB).
    """
    s0, n = int(round(layer.start * sr)), len(layer.audio)
    lo, hi = max(s0, 0), min(s0 + n, len(music))
    if hi - lo < sr:
        return 0.0
    power = uniform_filter1d(np.mean(np.square(music[lo:hi]), axis=1), size=max(1, int(period * sr)), mode="nearest")
    db = 10 * np.log10(power + 1e-10)
    dip = np.clip(db - np.percentile(db, 75) + 2.0, -depth_db, 0.0)
    dip = uniform_filter1d(dip, size=max(1, int(0.25 * period * sr)), mode="nearest")
    gain = np.ones(n, np.float32)
    gain[lo - s0 : hi - s0] = 10 ** (dip / 20)
    layer.audio = (layer.audio * gain[:, None]).astype(np.float32)
    layer.meta = {**layer.meta, "follow_db": round(float(-dip.min()), 1)}
    return layer.meta["follow_db"]


def _fit_section(layer: Layer, base: np.ndarray, stems: dict[str, np.ndarray] | None, sr: int,
                 lift_db: float = 1.0) -> float:
    """Level a section's beat against the song, and keep the section no peakier than the song was there.

    - Level: the section (beat plus what's left of the song under it) plays as loud as the song
      did there, plus `lift_db`, which is about what the master's limiter takes back. So nothing
      jumps up or dips where the beat comes in. Sets `layer.gain_db`.
    - Peaks: the beat's kicks are lined up with the song's, so their peaks add up. Left alone, the
      final limiter squashes the whole section, vocal included, and it dipped 1-2 dB where the
      beat came in (measured). So wherever the section would peak above the song's highest peak
      there, the beat alone is limited (by at most MAX_BEAT_LIMIT_DB; the song is left alone).

    Returns the most limiting put on the beat (dB).
    """
    s0, n = int(round(layer.start * sr)), len(layer.audio)
    lo, hi = max(s0, 0), min(s0 + n, len(base))
    if hi - lo < sr:
        return 0.0
    core = slice(max(lo, s0 + int(layer.fade_in * sr)) - lo, min(hi, s0 + n - int(layer.fade_out * sr)) - lo)
    original = base[lo:hi]
    target = loudness_lufs(original[core], sr)
    if target is None or target < -45:
        return 0.0
    ceiling_db = 20 * np.log10(float(np.abs(original).max()))
    if stems is not None and layer.stem_db is not None:
        rest = sum(stems[k][lo:hi] * (0.0 if db <= -90 else db_to_gain(db)) for k, db in layer.stem_db.items())
    else:
        rest = original * (0.0 if layer.replace else db_to_gain(-abs(layer.duck_db)))
    shape = _fade_shape(n, int(layer.fade_in * sr), int(layer.fade_out * sr))[lo - s0 : hi - s0, None]
    layer.audio = layer.audio.copy()
    beat_gain = np.ones(hi - lo, np.float32)  # the limiting put on the beat so far
    for _ in range(6):
        beat = layer.audio[lo - s0 : hi - s0] * shape
        gain = layer.gain_db
        for _ in range(4):  # loudness isn't linear in the beat's gain: converge on the target
            now = loudness_lufs((rest + beat * db_to_gain(gain))[core], sr)
            if now is None:
                break
            change = target + lift_db - now
            gain = float(np.clip(gain + change, -9.0, 6.0))
            if abs(change) < 0.1:
                break
        layer.gain_db = gain
        mix = rest + beat * db_to_gain(gain)
        floor = db_to_gain(-MAX_BEAT_LIMIT_DB)
        if 20 * np.log10(float(np.abs(mix).max()) + 1e-12) <= ceiling_db + 0.3 or beat_gain.min() <= floor * 1.01:
            break
        # The limiter's curve for the whole section, put on the beat alone: that takes the beat's
        # share of each over-peak down, so repeat (re-levelling each time) until it's under.
        curve = limiter_gain(mix, sr, ceiling_db=ceiling_db + 0.3)  # (limiter_gain keeps a 0.3 dB margin)
        curve = np.maximum(curve, floor / np.maximum(beat_gain, 1e-6))
        layer.audio[lo - s0 : hi - s0] *= curve[:, None]
        beat_gain *= curve
    layer.meta = {**layer.meta, "limit_db": round(-20 * np.log10(max(float(beat_gain.min()), 1e-6)), 1)}
    return layer.meta["limit_db"]


def _inpaint_layer(
    backend: Backend, prompt: str, analysis: Analysis, sec: Section, base: np.ndarray, seed: int, sr: int
) -> Layer:
    """Regenerate just this section of the song in the new style (needs a royalty-free track)."""
    duration = len(base) / sr
    if duration < MIN_INPUT_SECONDS:
        raise BackendUnsupported(f"the track is shorter than {MIN_INPUT_SECONDS} s")
    # Send the section with ~20 s of context either side, within Stable Audio's 6-380 s input limits.
    w0, w1 = max(0.0, sec.start - 20), min(duration, sec.end + 20)
    if w1 - w0 < MIN_INPUT_SECONDS:
        w1 = min(duration, w0 + MIN_INPUT_SECONDS)
        w0 = max(0.0, w1 - MIN_INPUT_SECONDS)
    if w1 - w0 > MAX_SECONDS:
        w0 = max(0.0, sec.start - 5)
        w1 = min(duration, w0 + MAX_SECONDS)

    src = write_wav(analysis.work_dir / f"inpaint_src_{w0:.1f}_{w1:.1f}.wav", base[int(w0 * sr) : int(w1 * sr)])
    mask_start, mask_end = sec.start - w0, min(sec.end, w1) - w0
    out = backend.inpaint(src, prompt, mask_start, mask_end, seed)

    xfade = 0.5
    seg_start = max(0.0, mask_start - xfade)
    segment = out[int(seg_start * sr) : int((mask_end + xfade) * sr)]
    return Layer(start=w0 + seg_start, audio=segment, fade_in=xfade, fade_out=xfade, replace=True, label="inpaint")


def _variants(shot: np.ndarray, sr: int, pitched: bool = False) -> list[np.ndarray]:
    """The same one-shot slightly detuned either way, so repeated hits don't sound robotic:
    +-0.5 semitones for drums and noises, but only +-0.1 (10 cents, like a played instrument)
    for a pitched sound, which would otherwise go out of tune with the song."""
    variants = [shot]
    if len(shot) < 1024:
        return variants
    step = 0.1 if pitched else 0.5
    for semitones in (-step, step):
        target = int(round(sr / 2 ** (semitones / 12)))
        variants.append(librosa.resample(np.ascontiguousarray(shot.T), orig_sr=sr, target_sr=target).T.astype(np.float32))
    return variants


def _report(
    backend: Backend, plan: Plan, events: list[SfxEvent], layers: list[Layer], notes: list[str],
    mixes: list[SectionMix] | None = None, info: MasterInfo | None = None, settings: GenerateSettings | None = None,
    separated: bool = False, base: np.ndarray | None = None, whole: bool = True, prompts: PromptPlan | None = None,
    blend: str = "",
    warnings: list[str] | None = None,
    soundtrack: str = "",
) -> str:
    by_role = {r: sum(e.role == r for e in events) for r in ROLES}
    role_text = ", ".join(f"{n} {r}" for r, n in by_role.items() if n) or "none"
    new_calls = [e for e in backend.ledger if not e.cached]
    lines = [
        "### Result",
        *[line for w in (warnings or []) for line in (f"> **Warning:** {w}", "")],
        *([f"- **Soundtrack:** {soundtrack}"] if soundtrack else []),
        f"- **Sound source:** {backend.name}",
        f"- **Edited parts:** {format_sections(plan.regions)}",
        f"- **Sound effects:** {len(events)} ({role_text}) on the strongest of {plan.candidates} candidate moves"
        + (f", amount *{settings.sfx_amount}*" if settings else "")
        + (f"; {sum(a.snapped for a in plan.accents)} nudged onto the music's grid (beat, half-beat or sixteenth)" if any(a.snapped for a in plan.accents) else ""),
        f"- **Layers:** {', '.join(l.label for l in layers) or 'none'}",
    ]
    held = [f for f in plan.freezes if f.label != "drop"]
    drops = [f for f in plan.freezes if f.label == "drop"]
    if settings is not None and freeze_cuts(settings, plan.freezes):
        how = "winds down like a tape stop" if settings.freeze_cuts == "tapestop" else "cuts out"
        if held:
            lines.append(f"- **Freezes:** the music {how} on {len(held)} "
                         f"({', '.join(f'{fmt_time(f.start)}-{fmt_time(f.end)}' for f in held)}) "
                         "and comes back, in time, when the dancer moves")
        if drops:
            lines.append(f"- **Drops:** the music {how} for the half-beat before {len(drops)} big "
                         f"hit{'s' if len(drops) != 1 else ''} ({', '.join(fmt_time(f.end) for f in drops)}) "
                         "and slams back in on the hit")
    if blend:
        lines.append(f"- **Blending:** {blend}")
    if prompts is not None:
        lines.append(f"- **Prompts written by:** {prompts.source}" + (f" ({prompts.note})" if prompts.note else ""))
        if prompts.song_read:
            lines.append(f"- **How it read the video:** {prompts.song_read}")
    if backend.credits_used or any(e.cached for e in backend.ledger):
        cached = sum(e.cached for e in backend.ledger)
        lines.append(
            f"- **Stable Audio:** {len(new_calls)} new generations, {backend.credits_used} credits "
            f"(${backend.credits_used / 100:.2f}); {cached} reused from cache"
        )
    if info is not None:
        before = loudness_lufs(base) if base is not None else None
        loud = f"{info.loudness_lufs:.1f} LUFS" if info.loudness_lufs is not None else "n/a"
        if whole and settings is not None and settings.master_target:
            target = f"mastered for **{settings.master_target}** ({LOUDNESS_TARGETS[settings.master_target]:.0f} LUFS target)"
        elif whole:
            target = "level kept, peaks made safe"
        else:
            target = "only the edited parts were limited; everything else is the untouched original"
        orig = f" (original {before:.1f} LUFS)" if before is not None else ""
        lines.append(
            f"- **Output:** 24-bit WAV, {target}: {loud}{orig}, true peak {info.true_peak_db:.1f} dBTP"
            + (f", limiter caught peaks by up to {info.max_reduction_db:.1f} dB" if info.max_reduction_db > 0.05 else "")
        )
    if separated:
        lines.append("- **Original song:** split into vocals / drums / bass / other by AI (Demucs); vocals are never ducked under SFX")
    if prompts is not None and (prompts.sounds or prompts.section_beats):
        lines += ["", "**Sounds designed for this video:**", ""]
        used = {e for e in prompts.accent_sound.values()}
        for sp in prompts.sounds:
            if sp.id in used:
                n = sum(1 for v in prompts.accent_sound.values() if v == sp.id)
                lines.append(f"- `{sp.id}` ({sp.weight}, on {n} move{'s' if n != 1 else ''}): {sp.used_for}")
        for i, (prompt, why) in sorted(prompts.section_beats.items()):
            if i < len(plan.sections):
                sec = plan.sections[i]
                lines.append(f"- Beat {fmt_time(sec.start)}-{fmt_time(sec.end)}: {why}")
    lines += mix_table(mixes or [], fmt_time)
    if backend.ledger:
        lines += ["", "| Generated | Prompt | Length | Source |", "|---|---|---|---|"]
        for e in backend.ledger:
            prompt = e.prompt.replace("|", "/")
            lines.append(f"| {e.kind} | {prompt} | {e.seconds:.1f}s | {'cache' if e.cached else 'new'} |")
    if notes:
        lines += ["", *[f"> {n}" for n in notes]]
    return "\n".join(lines)


NEW_TRACK_FOLLOW_DB = 9.0  # how far a new track drops back where the song had a break


def _low_onsets(audio: np.ndarray, start: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """The onset strength of `audio`'s low end (kick and bass, so off-beat hi-hats don't fool it),
    with each frame's time once `audio` is placed at `start` s."""
    import librosa

    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    low = librosa.feature.melspectrogram(y=mono.astype(np.float32), sr=sr, hop_length=256, n_mels=64, fmax=8000)[:10]
    env = np.maximum(0.0, np.diff(np.log1p(low), axis=1)).sum(axis=0)
    return start + (np.arange(len(env)) + 1) * 256 / sr, env


def _lag_at(t: np.ndarray, env: np.ndarray, g: np.ndarray, period: float) -> float:
    lags = np.arange(-0.5, 0.5, 0.01) * period
    return float(lags[int(np.argmax([np.interp(g + lag, t, env).mean() for lag in lags]))])


def beat_lag(audio: np.ndarray, start: float, grid: np.ndarray, period: float, sr: int) -> float | None:
    """Where `audio` (placed at `start` s) puts its beats against `grid`: the lag, within half a beat
    either way, at which its low end hits hardest. None when too little of it overlaps the grid to tell."""
    t, env = _low_onsets(audio, start, sr)
    g = grid[(grid > t[0] + period) & (grid < t[-1] - period)]
    return _lag_at(t, env, g, period) if len(g) >= 8 else None


def beat_drift(audio: np.ndarray, start: float, grid: np.ndarray, period: float, sr: int,
               span: int = 8) -> list[tuple[float, float]]:
    """beat_lag over a sliding window (`span` beats, half-overlapping): (time, lag) pairs, unwrapped,
    so a track running slightly fast or slow shows as lags that slide steadily one way."""
    t, env = _low_onsets(audio, start, sr)
    g = grid[(grid > t[0] + period) & (grid < t[-1] - period)]
    out = [(float(g[i:i + span].mean()), _lag_at(t, env, g[i:i + span], period))
           for i in range(0, len(g) - span + 1, span // 2)]
    if not out:
        return []
    lags = np.unwrap(np.array([l for _, l in out]), period=period)
    return [(w, float(l)) for (w, _), l in zip(out, lags)]


def _fit_drift(drift: list[tuple[float, float]], period: float) -> tuple[float, float] | None:
    """A line (lag = a + b * time) through `drift`, ignoring windows that disagree by more than a
    sixth of a beat (a break, a fill). None with too few windows to trust."""
    if len(drift) < 3:
        return None
    w, l = np.array(drift).T
    keep = np.ones(len(w), dtype=bool)
    for _ in range(2):
        b, a = np.polyfit(w[keep], l[keep], 1)
        keep = np.abs(l - (a + b * w)) < period / 6
        if keep.sum() < 3:
            return None
    b, a = np.polyfit(w[keep], l[keep], 1)
    return float(a), float(b)


BED_DRIFT_MAX = 0.06  # a bed off the song's tempo by more than this (6%) isn't stretched to it


def _lock_bed(layer: Layer, song: np.ndarray, grid: np.ndarray, period: float, sr: int, say: Callable[[str], None]) -> None:
    """Put a new track's beats where the song had its own, measured on this machine, for its whole
    length: Stable Audio only roughly keeps a prompted tempo (a 130 BPM bed can run at 132, ~100 ms
    adrift every few bars), and the loop phase is a guess (an off-beat hi-hat can pass for the beat).
    So: stretch it to the song's tempo, then shift it onto the song's beats."""
    fit = _fit_drift(beat_drift(layer.audio, layer.start, grid, period, sr), period)
    if fit is not None and 0.001 < abs(fit[1]) < BED_DRIFT_MAX:
        # lag grows by b per second of song: the bed's beats come every period * (1 + b), so play it
        # (1 + b) times as fast. Rubber Band keeps the drums sharp; the pitch stays put.
        rate = 1.0 + fit[1]
        stretched = time_stretch(np.ascontiguousarray(layer.audio.T, dtype=np.float32), sr, float(rate))
        layer.audio = np.ascontiguousarray(np.asarray(stretched).T, dtype=np.float32)
        layer.meta = {**layer.meta, "tempo_fix": round((rate - 1) * 100, 2)}
        say(f"The new track ran {abs(rate - 1) * 100:.1f}% {'slow' if rate > 1 else 'fast'} against the song "
            "and was stretched to its tempo.")
    mine = beat_lag(layer.audio, layer.start, grid, period, sr)
    theirs = beat_lag(song, 0.0, grid, period, sr)
    if mine is None or theirs is None:
        return
    shift = theirs - mine
    if abs(shift) < 0.01:
        return
    n = int(round(abs(shift) * sr))
    if shift > 0 or layer.start + shift >= 0:  # later, or earlier but still after 0:00
        layer.start += shift
    else:  # would start before 0:00: trim its head instead
        layer.audio = layer.audio[n:]
    layer.meta = {**layer.meta, "lock_ms": round(shift * 1000)}
    say(f"The new track's beat was {abs(shift) * 1000:.0f} ms {'early' if shift > 0 else 'late'} against the song's, "
        "so it was moved to land on it.")


def _new_track_line(analysis: Analysis, layers: list[Layer]) -> str:
    """The report's word on a new track: what of the song it kept (its timing) and what it didn't."""
    dip = max((l.meta.get("follow_db", 0.0) for l in layers if l.meta.get("kind") == "fill"), default=0.0)
    return ("a **new track from the dance**, written by Stable Audio 3 for this routine. Your song isn't in it and "
            f"was never uploaded: only its timing was kept, {analysis.tempo:.0f} BPM and its bar lines, so every hit "
            "still lands where the dancer put it"
            + (f", and the track drops back (up to {dip:.0f} dB) where the song had its breaks" if dip >= 1 else ""))


def refusal_warning(when: str | None = None) -> str:
    """What to tell the user when Stability refused a song as copyrighted before (`when`) and they
    still chose to edit it."""
    said = f"Stability AI refused this song on {when}" if when else "Stability AI refused to inpaint this song"
    return (f"**{said}:** it matched copyrighted music, and Stability only rewrites music you have the rights "
            "to." + (" It wasn't sent again." if when else "")
            + " Editing it, the style sections use separately generated music instead of inpainting. Or choose "
            "**New track from the dance** under Soundtrack: an original track on the song's beats.")


def switch_warning() -> str:
    """What to tell the user when an edit became a new track because Stability refused the song."""
    return ("**Stability AI refused this song:** it matched copyrighted music, and Stability only rewrites music you "
            "have the rights to. So this video got a **new track from the dance** instead: an original track on the "
            "song's tempo and beats, with the song left out. Set Soundtrack back to *Edit my song* to keep the song "
            "(without inpainting).")


def rhythm_guide_of(settings: GenerateSettings) -> dict | None:
    """The rhythm guide the beats follow, as _beat_layer takes it; None when it's off."""
    if settings.rhythm_guide not in ("dancer", "recording"):
        return None
    return {"kind": settings.rhythm_guide, "recording": settings.guide_recording or "",
            "strength": strength_for(settings.guide_follow)}


def guide_preview(analysis: Analysis, settings: GenerateSettings) -> tuple[Path, str]:
    """The guide for the first section that gets a beat (or fill), as a WAV to listen to, without
    calling Stable Audio. Returns (path, what it covers)."""
    guide = rhythm_guide_of(settings)
    if guide is None:
        raise GuideError("Choose a rhythm guide first.")
    plan = plan_generation(analysis, settings)
    spans = (plan.sections if settings.section_beat else []) + plan.fills
    span = spans[0] if spans else (plan.regions[0] if plan.regions else Section(0.0, analysis.duration))
    period, _ = local_beat_line(analysis.grid, span.start, span.end, analysis.tempo)
    g0 = max(0.0, span.start - BEATS_PER_BAR * period)
    audio = build_guide(analysis, guide["kind"], guide["recording"], g0, max(span.end, g0 + MIN_INPUT_SECONDS))
    path = write_wav(analysis.work_dir / f"guide_preview_{time.strftime('%H%M%S')}.wav", audio)
    return path, f"{fmt_time(g0)}-{fmt_time(span.end)}"


def bar_beat(analysis: Analysis, t: float) -> str:
    """Where `t` falls in the song as bar.beat, the way a DAW counts it ("12.3"; a pickup before
    the first bar line is bar 0). Empty when there's no beat grid."""
    grid = np.asarray(analysis.grid, dtype=float)
    bars = np.asarray(analysis.bars, dtype=float)
    if len(grid) == 0 or len(bars) == 0:
        return ""
    bar = int(np.searchsorted(bars, t + 1e-3, side="right"))  # bar lines at or before t; 0 = pickup
    if bar == 0:
        beats_left = int(np.searchsorted(grid, bars[0] - 1e-3) - np.searchsorted(grid, t + 1e-3, side="right"))
        return f"0.{max(1, BEATS_PER_BAR - beats_left)}"
    start = bars[bar - 1]
    beat = int(np.searchsorted(grid, t + 1e-3, side="right") - np.searchsorted(grid, start - 1e-3))
    return f"{bar}.{min(max(beat, 1), BEATS_PER_BAR)}"


def producer_header(analysis: Analysis) -> str:
    """One line of what a producer checks first: tempo, key, metre, hits, style."""
    a = analysis
    parts = [f"{a.tempo:.0f} BPM"]
    if getattr(a, "key", None):
        parts.append(a.key)
    parts += [f"{BEATS_PER_BAR}/4", f"{len(a.hits)} hits"]
    style = getattr(a, "style", None)
    if style is not None:
        parts.append(f"{style.name} ({'set by producer' if style.chosen else 'auto'})")
    return "### " + " · ".join(parts)


def hits_table(analysis: Analysis) -> list[list]:
    return [
        [bar_beat(analysis, h.time), fmt_time(h.time), round(h.strength, 2), h.body_part,
         "music hits here" if h.covered else "gap", "yes" if h.on_beat else ""]
        for h in analysis.hits
    ]


def _freeze_line(plan: Plan, settings: GenerateSettings) -> str:
    held = [f for f in plan.freezes if f.label != "drop"]
    drops = len(plan.freezes) - len(held)
    line = _held_line(held, plan, settings)
    return line + (f"; and it drops out before {drops} big hit{'s' if drops != 1 else ''}" if drops else "")


def _held_line(held: list[Section], plan: Plan, settings: GenerateSettings) -> str:
    spans = ", ".join(f"{fmt_time(f.start)}-{fmt_time(f.end)}" for f in held)
    if not held:
        return "**Freezes:** none held long enough (1.5 beats) to stop the music for"
    if freeze_cuts(settings, plan.freezes):
        how = "winds down (tape stop)" if settings.freeze_cuts == "tapestop" else "cuts out"
        return f"**Freezes:** {spans}: the music {how} there and comes back when the dancer moves"
    return f"**Freezes:** {spans}: the music plays on (set *When the dancer freezes* to stop it there)"


def summary_markdown(analysis: Analysis, settings: GenerateSettings) -> str:
    settings = intensify(settings)  # what will actually be done at this adventure level
    a = analysis
    hits = a.hits
    gaps = sum(not h.covered for h in hits)
    tempo_note = {"music": "from the song", "dance": "from the dance (no music found)", "default": "default"}[a.tempo_source]
    plan = plan_generation(a, settings)
    lines = [
        f"**Video:** {fmt_time(a.duration)} · dancer tracked in {a.motion.detected_ratio:.0%} of frames",
        f"**Tempo:** {a.tempo:.0f} BPM ({tempo_note})",
        (f"**Hits:** {len(hits)} found, on the song's beat grid: the new track is built on it"
         if new_track(a, settings) else
         f"**Hits:** {len(hits)} found: {len(hits) - gaps} already land on a sound in the music, **{gaps} are gaps** to fill"),
        f"**Style beats** (where the style is danced most clearly, chosen automatically): "
        f"{', '.join(f'{fmt_time(s.start)}-{fmt_time(s.end)}' for s in settings.sections) or 'none in the parts being edited'}",
        f"**Quiet but moving:** {', '.join(f'{fmt_time(q.start)}-{fmt_time(q.end)}' for q in a.quiet) or 'none'}",
        f"**Sound effects:** {len(plan.accents)} of {plan.candidates} candidate moves get one "
        f"(amount: {settings.sfx_amount}); the rest are left to the music",
        _freeze_line(plan, settings),
        f"**Generating with the current settings:** about {plan.api_calls} Stable Audio calls "
        f"(~{plan.api_calls * 8} credits, ${plan.api_calls * 0.08:.2f}; repeats come from the cache for free)",
    ]
    when = refused_before(a.audio_path) if not a.music.silent else None
    if new_track(a, settings):
        lines.insert(0, "**Soundtrack: a new track from the dance.** Stable Audio 3 writes an original track for "
                        f"this routine on your song's tempo ({a.tempo:.0f} BPM) and bar lines, so every hit still lands. "
                        "Your song isn't uploaded and isn't in the result."
                        + (f" (Chosen because Stability refused this song as copyrighted on {when}.)" if when else ""))
    elif settings.inpaint and plan.sections and when:
        lines.insert(0, f"**Warning: inpainting won't work with this song.** {refusal_warning(when)}")
    guess = getattr(a, "style", None)
    if guess is not None:
        why = ", ".join(guess.reasons) if guess.reasons else ""
        detected = getattr(a, "detected_style", None)
        if guess.chosen:
            line = f"**Dance style (chosen by you):** **{guess.name}**. The generated music is styled to match it."
            if detected is not None:
                line += f" The AI detected {detected.name} ({detected.confidence:.0%})."
            lines.insert(1, line)
            guess = None
    if guess is not None and guess.unsure():
        model_top = guess.model[0][0] if guess.model else None
        if model_top and model_top != guess.key and guess.key != "vogue" and model_top in PRESETS:
            other = f"the trained model says **{PRESETS[model_top].name}**"
        else:
            second = guess.runner_up()
            other = f"it's only {guess.confidence:.0%} sure" + (
                f" (next closest: {PRESETS[second[0]].name})" if second else "")
        line = (f"**Dance style: AI unsure, please check.** Best guess **{guess.name}**, but {other}. "
                "If that's wrong, pick the right one in **Dance style**: the music is styled to match it.")
        lines.insert(1, line)
        guess = None
    if guess is not None:
        line = f"**Dance style (detected by AI):** **{guess.name}** · {guess.confidence:.0%} sure"
        if why:
            line += f" ({why})"
        second = guess.runner_up()
        if second and second[1] >= 0.15:
            line += f" · next closest: {PRESETS[second[0]].name} ({second[1]:.0%})"
        line += ". The generated music is styled to match it."
        if guess.model:
            top, p = guess.model[0]
            if guess.key in PRESETS and top == guess.key:
                line += f" Second opinion, the AIST++-trained model: **agrees** ({p:.0%})."
            elif guess.key == "vogue":
                line += (f" Second opinion, the AIST++-trained model: {PRESETS[top].name} ({p:.0%}); "
                         "it was never shown vogue, so it can't name it.")
            else:
                line += f" Second opinion, the AIST++-trained model: {PRESETS[top].name} ({p:.0%})."
        lines.insert(1, line)
    tags, key = getattr(a, "tags", None), getattr(a, "key", None)
    if tags is not None or key:
        heard = tags.summary() if tags is not None else ""
        lines.insert(2, f"**Song (AI listening):** {heard}{' · ' if heard and key else ''}{f'key {key}' if key else ''}")
    elif getattr(a, "listening_error", None):
        lines.insert(2, f"**Song (AI listening):** unavailable ({a.listening_error})")
    lines.append("**Prompts:** written for this video from the song and the moves measured above")
    if not whole_video(a, plan.regions):
        lines.insert(1, f"**Editing only:** {format_sections(plan.regions)} (everything else keeps the original audio)")
    if a.music.silent:
        lines.insert(1, "**No music in this video:** the whole dance will get a generated track.")
    return producer_header(a) + "\n\n" + "\n\n".join(lines)
