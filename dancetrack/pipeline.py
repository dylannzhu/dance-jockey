"""End to end: analyse a dance video, then generate and mix its re-scored soundtrack.

    analysis = analyze("dance.mp4", style_key="vogue")
    result = generate(analysis, GenerateSettings(sections=analysis.suggestions))
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import librosa
import numpy as np

from .accents import AMOUNTS, Accent, select_accents
from .automix import SectionMix, decide_section, mix_table
from .backends import Backend, BackendUnsupported, LedgerEntry, make_backend
from .config import OUTPUT_DIR, SAMPLE_RATE
from .context import build_context, describe_hit, detect_key
from .listening import SongTags, tag_song
from .media import VideoInfo, extract_audio, load_audio, mux_video, probe_video, write_wav
from .mixer import (
    Layer, SfxEvent, attack_time, db_to_gain, one_shot_problem, prepare_one_shot, render_mix, restrict_to_regions,
)
from .mastering import (
    LOUDNESS_TARGETS, MasterInfo, hit_loudness, limit_true_peak, limiter_gain, loudness_lufs, master, match_loudness, polish_generated,
    true_peak_db,
)
from .motion import Hit, MotionAnalysis, compute_motion, extract_landmarks
from .music import (
    MusicAnalysis, align_to_song, analyze_music, beat_grid, choose_tempo, fit_loop_to_tempo, local_beat_line, match_hits,
    quiet_regions,
)
from .sections import Section, fmt_time, format_sections, intersect_sections, subtract_sections, suggest_sections
from .prompt_writer import CLAUDE_MODEL, MAX_SOUNDS, PromptPlan, claude_available, write_prompts
from .stems import STEMS, separate
from .stable_audio import MAX_SECONDS, MIN_INPUT_SECONDS, StableAudioError
from .styles import ROLES, SOUND_WEIGHTS, get_style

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

    @property
    def duration(self) -> float:
        return self.info.duration

    @property
    def hits(self) -> list[Hit]:
        return self.motion.hits


def analyze(
    video_path: str | Path,
    style_key: str = "vogue",
    extra_prompt: str = "",
    sensitivity: float = 0.5,
    progress: Progress | None = None,
) -> Analysis:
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
    analysis = Analysis(
        video_path=video_path,
        info=info,
        work_dir=work_dir,
        audio_path=audio_path,
        motion=motion,
        music=music,
        tempo=tempo,
        tempo_source=tempo_source,
        grid=beat_grid(music, tempo, info.duration, motion.hits),
        quiet=quiet_regions(music, motion),
        suggestions=suggest_sections(motion, get_style(style_key, extra_prompt)),
        tags=tags,
        key=key,
        listening_error=listening_error,
    )
    progress(1.0, "Analysis done")
    return analysis


def resuggest(analysis: Analysis, style_key: str, extra_prompt: str = "") -> list[Section]:
    analysis.suggestions = suggest_sections(analysis.motion, get_style(style_key, extra_prompt))
    return analysis.suggestions


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text)[:40] or "video"


# --------------------------------------------------------------------------- planning


@dataclass
class GenerateSettings:
    style_key: str = "vogue"
    extra_prompt: str = ""
    sections: list[Section] = field(default_factory=list)
    edit_regions: list[Section] = field(default_factory=list)  # only these parts change; empty = whole video
    sfx_mode: str = "gaps"  # gaps | all | sections | off
    sfx_amount: str = "balanced"  # minimal | balanced | busy: how many of the moves get a sound
    sfx_level_db: float = -4.0  # relative to the song's loudness (0 = as loud as the music)
    section_beat: bool = True
    base_level_in_section_db: float = -9.0
    fill_quiet: bool = True
    inpaint: bool = False
    backend: str = "stability"  # stability | offline
    seed: int = 1
    separate_stems: bool = True  # split the song with AI so each part can have its own level
    stem_mode: str = "auto"  # auto (the auto-mixer decides) | manual (stem_levels_db)
    stem_levels_db: dict[str, float] = field(default_factory=lambda: {"vocals": 0.0, "drums": -12.0, "bass": -6.0, "other": -4.0})
    master_target: str | None = "stage"  # key of LOUDNESS_TARGETS, or None to keep the level (peak-safe only)
    prompt_writer: str = "auto"  # auto (Claude when a key is set, else built-in) | builtin


@dataclass
class Plan:
    accents: list[Accent]  # the moves that get a sound effect, and where it lands
    candidates: int  # moves that could have had one
    sound_estimate: int  # distinct sounds likely to be generated (the prompt writer decides)
    sections: list[Section]
    fills: list[Section]  # quiet stretches to fill with a generated beat
    regions: list[Section]  # parts of the video that may change; the rest keeps the original audio
    api_calls: int


def plan_generation(analysis: Analysis, settings: GenerateSettings) -> Plan:
    regions = edit_regions(analysis, settings)
    sections = intersect_sections(settings.sections, regions, min_len=0.5)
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
        hits = [h for h in editable if h.in_section or not h.covered]

    accents = select_accents(hits, analysis.tempo, analysis.grid, settings.sfx_amount)
    kinds = {describe_hit(analysis.motion, a.hit.time, a.hit.body_part, a.hit.strength)["move"] for a in accents}
    sound_estimate = min(MAX_SOUNDS, len(kinds))
    fills: list[Section] = []
    if settings.fill_quiet:
        fills = intersect_sections(subtract_sections(analysis.quiet, sections), regions, min_len=1.5)
        fills = sorted(sorted(fills, key=lambda q: q.length, reverse=True)[:MAX_FILLS], key=lambda q: q.start)
    section_calls = len(sections) if (settings.section_beat or settings.inpaint) else 0
    return Plan(accents, len(hits), sound_estimate, sections, fills, regions, sound_estimate + section_calls + len(fills))


def edit_regions(analysis: Analysis, settings: GenerateSettings) -> list[Section]:
    """The parts of the video the edit may touch (the whole video when none are set)."""
    return list(settings.edit_regions) or [Section(0.0, analysis.duration)]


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


def make_sound(
    backend: Backend, sound_id: str, prompt: str, weight: str, seed: int, ref_lufs: float,
    sr: int = SAMPLE_RATE, say: Callable[[str], None] = _noop,
) -> list[np.ndarray]:
    """Generate one palette sound: checked (and re-rolled once if it would sound bad), trimmed to a
    one-shot, set to its loudness relative to the song, in three pitch variants."""
    cfg = SOUND_WEIGHTS[weight]
    role = cfg["role"]
    raw = backend.sfx(prompt, cfg["duration"], seed, role)
    problem = one_shot_problem(raw, role, sr) if backend.reroll_failed_sounds else None
    if problem:
        retry = backend.sfx(prompt, cfg["duration"], seed + 1009, role)
        if one_shot_problem(retry, role, sr) is None:
            raw = retry
            say(f"The first '{sound_id}' sound was {problem}, so it was generated again; the new one passed the check.")
        else:
            say(f"The '{sound_id}' sound was {problem} on two tries; it's cut short to keep it tidy. Try another seed.")
    shot = prepare_one_shot(_highpass(raw, sr), sr, cfg["max_len"])
    loud = hit_loudness(shot, sr)
    if loud is not None:  # every sound lands at a set loudness relative to the song
        shot = shot * db_to_gain(ref_lufs + cfg["offset_db"] - loud)
    return _variants(shot.astype(np.float32), sr)


def mixdown(
    base: np.ndarray, events: list[SfxEvent], layers: list[Layer], stems: dict[str, np.ndarray] | None,
    regions: list[Section], whole: bool, master_target: str | None, sr: int = SAMPLE_RATE,
    track_db: dict[str, float] | None = None, preview: bool = False,
) -> tuple[np.ndarray, np.ndarray, MasterInfo]:
    """Mix, then master (whole video) or limit and splice into the untouched original (parts only).

    Returns (mix, generated-only bus at the same gain, info). `preview` skips loudness mastering
    (it's slow) and only makes peaks safe, for quick listening in the studio.
    """
    mix, bus = render_mix(base, events, layers, sr, stems=stems, track_db=track_db)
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
    progress = progress or _noop
    notes: list[str] = []

    def say(msg: str) -> None:
        notes.append(msg)
        (log or _noop)(msg)

    style = get_style(settings.style_key, settings.extra_prompt)
    plan = plan_generation(analysis, settings)
    backend = make_backend(settings.backend)
    sr = SAMPLE_RATE
    base = load_audio(analysis.audio_path)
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

    # 1. Prompts written for this video: the song and the dancer's moves, measured, go to Claude
    #    (or the built-in writer), which writes every Stable Audio prompt below.
    progress(gen_start, "Writing prompts for this video")
    context = build_context(analysis, plan, style, settings.extra_prompt, base, sr, stems,
                            getattr(analysis, "tags", None), getattr(analysis, "key", None))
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
        palette[spec.id] = make_sound(backend, spec.id, spec.prompt, spec.weight, settings.seed, ref_lufs, sr, say)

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
        if acc.hit.covered:
            gain -= 2  # the music already accents this one
        events.append(SfxEvent(acc.time - lead, audio, gain, SOUND_WEIGHTS[spec.weight]["role"], spec.id, variant))

    # 3. Style sections: inpaint the song itself, or layer a generated beat on top.
    layers: list[Layer] = []
    mixes: list[SectionMix] = []
    manual = settings.stem_levels_db if settings.stem_mode == "manual" else None
    inpaint_ok = settings.inpaint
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
                say(f"Inpainting skipped ({e}). Layering generated beats instead.")
        if settings.section_beat or settings.inpaint:
            step(f"Generating {style.name} beat for {span}")
            section_lufs = loudness_lufs(base[int(sec.start * sr) : int(sec.end * sr)], sr)
            if section_lufs is None or section_lufs < -45 or analysis.music.silent:
                section_lufs = ref_lufs
            layer = _beat_layer(
                backend, beat_prompt, analysis, sec, settings.seed, sr,
                level_lufs=section_lufs, duck_db=-settings.base_level_in_section_db, label=f"{style.name} beat", say=say,
                song=base,
            )
            carve = False
            if stems is not None:
                decision = decide_section(stems, layer.audio, layer.start, sec.end, sr, layer.label, manual)
                layer.stem_db = {k: d.gain_db for k, d in decision.decisions.items()}
                carve = decision.carve_vocals and layer.stem_db["vocals"] > -6
                mixes.append(decision)
            layer.audio = polish_generated(layer.audio, sr, carve_vocals=carve)
            layer.prompt, layer.span, layer.level_lufs = beat_prompt, (sec.start, sec.end), section_lufs
            layer.meta = {"kind": "beat", "carve": carve}
            layers.append(layer)

    # 4. Quiet stretches where the dancer keeps moving: a neutral groove at the same tempo, so the
    #    style sections still stand out against it.
    for q in plan.fills:
        step(f"Generating fill for {fmt_time(q.start)}-{fmt_time(q.end)}")
        layers.append(
            _beat_layer(
                backend, prompts.fill_prompt, analysis, q, settings.seed, sr,
                level_lufs=ref_lufs - 2, duck_db=0, label="fill", say=say,
            )
        )
        layers[-1].audio = polish_generated(layers[-1].audio, sr)
        layers[-1].prompt, layers[-1].span, layers[-1].level_lufs = prompts.fill_prompt, (q.start, q.end), ref_lufs - 2
        layers[-1].meta = {"kind": "fill", "carve": False}

    progress(0.92, "Mixing and mastering")
    whole = whole_video(analysis, plan.regions)
    mix, bus, info = mixdown(base, events, layers, stems, plan.regions, whole, settings.master_target, sr)

    tag = time.strftime("%H%M%S")
    audio_out = write_wav(analysis.work_dir / f"edited_{tag}.wav", mix, bits=24)
    generated_out = write_wav(analysis.work_dir / f"generated_only_{tag}.wav", bus, bits=24)
    progress(0.96, "Writing video")
    video_out = mux_video(analysis.video_path, audio_out, analysis.work_dir / f"edited_{tag}.mp4", analysis.info)
    progress(1.0, "Done")
    report = _report(backend, plan, events, layers, notes, mixes, info, settings, stems is not None, base, whole, prompts)
    sound_info = {sp.id: {"prompt": sp.prompt, "weight": sp.weight, "used_for": sp.used_for} for sp in sounds}
    seed_ = StudioSeed(analysis, settings, base, stems, events, layers, palette, sound_info, ref_lufs,
                       list(plan.regions), whole, video_out)
    return GenerateResult(video_out, audio_out, report, events, layers, backend.ledger, generated_out, mixes, info, seed_)


def _fit_length(audio: np.ndarray, n: int) -> np.ndarray:
    if len(audio) >= n:
        return audio[:n]
    return np.pad(audio, ((0, n - len(audio)), (0, 0)))


def _highpass(audio: np.ndarray, sr: int, hz: float = 30.0) -> np.ndarray:
    """Remove sub-sonic rumble (inaudible, but it eats a PA's headroom)."""
    from pedalboard import HighpassFilter

    out = HighpassFilter(cutoff_frequency_hz=hz)(np.ascontiguousarray(audio.T, dtype=np.float32), sr)
    return np.ascontiguousarray(out.T, dtype=np.float32)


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
) -> Layer:
    """Generate a beat at the song's tempo, stretch it to match, and lock it onto the beat grid."""
    # The song's exact local tempo and beat phase around this span (from the tracked beats).
    period, grid_phase = local_beat_line(analysis.grid, span.start, span.end, analysis.tempo)
    bpm = 60.0 / period
    gen_len = min(MAX_SECONDS, span.length + 4.0)
    raw = backend.loop(prompt, gen_len, bpm, seed)
    fit = fit_loop_to_tempo(raw, sr, bpm)
    if not fit.matched:
        measured = f"{fit.measured_bpm:.0f}" if fit.measured_bpm else "an unclear"
        say(
            f"The {label} for {fmt_time(span.start)}-{fmt_time(span.end)} came back at {measured} BPM instead of "
            f"{bpm:.0f}, too far to stretch cleanly, so it may drift off the beat. Try another seed."
        )
    loop = fit.audio

    # Line the loop up with the song's own rhythm in this span when there's music to follow;
    # otherwise put its beats on the beat grid (loop beats fall at place + fit.phase + k*period).
    offset = None
    if song is not None:
        offset = align_to_song(loop, song[int(span.start * sr) : int(span.end * sr)], sr, period)
    if offset is None:
        offset = (span.start - (grid_phase - fit.phase)) % period
    loop = loop[int(round(offset * sr)) :]
    place = span.start
    loop = loop[: max(0, int((span.end - place + 0.6) * sr))]
    loop = match_loudness(loop, level_lufs, sr)
    return Layer(start=place, audio=loop, fade_in=0.25, fade_out=0.6, duck_db=duck_db, label=label)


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


def _variants(shot: np.ndarray, sr: int) -> list[np.ndarray]:
    """The same one-shot at -0.5 / 0 / +0.5 semitones so repeated hits don't sound robotic."""
    variants = [shot]
    if len(shot) < 1024:
        return variants
    for semitones in (-0.5, 0.5):
        target = int(round(sr / 2 ** (semitones / 12)))
        variants.append(librosa.resample(np.ascontiguousarray(shot.T), orig_sr=sr, target_sr=target).T.astype(np.float32))
    return variants


def _report(
    backend: Backend, plan: Plan, events: list[SfxEvent], layers: list[Layer], notes: list[str],
    mixes: list[SectionMix] | None = None, info: MasterInfo | None = None, settings: GenerateSettings | None = None,
    separated: bool = False, base: np.ndarray | None = None, whole: bool = True, prompts: PromptPlan | None = None,
) -> str:
    by_role = {r: sum(e.role == r for e in events) for r in ROLES}
    role_text = ", ".join(f"{n} {r}" for r, n in by_role.items() if n) or "none"
    new_calls = [e for e in backend.ledger if not e.cached]
    lines = [
        "### Result",
        f"- **Sound source:** {backend.name}",
        f"- **Edited parts:** {format_sections(plan.regions)}",
        f"- **Sound effects:** {len(events)} ({role_text}) on the strongest of {plan.candidates} candidate moves"
        + (f", amount *{settings.sfx_amount}*" if settings else "")
        + (f"; {sum(a.snapped for a in plan.accents)} nudged onto the beat" if any(a.snapped for a in plan.accents) else ""),
        f"- **Layers:** {', '.join(l.label for l in layers) or 'none'}",
    ]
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


def hits_table(analysis: Analysis) -> list[list]:
    return [
        [fmt_time(h.time), round(h.strength, 2), h.body_part, "music hits here" if h.covered else "gap", "yes" if h.on_beat else ""]
        for h in analysis.hits
    ]


def summary_markdown(analysis: Analysis, settings: GenerateSettings) -> str:
    a = analysis
    hits = a.hits
    gaps = sum(not h.covered for h in hits)
    tempo_note = {"music": "from the song", "dance": "from the dance (no music found)", "default": "default"}[a.tempo_source]
    plan = plan_generation(a, settings)
    lines = [
        f"**Video:** {fmt_time(a.duration)} · dancer tracked in {a.motion.detected_ratio:.0%} of frames",
        f"**Tempo:** {a.tempo:.0f} BPM ({tempo_note})",
        f"**Hits:** {len(hits)} found: {len(hits) - gaps} already land on a sound in the music, **{gaps} are gaps** to fill",
        f"**Suggested style sections:** {', '.join(f'{fmt_time(s.start)}-{fmt_time(s.end)}' for s in a.suggestions) or 'none (type your own below)'}",
        f"**Quiet but moving:** {', '.join(f'{fmt_time(q.start)}-{fmt_time(q.end)}' for q in a.quiet) or 'none'}",
        f"**Sound effects:** {len(plan.accents)} of {plan.candidates} candidate moves get one "
        f"(amount: {settings.sfx_amount}); the rest are left to the music",
        f"**Generating with the current settings:** about {plan.api_calls} Stable Audio calls "
        f"(~{plan.api_calls * 8} credits, ${plan.api_calls * 0.08:.2f}; repeats come from the cache for free)",
    ]
    tags, key = getattr(a, "tags", None), getattr(a, "key", None)
    if tags is not None or key:
        heard = tags.summary() if tags is not None else ""
        lines.insert(2, f"**Song (AI listening):** {heard}{' · ' if heard and key else ''}{f'key {key}' if key else ''}")
    elif getattr(a, "listening_error", None):
        lines.insert(2, f"**Song (AI listening):** unavailable ({a.listening_error})")
    if settings.prompt_writer == "builtin":
        writer = "the built-in writer"
    elif claude_available():
        writer = f"Claude ({CLAUDE_MODEL}), from the song and the moves measured above"
    else:
        writer = "the built-in writer (add ANTHROPIC_API_KEY to .env to have Claude write them)"
    lines.append(f"**Prompts:** written for this video by {writer}")
    if not whole_video(a, plan.regions):
        lines.insert(1, f"**Editing only:** {format_sections(plan.regions)} (everything else keeps the original audio)")
    if a.music.silent:
        lines.insert(1, "**No music in this video:** the whole dance will get a generated track.")
    return "\n\n".join(lines)
