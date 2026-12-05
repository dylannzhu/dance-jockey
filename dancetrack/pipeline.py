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

from .backends import Backend, BackendUnsupported, LedgerEntry, make_backend
from .config import OUTPUT_DIR, SAMPLE_RATE
from .media import VideoInfo, extract_audio, load_audio, mux_video, probe_video, write_wav
from .mixer import Layer, SfxEvent, db_to_gain, match_level, prepare_one_shot, render_mix, rms
from .motion import Hit, MotionAnalysis, compute_motion, extract_landmarks
from .music import MusicAnalysis, analyze_music, beat_grid, choose_tempo, fit_loop_to_tempo, match_hits, quiet_regions
from .sections import Section, fmt_time, suggest_sections
from .stable_audio import MAX_SECONDS, MIN_INPUT_SECONDS, StableAudioError
from .styles import ROLE_DURATIONS, ROLES, Style, get_style, prompt_extra, role_for_strength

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

    progress(0.95, "Finding hits")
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
        grid=beat_grid(music, tempo, info.duration),
        quiet=quiet_regions(music, motion),
        suggestions=suggest_sections(motion, get_style(style_key, extra_prompt)),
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
    sfx_mode: str = "gaps"  # gaps | all | sections | off
    sfx_level_db: float = -3.0
    section_beat: bool = True
    base_level_in_section_db: float = -9.0
    fill_quiet: bool = True
    inpaint: bool = False
    backend: str = "stability"  # stability | offline
    seed: int = 1


@dataclass
class Plan:
    hits: list[Hit]  # hits that will get a sound effect
    roles: list[str]  # SFX palette to generate
    sections: list[Section]
    fills: list[Section]  # quiet stretches to fill with a generated beat
    api_calls: int


def plan_generation(analysis: Analysis, settings: GenerateSettings) -> Plan:
    for h in analysis.hits:
        h.in_section = any(sec.contains(h.time) for sec in settings.sections)

    mode = settings.sfx_mode
    if mode == "off":
        hits = []
    elif mode == "sections":
        hits = [h for h in analysis.hits if h.in_section]
    elif mode == "all":
        hits = list(analysis.hits)
    else:  # gaps: hits the music doesn't already accent, plus every hit inside a style section
        hits = [h for h in analysis.hits if h.in_section or not h.covered]

    roles = sorted({role_for_strength(h.strength) for h in hits}, key=ROLES.index)
    fills: list[Section] = []
    if settings.fill_quiet:
        fills = [q for q in analysis.quiet if not any(q.overlaps(s) for s in settings.sections)]
        fills = sorted(sorted(fills, key=lambda q: q.length, reverse=True)[:MAX_FILLS], key=lambda q: q.start)
    section_calls = len(settings.sections) if (settings.section_beat or settings.inpaint) else 0
    return Plan(hits, roles, list(settings.sections), fills, len(roles) + section_calls + len(fills))


# --------------------------------------------------------------------------- generation


@dataclass
class GenerateResult:
    video_path: Path
    audio_path: Path
    report: str
    events: list[SfxEvent]
    layers: list[Layer]
    ledger: list[LedgerEntry]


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
    extra = prompt_extra(style, settings.extra_prompt)
    plan = plan_generation(analysis, settings)
    backend = make_backend(settings.backend)
    sr = SAMPLE_RATE
    base = load_audio(analysis.audio_path)
    song_level = _active_rms(base, sr)

    total = max(1, plan.api_calls)
    done = 0

    def step(desc: str) -> None:
        nonlocal done
        progress(min(0.9, 0.9 * done / total), desc)
        done += 1

    # 1. SFX palette: one generation per role, reused (with small pitch variations) on every hit.
    palette: dict[str, list[np.ndarray]] = {}
    for role in plan.roles:
        step(f"Generating {role} sound")
        raw = backend.sfx(style.sfx_prompt(role, extra), ROLE_DURATIONS[role], settings.seed, role)
        palette[role] = _variants(prepare_one_shot(raw, sr, ROLE_DURATIONS[role]), sr)

    rng = np.random.default_rng(settings.seed)
    used = {role: 0 for role in palette}
    events = []
    for h in plan.hits:
        role = role_for_strength(h.strength)
        variants = palette[role]
        audio = variants[used[role] % len(variants)]
        used[role] += 1
        gain = settings.sfx_level_db + 20 * np.log10(0.35 + 0.65 * h.strength) + rng.uniform(-1, 1)
        if not h.in_section:
            gain -= 4  # subtler outside the style sections
        if h.covered:
            gain -= 3  # the music already accents this one
        events.append(SfxEvent(h.time, audio, gain, role))

    # 2. Style sections: inpaint the song itself, or layer a generated beat on top.
    layers: list[Layer] = []
    inpaint_ok = settings.inpaint
    for sec in plan.sections:
        span = f"{fmt_time(sec.start)}-{fmt_time(sec.end)}"
        if inpaint_ok:
            step(f"Inpainting {span}")
            try:
                layers.append(_inpaint_layer(backend, style, extra, analysis, sec, base, settings.seed, sr))
                continue
            except (StableAudioError, BackendUnsupported) as e:
                inpaint_ok = False
                say(f"Inpainting skipped ({e}). Layering generated beats instead.")
        if settings.section_beat or settings.inpaint:
            step(f"Generating {style.name} beat for {span}")
            section_level = rms(base[int(sec.start * sr) : int(sec.end * sr)]) or song_level
            layers.append(
                _beat_layer(
                    backend, style, extra, analysis, sec, settings.seed, sr,
                    level=section_level, duck_db=-settings.base_level_in_section_db, label=f"{style.name} beat",
                )
            )

    # 3. Quiet stretches where the dancer keeps moving: give them a generated beat.
    for q in plan.fills:
        step(f"Generating fill for {fmt_time(q.start)}-{fmt_time(q.end)}")
        layers.append(
            _beat_layer(backend, style, extra, analysis, q, settings.seed, sr, level=song_level, duck_db=0, label="fill")
        )

    progress(0.92, "Mixing")
    mix = render_mix(base, events, layers, sr)
    tag = time.strftime("%H%M%S")
    audio_out = write_wav(analysis.work_dir / f"edited_{tag}.wav", mix)
    progress(0.96, "Writing video")
    video_out = mux_video(analysis.video_path, audio_out, analysis.work_dir / f"edited_{tag}.mp4", analysis.info)
    progress(1.0, "Done")
    report = _report(backend, plan, events, layers, notes)
    return GenerateResult(video_out, audio_out, report, events, layers, backend.ledger)


def _beat_layer(
    backend: Backend,
    style: Style,
    extra: str,
    analysis: Analysis,
    span: Section,
    seed: int,
    sr: int,
    level: float,
    duck_db: float,
    label: str,
) -> Layer:
    """Generate a beat at the song's tempo and lock its first beat onto the song's beat grid."""
    gen_len = min(MAX_SECONDS, span.length + 4.0)
    loop = backend.loop(style.beat_prompt(analysis.tempo, extra), gen_len, analysis.tempo, seed)
    loop, first_beat = fit_loop_to_tempo(loop, sr, analysis.tempo)

    grid = analysis.grid[analysis.grid >= span.start - 0.05]
    anchor = float(grid[0]) if len(grid) else span.start
    place = anchor - first_beat
    if place < span.start:  # trim the lead-in so the layer starts with the section
        loop = loop[int((span.start - place) * sr) :]
        place = span.start
    loop = loop[: max(0, int((span.end - place + 0.6) * sr))]
    loop = match_level(loop, level * db_to_gain(-2))
    return Layer(start=place, audio=loop, fade_in=0.25, fade_out=0.6, duck_db=duck_db, label=label)


def _inpaint_layer(
    backend: Backend, style: Style, extra: str, analysis: Analysis, sec: Section, base: np.ndarray, seed: int, sr: int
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
    out = backend.inpaint(src, style.beat_prompt(analysis.tempo, extra), mask_start, mask_end, seed)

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


def _active_rms(audio: np.ndarray, sr: int) -> float:
    """Loudness of the non-silent parts of the song (fallback -20 dBFS for silent videos)."""
    frame = int(0.05 * sr)
    n = len(audio) // frame
    if n == 0:
        return db_to_gain(-20)
    frames = np.sqrt(np.mean(np.square(audio[: n * frame].reshape(n, frame, -1)), axis=(1, 2)))
    active = frames[frames > db_to_gain(-50)]
    return float(np.sqrt(np.mean(np.square(active)))) if active.size else db_to_gain(-20)


def _report(backend: Backend, plan: Plan, events: list[SfxEvent], layers: list[Layer], notes: list[str]) -> str:
    by_role = {r: sum(e.role == r for e in events) for r in ROLES}
    role_text = ", ".join(f"{n} {r}" for r, n in by_role.items() if n) or "none"
    new_calls = [e for e in backend.ledger if not e.cached]
    lines = [
        "### Result",
        f"- **Sound source:** {backend.name}",
        f"- **SFX placed:** {len(events)} ({role_text})",
        f"- **Layers:** {', '.join(l.label for l in layers) or 'none'}",
    ]
    if backend.credits_used or any(e.cached for e in backend.ledger):
        cached = sum(e.cached for e in backend.ledger)
        lines.append(
            f"- **Stable Audio:** {len(new_calls)} new generations, {backend.credits_used} credits "
            f"(${backend.credits_used / 100:.2f}); {cached} reused from cache"
        )
    if backend.ledger:
        lines += ["", "| Generated | Prompt | Length | Source |", "|---|---|---|---|"]
        for e in backend.ledger:
            prompt = e.prompt.replace("|", "/")
            lines.append(f"| {e.kind} | {prompt[:110]}{'…' if len(prompt) > 110 else ''} | {e.seconds:.1f}s | {'cache' if e.cached else 'new'} |")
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
        f"**Generating with the current settings:** about {plan.api_calls} Stable Audio calls "
        f"(~{plan.api_calls * 8} credits, ${plan.api_calls * 0.08:.2f}; repeats come from the cache for free)",
    ]
    if a.music.silent:
        lines.insert(1, "**No music in this video:** the whole dance will get a generated track.")
    return "\n\n".join(lines)
