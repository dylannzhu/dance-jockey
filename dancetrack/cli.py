"""Command-line runner, handy for testing without the UI.

    python -m dancetrack.cli dance.mp4 --offline              # the dance style is detected
    python -m dancetrack.cli dance.mp4 --sections "0:42-1:05"
    python -m dancetrack.cli dance.mp4 --only "0:30-1:20" --style breaking   # override the detection
"""

from __future__ import annotations

import argparse
import sys

from .pipeline import GenerateSettings, analyze, generate, summary_markdown
from .plotting import timeline_figure
from .sections import format_sections, intersect_sections, parse_sections
from .styles import PRESETS


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Re-score a dance video with Stable Audio 3.")
    p.add_argument("video")
    p.add_argument("--style", default="auto", choices=["auto", *PRESETS], help="auto: detect it from the dance")
    p.add_argument("--prompt", default="", help="music notes added to every prompt, e.g. 'dark, cinematic'")
    p.add_argument("--sections", default=None, help='e.g. "0:42-1:05, 1:30-1:45" (default: auto-detect)')
    p.add_argument("--only", default=None, help='edit only these parts, e.g. "0:30-1:20"; the rest stays original')
    p.add_argument("--sfx", default="gaps", choices=["gaps", "all", "sections", "off"])
    p.add_argument("--amount", default="balanced", choices=["minimal", "balanced", "busy"], help="how many moves get a sound")
    p.add_argument("--sensitivity", type=float, default=0.5)
    p.add_argument("--no-beat", action="store_true", help="don't generate section beats")
    p.add_argument("--no-fill", action="store_true", help="don't fill quiet parts")
    p.add_argument("--inpaint", action="store_true", help="restyle sections by inpainting (royalty-free tracks)")
    p.add_argument("--offline", action="store_true", help="use synthesised demo sounds instead of the API")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-stems", action="store_true", help="don't split the song with AI; duck it as a whole")
    p.add_argument("--stems", default=None, metavar="V,D,B,O",
                   help="manual stem levels in dB for vocals,drums,bass,other (default: the auto-mixer decides)")
    p.add_argument("--master", default="stage", choices=["stage", "loud", "reference", "off"])
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args(argv)

    def progress(f: float, desc: str) -> None:
        print(f"\r[{f:4.0%}] {desc:<40}", end="", file=sys.stderr, flush=True)

    analysis = analyze(args.video, args.prompt, args.sensitivity, progress=progress,
                       style_key=None if args.style == "auto" else args.style)
    print(file=sys.stderr)
    only = parse_sections(args.only, analysis.duration) if args.only else []
    sections = parse_sections(args.sections, analysis.duration) if args.sections else analysis.suggestions
    if only:
        sections = intersect_sections(sections, only, min_len=0.5)
    settings = GenerateSettings(
        style_key=analysis.style_key,
        extra_prompt=args.prompt,
        sections=sections,
        edit_regions=only,
        sfx_mode=args.sfx,
        sfx_amount=args.amount,
        section_beat=not args.no_beat,
        fill_quiet=not args.no_fill,
        inpaint=args.inpaint,
        backend="offline" if args.offline else "stability",
        seed=args.seed,
        separate_stems=not args.no_stems,
        stem_mode="manual" if args.stems else "auto",
        master_target=None if args.master == "off" else args.master,
    )
    if args.stems:
        values = [float(v) for v in args.stems.split(",")]
        settings.stem_levels_db = dict(zip(("vocals", "drums", "bass", "other"), values))
    print(summary_markdown(analysis, settings).replace("**", ""))
    print(f"Sections: {format_sections(sections) or 'none'}")
    timeline_figure(analysis, sections, edit_regions=only).savefig(analysis.work_dir / "timeline.png")
    if args.analyze_only:
        print(f"Timeline: {analysis.work_dir / 'timeline.png'}")
        return 0

    result = generate(analysis, settings, progress=progress, log=lambda m: print(f"\n{m}", file=sys.stderr))
    print(file=sys.stderr)
    timeline_figure(analysis, sections, result.events, edit_regions=only).savefig(analysis.work_dir / "timeline.png")
    print(result.report.replace("**", ""))
    print(f"\nVideo: {result.video_path}\nAudio: {result.audio_path}\nGenerated only: {result.generated_path}\nTimeline: {analysis.work_dir / 'timeline.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
