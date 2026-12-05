"""Command-line runner, handy for testing without the UI.

    python -m dancetrack.cli dance.mp4 --style vogue --offline
    python -m dancetrack.cli dance.mp4 --style vogue --sections "0:42-1:05"
    python -m dancetrack.cli dance.mp4 --style vogue --only "0:30-1:20"
"""

from __future__ import annotations

import argparse
import sys

from .pipeline import GenerateSettings, analyze, generate, summary_markdown
from .plotting import timeline_figure
from .sections import format_sections, intersect_sections, parse_sections
from .styles import CUSTOM_KEY, PRESETS


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Re-score a dance video with Stable Audio 3.")
    p.add_argument("video")
    p.add_argument("--style", default="vogue", choices=[*PRESETS, CUSTOM_KEY])
    p.add_argument("--prompt", default="", help="extra style prompt (the whole style for --style custom)")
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
    p.add_argument("--builtin-prompts", action="store_true", help="don't ask Claude to write the prompts")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args(argv)

    def progress(f: float, desc: str) -> None:
        print(f"\r[{f:4.0%}] {desc:<40}", end="", file=sys.stderr, flush=True)

    analysis = analyze(args.video, args.style, args.prompt, args.sensitivity, progress=progress)
    print(file=sys.stderr)
    only = parse_sections(args.only, analysis.duration) if args.only else []
    sections = parse_sections(args.sections, analysis.duration) if args.sections else analysis.suggestions
    if only:
        sections = intersect_sections(sections, only, min_len=0.5)
    settings = GenerateSettings(
        style_key=args.style,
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
        prompt_writer="builtin" if args.builtin_prompts else "auto",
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
