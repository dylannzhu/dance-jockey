"""Command-line runner, handy for testing without the UI.

    python -m dancetrack.cli dance.mp4 --style vogue --offline
    python -m dancetrack.cli dance.mp4 --style vogue --sections "0:42-1:05"
"""

from __future__ import annotations

import argparse
import sys

from .pipeline import GenerateSettings, analyze, generate, summary_markdown
from .plotting import timeline_figure
from .sections import format_sections, parse_sections
from .styles import CUSTOM_KEY, PRESETS


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Re-score a dance video with Stable Audio 3.")
    p.add_argument("video")
    p.add_argument("--style", default="vogue", choices=[*PRESETS, CUSTOM_KEY])
    p.add_argument("--prompt", default="", help="extra style prompt (the whole style for --style custom)")
    p.add_argument("--sections", default=None, help='e.g. "0:42-1:05, 1:30-1:45" (default: auto-detect)')
    p.add_argument("--sfx", default="gaps", choices=["gaps", "all", "sections", "off"])
    p.add_argument("--sensitivity", type=float, default=0.5)
    p.add_argument("--no-beat", action="store_true", help="don't generate section beats")
    p.add_argument("--no-fill", action="store_true", help="don't fill quiet parts")
    p.add_argument("--inpaint", action="store_true", help="restyle sections by inpainting (royalty-free tracks)")
    p.add_argument("--offline", action="store_true", help="use synthesised demo sounds instead of the API")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args(argv)

    def progress(f: float, desc: str) -> None:
        print(f"\r[{f:4.0%}] {desc:<40}", end="", file=sys.stderr, flush=True)

    analysis = analyze(args.video, args.style, args.prompt, args.sensitivity, progress=progress)
    print(file=sys.stderr)
    sections = parse_sections(args.sections, analysis.duration) if args.sections else analysis.suggestions
    settings = GenerateSettings(
        style_key=args.style,
        extra_prompt=args.prompt,
        sections=sections,
        sfx_mode=args.sfx,
        section_beat=not args.no_beat,
        fill_quiet=not args.no_fill,
        inpaint=args.inpaint,
        backend="offline" if args.offline else "stability",
        seed=args.seed,
    )
    print(summary_markdown(analysis, settings).replace("**", ""))
    print(f"Sections: {format_sections(sections) or 'none'}")
    timeline_figure(analysis, sections).savefig(analysis.work_dir / "timeline.png")
    if args.analyze_only:
        print(f"Timeline: {analysis.work_dir / 'timeline.png'}")
        return 0

    result = generate(analysis, settings, progress=progress, log=lambda m: print(f"\n{m}", file=sys.stderr))
    print(file=sys.stderr)
    timeline_figure(analysis, sections, result.events).savefig(analysis.work_dir / "timeline.png")
    print(result.report.replace("**", ""))
    print(f"\nVideo: {result.video_path}\nAudio: {result.audio_path}\nTimeline: {analysis.work_dir / 'timeline.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
