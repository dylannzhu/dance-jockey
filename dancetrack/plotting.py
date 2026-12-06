"""Timeline figure: music on top, dance movement and hits below, sections shaded."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from .mixer import SfxEvent
from .sections import Section, intersect_sections
from .theme import INK, SAND, SLATE, TAUPE

C_GAP = "#F5A524"  # hit with no sound on it yet
C_COVERED = "#34D399"  # hit the music already accents
C_SECTION = "#9B6BFF"
C_QUIET = "#4D9FFF"
C_SFX = "#F0479A"
C_FREEZE = "#7FE3F0"  # a held freeze
C_LINE = SAND


def timeline_figure(
    analysis,
    sections: list[Section] | None = None,
    events: list[SfxEvent] | None = None,
    edit_regions: list[Section] | None = None,
    freezes: list[Section] | None = None,
    freeze_cuts: bool = False,
) -> Figure:
    a = analysis
    sections = a.suggestions if sections is None else sections
    if edit_regions:
        sections = intersect_sections(sections, edit_regions, min_len=0.5)
    fig = Figure(figsize=(11, 4.4), dpi=100, layout="constrained", facecolor=SLATE)
    ax_music, ax_dance = fig.subplots(2, 1, sharex=True, height_ratios=[1, 1.4])

    if a.music.silent:
        ax_music.text(0.5, 0.5, "No music in this video", transform=ax_music.transAxes, ha="center", va="center", color=C_LINE)
    else:
        ax_music.fill_between(a.music.env_times, a.music.env, color="#5E5480", linewidth=0)
        ax_music.vlines(a.music.beats, 0, 1, color=C_LINE, linewidth=0.5, alpha=0.35)
    ax_music.set_ylim(0, 1.05)
    ax_music.set_yticks([])
    ax_music.set_ylabel("Music")

    speed = a.motion.speed / (np.percentile(a.motion.speed, 99) + 1e-9)
    ax_dance.plot(a.motion.times, speed, color=C_LINE, linewidth=0.8)
    if a.hits:
        t = np.array([h.time for h in a.hits])
        y = np.interp(t, a.motion.times, speed)
        colors = [C_COVERED if h.covered else C_GAP for h in a.hits]
        sizes = [12 + 60 * h.strength for h in a.hits]
        ax_dance.scatter(t, y, s=sizes, c=colors, zorder=3, edgecolors="white", linewidths=0.5)
    top = max(1.1, float(speed.max()) * 1.05 if speed.size else 1.1)
    if events:
        ax_dance.scatter([e.time for e in events], np.full(len(events), top), marker="v", s=22, color=C_SFX, zorder=4)
    ax_dance.set_ylim(0, top * 1.08)
    ax_dance.set_yticks([])
    ax_dance.set_ylabel("Dance")
    ax_dance.set_xlabel("Time (s)")
    ax_dance.set_xlim(0, a.duration)

    for q in a.quiet:
        for ax in (ax_music, ax_dance):
            ax.axvspan(q.start, q.end, color=C_QUIET, alpha=0.12, linewidth=0)
    for s in sections:
        for ax in (ax_music, ax_dance):
            ax.axvspan(s.start, s.end, color=C_SECTION, alpha=0.18, linewidth=0)

    for f in freezes or []:
        if freeze_cuts:  # the music stops here: show it gone
            ax_music.axvspan(f.start, f.end, color=SLATE, alpha=0.9, linewidth=0, zorder=2)
        for ax in (ax_music, ax_dance):
            ax.axvspan(f.start, f.end, facecolor="none", edgecolor=C_FREEZE, hatch="///", linewidth=0, zorder=2)

    locked = _outside(edit_regions or [], a.duration)
    for start, end in locked:
        for ax in (ax_music, ax_dance):
            ax.axvspan(start, end, color=INK, alpha=0.7, linewidth=0, zorder=5)

    legend = [
        Line2D([], [], marker="o", linestyle="", color=C_GAP, label="Hit: gap"),
        Line2D([], [], marker="o", linestyle="", color=C_COVERED, label="Hit: music already accents it"),
        Patch(color=C_SECTION, alpha=0.35, label="Style section"),
        Patch(color=C_QUIET, alpha=0.3, label="Quiet but moving"),
    ]
    if freezes:
        legend.append(Patch(facecolor="none", edgecolor=C_FREEZE, hatch="///",
                            label="Freeze: music cuts" if freeze_cuts else "Freeze"))
    if locked:
        legend.append(Patch(color=INK, alpha=0.9, label="Not edited"))
    if events:
        legend.append(Line2D([], [], marker="v", linestyle="", color=C_SFX, label="SFX placed"))
    leg = fig.legend(handles=legend, loc="outside lower center", fontsize=8, ncols=len(legend), frameon=False)
    for text in leg.get_texts():
        text.set_color(SAND)
    for ax in (ax_music, ax_dance):
        ax.set_facecolor(SLATE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(TAUPE)
        ax.tick_params(colors=SAND)
        ax.xaxis.label.set_color(SAND)
        ax.yaxis.label.set_color(SAND)
    return fig


def _outside(regions: list[Section], duration: float) -> list[tuple[float, float]]:
    """Time ranges not covered by `regions` (none when no regions are set)."""
    if not regions:
        return []
    gaps, t = [], 0.0
    for r in sorted(regions, key=lambda r: r.start):
        if r.start > t:
            gaps.append((t, r.start))
        t = max(t, r.end)
    if t < duration:
        gaps.append((t, duration))
    return gaps
