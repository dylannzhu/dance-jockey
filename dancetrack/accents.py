"""Choosing which moves get a sound effect: restraint, the way a music editor would do it.

A dancer's body produces a "hit" every few hundred milliseconds; putting a sound on all of them
turns into noise. A sound effect works when it lands on the moments an audience would point at:
the biggest stops and poses, with room around them, and in time with the music. So:

- Only the strongest moves qualify (the threshold depends on the chosen amount).
- Hits are picked strongest first, and nothing else is allowed within a minimum gap of a
  picked one (counted in beats, so it scales with the tempo).
- Inside style sections the generated beat already carries the rhythm, so the bar is higher
  and the gap wider there: only the real peaks get punctuated.
- A hit within a few tens of milliseconds of the beat is nudged onto it, so the sound locks
  into the groove instead of flamming against it. Deliberately off-beat hits stay put.
- The big "impact" sound is saved for the very strongest moments; the rest get the lighter one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .motion import Hit

# name -> (min strength, min gap in beats, extra strength needed inside sections, gap in sections)
AMOUNTS: dict[str, tuple[float, float, float, float]] = {
    "minimal": (0.8, 4.0, 0.1, 8.0),
    "balanced": (0.6, 2.0, 0.15, 4.0),
    "busy": (0.4, 1.0, 0.1, 2.0),
}
# How far a sound may be nudged onto the beat. Viewers notice sound arriving *before* the move
# sooner than sound arriving just after it, so the window is lopsided.
SNAP_EARLIER = 0.035
SNAP_LATER = 0.06
IMPACT_STRENGTH = 0.85
IMPACT_GAP_BEATS = 8.0  # big hits need space to land: at most one every two bars


@dataclass
class Accent:
    hit: Hit
    time: float  # where the sound lands (the hit time, possibly snapped onto the beat)
    role: str  # impact | accent | tick
    snapped: bool


def select_accents(
    candidates: list[Hit], tempo: float, grid: np.ndarray, amount: str = "balanced"
) -> list[Accent]:
    min_strength, gap_beats, section_bonus, section_gap_beats = AMOUNTS.get(amount, AMOUNTS["balanced"])
    period = 60.0 / max(tempo, 1.0)
    chosen: list[Hit] = []
    for h in sorted(candidates, key=lambda h: h.strength, reverse=True):
        need = min_strength + (section_bonus if h.in_section else 0.0)
        if h.strength < need:
            continue
        gap = (section_gap_beats if h.in_section else gap_beats) * period
        if all(abs(h.time - c.time) >= gap for c in chosen):
            chosen.append(h)
    chosen.sort(key=lambda h: h.time)

    accents: list[Accent] = []
    last_impact = -np.inf
    for h in chosen:
        t, snapped = _snap(h.time, grid, period)
        if h.strength >= IMPACT_STRENGTH and t - last_impact >= IMPACT_GAP_BEATS * period:
            role, last_impact = "impact", t
        elif amount == "busy" and h.strength < 0.5:
            role = "tick"
        else:
            role = "accent"
        accents.append(Accent(h, t, role, snapped))
    return accents


def _snap(t: float, grid: np.ndarray, period: float) -> tuple[float, bool]:
    """Move `t` onto the nearest beat or half-beat if it's within the snap window."""
    if grid is None or len(grid) == 0:
        return t, False
    i = int(np.searchsorted(grid, t))
    near = [grid[j] for j in (i - 1, i) if 0 <= j < len(grid)]
    halves = [b + period / 2 for b in near]
    best = min(near + halves, key=lambda b: abs(b - t))
    if -SNAP_EARLIER <= best - t <= SNAP_LATER:
        return float(best), abs(best - t) > 1e-4
    return t, False
