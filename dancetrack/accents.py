"""Choosing which moves get a sound effect: restraint, the way a music editor would do it.

A dancer's body produces a "hit" every few hundred milliseconds; putting a sound on all of them
turns into noise. A sound effect works when it lands on the moments an audience would point at:
the biggest stops and poses, with room around them, and in time with the music. So:

- Only the strongest moves qualify (the threshold depends on the chosen amount).
- Hits are picked strongest first, and nothing else is allowed within a minimum gap of a
  picked one (counted in beats, so it scales with the tempo).
- Inside style sections the generated beat already carries the rhythm, so the bar is higher
  and the gap wider there: only the real peaks get punctuated.
- Every sound is quantized onto the music (beat, half-beat or sixteenth, a few tens of ms at most),
  so it locks into the groove instead of flamming against it. Off-beat hits stay off-beat, on the
  sixteenth they were nearest.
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
    "max": (0.3, 0.5, 0.05, 1.0),  # Experimental: most moves, as close as every half-beat; the weak ones as ticks
}
# How far a sound may be nudged onto the music's grid. Viewers notice sound arriving *before* the move
# sooner than sound arriving just after it, so the window is lopsided.
SNAP_EARLIER = 0.035
SNAP_LATER = 0.075
# The grid a sound can land on: beats, half-beats, then sixteenths, like a DAW's quantize. A stronger
# position wins over a weaker one this much closer (s), so a hit near the beat goes on the beat.
SNAP_LEVELS = ((1.0, 0.0), (0.5, 0.015), (0.25, 0.03))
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
        elif amount in ("busy", "max") and h.strength < 0.5:
            role = "tick"
        else:
            role = "accent"
        accents.append(Accent(h, t, role, snapped))
    return accents


def _snap(t: float, grid: np.ndarray, period: float) -> tuple[float, bool]:
    """Quantize `t` onto the music: the nearest beat, half-beat or sixteenth within the snap window
    (stronger positions preferred), so a sound lands in the groove. Measured on two real videos,
    only 44% of the dancer's hits were within 40 ms of a beat or half-beat (chance: ~36%), so a
    beat-only snap left most sounds 50-120 ms off the music. Video frames are 33 ms apart and a
    hit's moment isn't exact anyway; a sixteenth at 140 BPM is 107 ms. Unchanged if no grid point
    is in the window (slow tempos)."""
    if grid is None or len(grid) == 0:
        return t, False
    i = int(np.searchsorted(grid, t))
    # each nearby beat with its own length (to the next tracked beat): a song's beats aren't evenly spaced
    near = [(grid[j], (grid[j + 1] - grid[j]) if j + 1 < len(grid) else period)
            for j in (i - 2, i - 1, i) if 0 <= j < len(grid)]
    best, cost = t, np.inf
    for step, penalty in SNAP_LEVELS:
        for b, length in near:
            if not 0.5 * period < length < 1.5 * period:  # a gap in the tracked beats: use the tempo
                length = period
            for k in np.arange(0.0, 1.0, step):
                p = b + k * length
                d = p - t
                if -SNAP_EARLIER <= d <= SNAP_LATER and abs(d) + penalty < cost:
                    best, cost = float(p), abs(d) + penalty
    return best, bool(cost < np.inf and abs(best - t) > 1e-4)
