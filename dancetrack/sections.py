"""Time ranges in the video: parsing/formatting, and auto-suggesting style sections."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .motion import MotionAnalysis, window_features
from .styles import Style


@dataclass
class Section:
    start: float
    end: float
    label: str = ""
    score: float | None = None

    @property
    def length(self) -> float:
        return self.end - self.start

    def contains(self, t: float) -> bool:
        return self.start <= t <= self.end

    def overlaps(self, other: "Section") -> bool:
        return self.start < other.end and other.start < self.end


def fmt_time(t: float) -> str:
    m = int(t // 60)
    return f"{m}:{t - 60 * m:04.1f}"


def parse_time(text: str) -> float:
    total = 0.0
    for part in text.strip().split(":"):
        total = total * 60 + float(part)
    return total


_RANGE = re.compile(r"^\s*([\d:.]+)\s*(?:-|–|—|to)\s*([\d:.]+)\s*$", re.IGNORECASE)


def parse_sections(text: str, duration: float) -> list[Section]:
    """Parse '0:42-1:05, 1:30-1:45' (or plain seconds, '42-65') into sorted, merged sections."""
    sections = []
    for item in re.split(r"[,;\n]+", text or ""):
        if not item.strip():
            continue
        m = _RANGE.match(item)
        if not m:
            raise ValueError(f"Can't read section '{item.strip()}'. Use start-end, like 0:42-1:05.")
        try:
            start, end = parse_time(m.group(1)), parse_time(m.group(2))
        except ValueError:
            raise ValueError(f"Can't read the times in '{item.strip()}'.") from None
        start, end = max(0.0, start), min(duration, end)
        if end - start < 0.5:
            raise ValueError(f"Section '{item.strip()}' is too short or outside the video (length {fmt_time(duration)}).")
        sections.append(Section(start, end))
    return merge_sections(sections)


def merge_sections(sections: list[Section], gap: float = 0.0) -> list[Section]:
    merged: list[Section] = []
    for s in sorted(sections, key=lambda s: s.start):
        if merged and s.start - merged[-1].end <= gap:
            merged[-1].end = max(merged[-1].end, s.end)
        else:
            merged.append(Section(s.start, s.end, s.label, s.score))
    return merged


def subtract_sections(regions: list[Section], cut: list[Section], min_len: float = 1.5) -> list[Section]:
    """`regions` with the time covered by `cut` removed; leftover pieces shorter than min_len are dropped."""
    pieces = [Section(r.start, r.end, r.label, r.score) for r in regions]
    for c in cut:
        nxt = []
        for p in pieces:
            if not p.overlaps(c):
                nxt.append(p)
                continue
            if c.start - p.start >= min_len:
                nxt.append(Section(p.start, c.start, p.label, p.score))
            if p.end - c.end >= min_len:
                nxt.append(Section(c.end, p.end, p.label, p.score))
        pieces = nxt
    return [p for p in pieces if p.length >= min_len]


def intersect_sections(regions: list[Section], keep: list[Section], min_len: float = 0.0) -> list[Section]:
    """The parts of `regions` that fall inside `keep`; pieces shorter than min_len are dropped."""
    out = []
    for r in regions:
        for k in keep:
            start, end = max(r.start, k.start), min(r.end, k.end)
            if end - start > 0 and end - start >= min_len:
                out.append(Section(start, end, r.label, r.score))
    return sorted(out, key=lambda s: s.start)


def snap_to_bars(spans: list[Section], bars: np.ndarray, regions: list[Section] | None = None) -> list[Section]:
    """Move each span's edges to the nearest bar lines, so a generated part starts on the one and
    stops at the end of a bar. A span stays inside its edit region; one that can't hold a whole
    bar there is left as it was. Spans that end up overlapping are merged."""
    out = []
    for s in spans:
        region = next((r for r in regions or [] if r.start - 1e-6 <= s.start and s.end <= r.end + 1e-6), None)
        lo, hi = (region.start, region.end) if region else (-np.inf, np.inf)
        inside = bars[(bars >= lo - 1e-6) & (bars <= hi + 1e-6)] if len(bars) else bars
        if len(inside) < 2:
            out.append(Section(s.start, s.end, s.label, s.score))
            continue
        a = float(inside[np.argmin(np.abs(inside - s.start))])
        later = inside[inside > a + 1e-6]
        b = float(later[np.argmin(np.abs(later - s.end))]) if len(later) else None
        out.append(Section(a, b, s.label, s.score) if b is not None else Section(s.start, s.end, s.label, s.score))
    merged: list[Section] = []
    for s in sorted(out, key=lambda s: s.start):
        if merged and s.start < merged[-1].end - 1e-6:
            merged[-1].end = max(merged[-1].end, s.end)
        else:
            merged.append(s)
    return merged


def format_sections(sections: list[Section]) -> str:
    return ", ".join(f"{fmt_time(s.start)}-{fmt_time(s.end)}" for s in sections)


def mask_to_regions(times: np.ndarray, mask: np.ndarray, min_len: float, merge_gap: float) -> list[Section]:
    """Turn a boolean mask sampled at `times` (evenly spaced) into time ranges."""
    if len(times) == 0:
        return []
    step = float(times[1] - times[0]) if len(times) > 1 else 0.0
    regions: list[Section] = []
    start = None
    for i, on in enumerate(mask):
        if on and start is None:
            start = times[i]
        elif not on and start is not None:
            regions.append(Section(start - step / 2, times[i - 1] + step / 2))
            start = None
    if start is not None:
        regions.append(Section(start - step / 2, times[-1] + step / 2))
    regions = merge_sections(regions, gap=merge_gap)
    return [r for r in regions if r.length >= min_len]


def suggest_sections(
    motion: MotionAnalysis, style: Style, max_sections: int = 3, min_len: float = 2.5
) -> list[Section]:
    """Find where the dance looks most like `style`.

    Each signature feature is z-scored across the video, weighted and summed; windows that stand
    out (z > 0.6) become sections. It's a heuristic: it ranks parts of *this* dance against each
    other, so treat the result as a suggestion the user edits.
    """
    wf = window_features(motion)
    if len(wf.centers) < 4:
        return []
    score = np.zeros(len(wf.centers))
    for feature, weight in style.signature.items():
        v = np.nan_to_num(wf.values[feature])  # an unmeasured feature (NaN) scores nothing
        score += weight * (v - v.mean()) / (v.std() + 1e-6)
    score = gaussian_filter1d(score, 1.0)
    z = (score - score.mean()) / (score.std() + 1e-6)

    regions = mask_to_regions(wf.centers, z > 0.6, min_len=min_len, merge_gap=1.0)
    if not regions:  # a style danced in short bursts (e.g. waacking's whips): join bursts up to 2 s apart
        regions = mask_to_regions(wf.centers, z > 0.6, min_len=min_len, merge_gap=2.0)
    for r in regions:
        sel = (wf.centers >= r.start) & (wf.centers <= r.end)
        r.score = float(z[sel].mean()) if sel.any() else 0.0
        r.start, r.end = max(0.0, r.start - 0.5), min(motion.duration, r.end + 0.5)
        r.label = style.name
    best = sorted(regions, key=lambda r: r.score or 0.0, reverse=True)[:max_sections]
    return sorted(best, key=lambda r: r.start)
