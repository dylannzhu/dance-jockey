"""Recognise the dance style from the movement (and, as a hint, from the song).

Each style has a movement profile: the typical value and spread of features measured from the
pose track (how arm- or leg-led the dance is, hands framing the face, torso tilt, how low the
hips go, overall energy, how many hits and how hard). A stretch of dance is scored against every
profile; the closest profiles win. The song's AI-listening genre tags nudge the result (house music
suggests house dance), but never outweigh the movement.

A second opinion comes from the trained model (dancetrack/style_model.joblib, see
scripts/train_style_model.py): a classifier trained on AIST++, 985 dances by 21 professional dancers,
79% right on dancers it never saw. It's reported alongside, but doesn't decide: it knows no vogue,
and studio motion capture doesn't carry over fully to phone video (it called a real waacking clip
krump). Merging it with the vogue profile made things worse: the profile also matches about 40% of
real krump, waacking and hip-hop dances. A model trained on phone clips, vogue included, is the fix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .motion import MotionAnalysis, WindowFeatures, window_features
from . import style_model
from .styles import PRESETS

# Movement profiles: feature -> (typical value, spread). Units as in motion.window_features():
# arm_ratio 0-1 (share of movement in the arms), hands_head 0-1 (share of time hands frame the
# face), tilt in degrees from upright, low_hips = -(hip height above ankles) in torso lengths
# (about -1.2 standing, near 0 on the floor), energy in torso lengths per second, hit_rate in hits
# per second, sharpness 0-1 (mean strength of the hits), arm_spin in radians per second (how fast the
# forearms rotate; waacking's whips set it apart). Waacking and the measured values of vogue and breaking
# come from real clips (waacking: 'Waacking.ogv', Wikimedia Commons, CC BY 3.0); the others are estimates.
PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    "vogue": {"arm_ratio": (0.72, 0.10), "hands_head": (0.50, 0.25), "tilt": (7, 7), "low_hips": (-1.1, 0.3),
              "energy": (1.5, 0.6), "hit_rate": (2.4, 0.9), "sharpness": (0.58, 0.15), "arm_spin": (4.5, 2.2)},
    "hiphop": {"arm_ratio": (0.56, 0.10), "hands_head": (0.15, 0.15), "tilt": (9, 7), "low_hips": (-1.15, 0.25),
               "energy": (1.7, 0.6), "hit_rate": (2.2, 0.9), "sharpness": (0.55, 0.15), "arm_spin": (3.8, 1.3)},
    "krump": {"arm_ratio": (0.62, 0.10), "hands_head": (0.20, 0.18), "tilt": (13, 8), "low_hips": (-1.05, 0.3),
              "energy": (2.6, 0.7), "hit_rate": (2.4, 0.9), "sharpness": (0.72, 0.12), "arm_spin": (5.0, 1.8)},
    # Measured on 21 real breaking clips (scripts/eval_style.py; Wikimedia Commons and Mixkit): median, and
    # spread from the middle half, never tighter than the old estimate. Real breaking spends far more time
    # tilted and near the floor than first guessed (the old 26 degrees / -0.7 made anything tilted look like
    # breaking); hands near the head is common too, from hands on the floor in freezes and inversions.
    # Held out by source video, this took breaking from 86% to 95% right with no other style worse.
    "breaking": {"arm_ratio": (0.48, 0.10), "hands_head": (0.35, 0.16), "tilt": (81, 57), "low_hips": (-0.32, 0.62),
                 "energy": (2.0, 1.1), "hit_rate": (1.75, 0.8), "sharpness": (0.50, 0.15), "arm_spin": (3.6, 1.2)},
    "popping": {"arm_ratio": (0.66, 0.10), "hands_head": (0.15, 0.15), "tilt": (5, 5), "low_hips": (-1.2, 0.2),
                "energy": (1.1, 0.45), "hit_rate": (3.0, 0.9), "sharpness": (0.62, 0.14), "arm_spin": (3.5, 1.3)},
    "house": {"arm_ratio": (0.38, 0.10), "hands_head": (0.08, 0.10), "tilt": (9, 7), "low_hips": (-1.1, 0.3),
              "energy": (1.9, 0.6), "hit_rate": (1.9, 0.8), "sharpness": (0.48, 0.15), "arm_spin": (3.0, 1.2)},
    # Arms whipping round fast, often overhead and past the face, upright and standing, high energy.
    # Vogue hands can spin the forearms as fast in places (choreo1 reaches 8 rad/s), but with far less
    # energy: waacking whips move the whole arm, so energy is what keeps the two apart there.
    "waacking": {"arm_ratio": (0.70, 0.10), "hands_head": (0.45, 0.25), "tilt": (10, 7), "low_hips": (-1.2, 0.25),
                 "energy": (2.8, 0.6), "hit_rate": (2.6, 0.9), "sharpness": (0.52, 0.15), "arm_spin": (7.5, 1.8)},
}

# How much each feature counts when comparing (the distinctive ones count more).
FEATURE_WEIGHT = {"arm_ratio": 1.2, "hands_head": 1.2, "tilt": 1.0, "low_hips": 0.9, "energy": 0.8,
                  "hit_rate": 0.6, "sharpness": 0.5, "arm_spin": 0.9}

# Song genres (from AI listening) that suggest a dance style.
GENRE_HINTS: dict[str, dict[str, float]] = {
    "ballroom vogue beat": {"vogue": 1.0}, "house": {"house": 0.8}, "deep house": {"house": 0.8},
    "funk": {"popping": 0.7, "breaking": 0.5, "waacking": 0.6}, "electro": {"popping": 0.8},
    "breakbeat": {"breaking": 1.0}, "disco": {"waacking": 1.0}, "soul": {"waacking": 0.5},
    "hip hop": {"hiphop": 0.8}, "boom bap hip hop": {"hiphop": 0.6, "breaking": 0.6},
    "trap": {"hiphop": 0.6, "krump": 0.5}, "drill": {"hiphop": 0.5, "krump": 0.5}, "dubstep": {"krump": 0.5},
    "lo-fi hip hop": {"hiphop": 0.5}, "techno": {"house": 0.5},
}
MUSIC_WEIGHT = 0.6  # tags below MIN_TAG_P are ignored; at most, the song moves a style's log-score by this much
MIN_TAG_P = 0.15  # AI-listening genre guesses weaker than this are too unsure to count
TEMPERATURE = 1.6  # higher = less confident probabilities
UNSURE_BELOW = 0.6  # below this the app asks the user to check the style (see StyleGuess.unsure)

# Plain-language reasons, for the feature that sets a style apart.
_REASONS = {
    "arm_ratio": ("arm-led movement", "leg-led movement"),
    "hands_head": ("hands framing the face", "hands kept away from the face"),
    "tilt": ("torso often tilted (floor or power moves)", "upright torso"),
    "low_hips": ("hips low to the ground", "standing level"),
    "energy": ("high energy", "controlled, low energy"),
    "hit_rate": ("lots of hits", "few hits"),
    "sharpness": ("hard-hitting", "soft hits"),
    "arm_spin": ("fast forearm whips and rotations", "arms rotate little"),
}


@dataclass
class StyleGuess:
    key: str
    name: str
    confidence: float  # probability of the top style, 0-1
    ranking: list[tuple[str, float]] = field(default_factory=list)  # (style key, probability), best first
    reasons: list[str] = field(default_factory=list)
    music_hint: str = ""  # the song genre that nudged it, if any
    model: list[tuple[str, float]] = field(default_factory=list)  # the trained model's opinion, best first
    chosen: bool = False  # picked by the user rather than detected

    def label(self) -> str:
        return f"{self.name} ({self.confidence:.0%})"

    def model_agrees(self) -> bool | None:
        return (self.model[0][0] == self.key) if self.model else None

    def unsure(self) -> bool:
        """Worth asking the user to check: the profiles are under 60% sure, or the trained model names a
        different style (it can't confirm vogue, which it never saw). On 35 real clips (scripts/eval_style.py)
        the guesses this lets through were right 91% of the time; the ones it flags, 17%."""
        if self.chosen:
            return False
        if self.confidence < UNSURE_BELOW:
            return True
        return bool(self.model) and self.key != "vogue" and self.model[0][0] != self.key

    def runner_up(self) -> tuple[str, float] | None:
        return self.ranking[1] if len(self.ranking) > 1 else None


# Tilt and hip height are read at the dance's lower moments (75th percentile), not the median:
# floor work, dips and drops are what set a style apart, even when they're a small part of it.
_PERCENTILE = {"tilt": 75, "low_hips": 75}


def _features(wf: WindowFeatures, sel: np.ndarray | None = None) -> dict[str, float]:
    out = {}
    for k in FEATURE_WEIGHT:
        v = wf.values[k] if sel is None else wf.values[k][sel]
        out[k] = float(np.percentile(v, _PERCENTILE.get(k, 50))) if v.size else 0.0
    return out


def _music_bias(tags) -> tuple[dict[str, float], str]:
    bias = {k: 0.0 for k in PROFILES}
    if tags is None or not getattr(tags, "genres", None):
        return bias, ""
    hint = ""
    for label, p in tags.genres[:3]:
        if p < MIN_TAG_P:
            continue
        for style, w in GENRE_HINTS.get(label, {}).items():
            bias[style] += MUSIC_WEIGHT * w * float(p) / max(float(tags.genres[0][1]), 1e-6)
            if not hint and w >= 0.5:
                hint = label
    return {k: min(v, MUSIC_WEIGHT) for k, v in bias.items()}, hint


def score_features(feats: dict[str, float], tags=None, model_p: dict[str, float] | None = None) -> StyleGuess:
    """Rank the preset styles for one set of movement features.

    `model_p` is the trained model's probability for each style it knows: reported, not used to rank.
    """
    logits = {}
    for key, prof in PROFILES.items():
        d = sum(FEATURE_WEIGHT[f] * ((feats[f] - mu) / sd) ** 2 for f, (mu, sd) in prof.items()
                if np.isfinite(feats[f]))  # a feature that couldn't be measured counts for no style
        logits[key] = -0.5 * d / TEMPERATURE
    bias, hint = _music_bias(tags)
    for k in logits:
        logits[k] += bias[k]
    keys = list(logits)
    z = np.array([logits[k] for k in keys])
    p = np.exp(z - z.max())
    p /= p.sum()
    ranking = sorted(zip(keys, p.tolist()), key=lambda kv: -kv[1])
    best = ranking[0][0]
    return StyleGuess(best, PRESETS[best].name, ranking[0][1], ranking, _explain(best, feats),
                      hint if bias[best] > 0 else "", sorted((model_p or {}).items(), key=lambda kv: -kv[1]))


def _explain(key: str, feats: dict[str, float]) -> list[str]:
    """The features where this dance sits furthest on the style's side of the average style."""
    prof = PROFILES[key]
    avg = {f: float(np.mean([PROFILES[s][f][0] for s in PROFILES])) for f in FEATURE_WEIGHT}
    spread = {f: float(np.mean([PROFILES[s][f][1] for s in PROFILES])) for f in FEATURE_WEIGHT}
    scored = []
    for f in FEATURE_WEIGHT:
        if not np.isfinite(feats[f]):
            continue
        style_side = np.sign(prof[f][0] - avg[f])
        dance_side = (feats[f] - avg[f]) / spread[f]
        if style_side != 0 and np.sign(dance_side) == style_side:
            scored.append((abs(dance_side) * FEATURE_WEIGHT[f], f, dance_side > 0))
    return [_REASONS[f][0 if high else 1] for _, f, high in sorted(scored, reverse=True)[:3]]


def detect_style(motion: MotionAnalysis, tags=None) -> StyleGuess:
    """The style of the whole dance."""
    wf = window_features(motion)
    return score_features(_features(wf), tags, style_model.predict(motion, wf))


def detect_section_styles(motion: MotionAnalysis, spans: list[tuple[float, float]], tags=None) -> list[StyleGuess]:
    """The style of each stretch of the dance (a routine can change style mid-way)."""
    wf = window_features(motion)
    out = []
    for start, end in spans:
        sel = (wf.centers >= start) & (wf.centers <= end)
        if not sel.any():
            sel = np.abs(wf.centers - (start + end) / 2) == np.abs(wf.centers - (start + end) / 2).min()
        out.append(score_features(_features(wf, sel), tags, style_model.predict(motion, wf, start, end)))
    return out
