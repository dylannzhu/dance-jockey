"""The trained dance-style classifier (see scripts/train_style_model.py).

Trained on real video: the AIST Dance Video Database (https://aistdancedb.ongaaccel.jp; breaking,
popping, hip-hop, house, waacking and krump by professional dancers, filmed by real cameras) plus
openly licensed clips that add vogue and real-world waacking. Every video is tracked and analysed exactly as an upload is,
cut into stretches, and the model learns the style from the movement features the app measures
(arm vs leg share, hands near the face, torso tilt, hip height, energy, hits, forearm spin, footwork,
bounce, isolations). The music plays no part.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .motion import MotionAnalysis, WindowFeatures

MODEL_PATH = Path(__file__).with_name("style_model.joblib")

FEATURES = ["arm_ratio", "hands_head", "tilt", "low_hips", "energy", "hit_rate", "sharpness", "arm_spin"]
PERCENTILES = (25, 50, 75)

# AIST++ genre code -> app style. Both hip-hop kinds are hip-hop; locking and the two jazz styles
# have no preset, so they aren't trained on (a locking clip lands on its nearest style).
GENRE_TO_STYLE = {"BR": "breaking", "PO": "popping", "MH": "hiphop", "LH": "hiphop", "HO": "house",
                  "WA": "waacking", "KR": "krump"}


def _pct(v: np.ndarray, qs=PERCENTILES) -> list[float]:
    v = v[np.isfinite(v)]
    return list(np.percentile(v, qs)) if v.size else [np.nan] * len(qs)


def _speed(p: np.ndarray, fps: float) -> np.ndarray:
    return np.linalg.norm(np.gradient(p, axis=0) * fps, axis=-1) if len(p) > 1 else np.zeros(p.shape[:-1])


def _bounce(y: np.ndarray, fps: float) -> list[float]:
    """How rhythmic the vertical bounce is: the strongest autocorrelation of its velocity at a lag of
    0.25-1.2 s, and that lag's rate in bounces per second."""
    v = np.gradient(y) * fps if len(y) > 2 else np.zeros(1)
    v = v - v.mean()
    lo, hi = int(0.25 * fps), int(1.2 * fps)
    if len(v) < hi * 2 or v.std() < 1e-6:
        return [0.0, 0.0]
    ac = np.correlate(v, v, "full")[len(v) - 1 :] / (v.var() * len(v))
    lag = lo + int(np.argmax(ac[lo:hi]))
    return [float(ac[lag]), fps / lag]


def pose_features(m: MotionAnalysis, frames: np.ndarray) -> list[float]:
    """Body measurements the windowed features don't cover, from the (torso-length) pose track."""
    if m.pos is None or frames.sum() < 4:
        return [np.nan] * N_POSE
    p, fps = m.pos[frames], m.fps
    nose, ls, rs, le, re_, lw, rw = (p[:, j] for j in (0, 11, 12, 13, 14, 15, 16))
    lh, rh, lk, rk, la, ra = (p[:, j] for j in (23, 24, 25, 26, 27, 28))
    sh, hip, ankle = (ls + rs) / 2, (lh + rh) / 2, (la + ra) / 2

    def knee(h, k, a):
        u, v = h - k, a - k
        cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-6)
        return 180 - np.degrees(np.arccos(np.clip(cos, -1, 1)))  # 0 = straight leg

    speed = m.speed[frames]
    hand_sp = np.maximum(_speed(lw, fps), _speed(rw, fps))
    foot_sp = np.maximum(_speed(la, fps), _speed(ra, fps))
    still = speed < 0.35 * (np.median(speed) + 1e-6)
    feats = [
        float(((lw[:, 1] < nose[:, 1]) | (rw[:, 1] < nose[:, 1])).mean()),  # arms overhead
        *_pct(np.maximum(np.linalg.norm(lw - ls, axis=1), np.linalg.norm(rw - rs, axis=1))),  # arm extension
        *_pct((knee(lh, lk, la) + knee(rh, rk, ra)) / 2),  # knee bend
        *_pct(np.abs(la[:, 0] - ra[:, 0])),  # stance width
        float(np.std(hip[:, 1] - ankle[:, 1])),  # how much the hips rise and drop
        *_bounce(hip[:, 1], fps),  # rhythmic bounce, and its rate
        *_pct(foot_sp, (50, 90)), *_pct(hand_sp, (50, 90)),
        float(np.median(foot_sp) / (np.median(hand_sp) + np.median(foot_sp) + 1e-6)),  # footwork share
        float(speed.std() / (speed.mean() + 1e-6)),  # stop-start jerkiness
        float(still.mean()),  # share of time frozen
        float(np.mean(_speed(nose - sh, fps)) / (speed.mean() + 1e-6)),  # head isolations
        float(np.mean(_speed(sh - hip, fps)) / (speed.mean() + 1e-6)),  # chest / torso isolations
        float(np.std(np.abs(ls[:, 0] - rs[:, 0]))),  # torso twisting (shoulder width changing on screen)
        float(np.mean(_speed(hip, fps))),  # travelling across the floor
        *_pct(m.torso_tilt[frames], (90,)), *_pct(-m.hip_height[frames], (90,)),  # deepest tilts and drops
    ]
    return [float(x) for x in feats]


N_POSE = 26


def feature_vector(m: MotionAnalysis, wf: WindowFeatures, start: float | None = None,
                   end: float | None = None) -> np.ndarray:
    """Everything the model sees for one stretch of dance (the whole dance if start/end are None):
    percentiles of the windowed features, plus pose measurements over its frames. NaN = unmeasured."""
    lo = -np.inf if start is None else start
    hi = np.inf if end is None else end
    sel = (wf.centers >= lo) & (wf.centers <= hi)
    if not sel.any():
        mid = (max(lo, 0) + min(hi, m.duration)) / 2
        sel = np.abs(wf.centers - mid) == np.abs(wf.centers - mid).min()
    out = []
    for k in FEATURES:
        out.extend(_pct(wf.values[k][sel]))
    frames = (m.times >= lo) & (m.times <= hi)
    out.extend(pose_features(m, frames))
    return np.asarray(out, dtype=float)


@lru_cache(maxsize=1)
def load():
    """The saved model bundle, or None if it hasn't been trained (style_detect then uses profiles only)."""
    if not MODEL_PATH.exists():
        return None
    import joblib

    try:
        return joblib.load(MODEL_PATH)
    except Exception:  # a model saved by an incompatible scikit-learn: fall back rather than crash
        return None


def predict(m: MotionAnalysis, wf: WindowFeatures, start: float | None = None,
            end: float | None = None) -> dict[str, float] | None:
    """Probability of each trained style for this stretch of dance, or None without a model."""
    bundle = load()
    if bundle is None:
        return None
    x = feature_vector(m, wf, start, end)
    if len(x) != bundle["meta"].get("n_features", len(x)):
        return None  # saved by an older version of the features: retrain
    p = bundle["model"].predict_proba(x[None, :])[0]
    return {str(k): float(v) for k, v in zip(bundle["classes"], p)}


def describe() -> str:
    bundle = load()
    return bundle["meta"].get("summary", "") if bundle else ""
