"""Train the dance-style classifier: the model that decides the style from the moves alone.

    python scripts/fetch_aist_videos.py      # AIST Dance Video Database: real camera footage, tracked
    python scripts/fetch_eval_clips.py       # openly licensed real clips (eval/clips/<style>/), vogue included
    python scripts/train_style_model.py      # held-out accuracy, then saves dancetrack/style_model.joblib

What it learns from, all run through the app's own tracker and motion analysis, so the model sees
exactly the features an uploaded video gives:
  * AIST Dance Video Database (https://aistdancedb.ongaaccel.jp): breaking, popping, hip-hop
    (middle and LA style), house, waacking and krump by 18 professional dancers, filmed by real
    cameras. Its earlier version learned from AIST++ motion capture projected to 2D, which did not
    carry over to phone video (60% on real clips; synthetic poses lack real tracking noise).
  * Real clips (eval/clips, minus eval/exclude.txt): stock and Wikimedia Commons footage, including
    vogue, which AIST doesn't have, and a real waacking clip. They count extra (REAL_WEIGHT), being
    what uploads look like.

Accuracy is measured two ways, never on anything trained on: AIST dancers left out (split by
dancer), and real clips left out a whole source video at a time (each source's other cuts too).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dancetrack.motion import NoDancerError, compute_motion, extract_landmarks, window_features  # noqa: E402
from dancetrack.style_model import GENRE_TO_STYLE, MODEL_PATH, feature_vector  # noqa: E402

AIST_POSE = ROOT / "cache" / "aist_video" / "pose"
CLIPS = ROOT / "eval" / "clips"
EXCLUDE = ROOT / "eval" / "exclude.txt"
FEATURE_CACHE = ROOT / "cache" / "aist_video" / "features_v3.npz"
CHUNKS = (6.0, 12.0)  # seconds
CHUNK_HOP = 3.0
SENSITIVITIES = (0.35, 0.5, 0.65)  # the app's sensitivity slider range; each video gets one
REAL_WEIGHT = 4.0  # a real clip's stretches count this much more than an AIST one's


def stretches(m, wf) -> list[tuple[np.ndarray, float]]:
    out = []
    for length in CHUNKS:
        for start in np.arange(0, max(m.duration - length, 0) + 1e-9, CHUNK_HOP):
            out.append((feature_vector(m, wf, start, start + length), length))
    out.append((feature_vector(m, wf), m.duration))  # the whole dance
    return out


def aist_examples(path: Path) -> list[tuple]:
    g = re.match(r"g([A-Z]{2})_(s[A-Z]{2})_(c\d+)_(d\d+)", path.stem)
    genre, dancer = g.group(1), g.group(4)
    d = np.load(path)
    sens = SENSITIVITIES[sum(map(ord, path.stem)) % len(SENSITIVITIES)]
    try:
        m = compute_motion(d["coords"].astype(float), d["vis"].astype(float), float(d["fps"]), sensitivity=sens)
    except Exception:  # noqa: BLE001
        return []
    wf = window_features(m)
    return [(x, GENRE_TO_STYLE[genre], "aist:" + dancer, path.stem, L, "aist") for x, L in stretches(m, wf)]


def real_examples(clip: Path) -> list[tuple]:
    style = clip.parent.name
    try:
        coords, vis, fps = extract_landmarks(clip)
        m = compute_motion(coords, vis, fps)
    except NoDancerError:
        return []
    wf = window_features(m)
    source = "real:" + same_dancers(re.sub(r"_\d+$", "", clip.stem))
    return [(x, style, source, f"{style}/{clip.name}", L, "real") for x, L in stretches(m, wf)]


def same_dancers(video: str) -> str:
    """A group for the held-out test: videos likely to show the same dancers stay together, so a test
    clip's dancers are never in its training. The cuts of one video; every Internet Archive or Commons
    video by one uploader (the robot tutorials are all one dancer; the Concrete Jungle vogue videos are
    one event with the same dancers, as are the ten Voguing Masquerade Ball ones); Mixkit clips from
    one shoot (numbered close together: 40350-40372 is one crew in one car park)."""
    kind, _, ident = video.partition("_")
    if kind in ("archive", "commons"):
        author = _SOURCES.get(video, "")
        return f"{kind}:" + (author if author not in ("", "?") else ident)
    if kind == "mixkit":
        return f"mixkit:{int(ident) // 50}"
    return video


def _load_sources() -> dict[str, str]:
    import csv

    path = CLIPS / "sources.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {re.sub(r"_\d+\.mp4$", "", Path(r["file"]).name): r["author"] for r in csv.DictReader(f)}


_SOURCES = _load_sources()


def real_clips() -> list[Path]:
    from dancetrack.styles import PRESETS

    excluded = set()
    if EXCLUDE.exists():
        excluded = {ln.split("#")[0].strip() for ln in EXCLUDE.read_text(encoding="utf-8").splitlines()} - {""}
    return [c for d in sorted(CLIPS.iterdir()) if d.is_dir() and d.name in PRESETS
            for c in sorted(d.glob("*.mp4")) if f"{d.name}/{c.name}" not in excluded]


def build_features(workers: int, rebuild: bool):
    aist = sorted(AIST_POSE.glob("*.npz"))
    if FEATURE_CACHE.exists() and not rebuild:
        d = np.load(FEATURE_CACHE, allow_pickle=True)
        if int(d["n_aist"]) == len(aist):
            return tuple(d[k] for k in ("X", "y", "groups", "item", "length", "domain"))
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(aist_examples, aist, chunksize=2)):
            rows.extend(res)
            if i % 50 == 0:
                print(f"  AIST {i}/{len(aist)} videos, {len(rows)} examples, {time.time() - t0:.0f}s", flush=True)
    for clip in real_clips():  # pose tracks are cached, so this is quick after the first time
        rows.extend(real_examples(clip))
    X = np.stack([r[0] for r in rows])
    y, groups, item, length, domain = (np.array([r[i] for r in rows]) for i in range(1, 6))
    np.savez_compressed(FEATURE_CACHE, X=X, y=y, groups=groups, item=item, length=length, domain=domain,
                        n_aist=len(aist))
    return X, y, groups, item, length, domain


def make_model(C: float = 3.0, calibrate: bool = True):
    """Fill unmeasured features, standardise, then an RBF support-vector machine; probabilities
    calibrated so 'unsure' means something."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    svm = SVC(C=C, gamma="scale", class_weight="balanced")
    head = CalibratedClassifierCV(svm, cv=3, ensemble=False) if calibrate else svm
    return make_pipeline(SimpleImputer(), StandardScaler(), head)


def fit(X, y, domain, C=3.0, calibrate=True):
    w = np.where(domain == "real", REAL_WEIGHT, 1.0)
    m = make_model(C, calibrate)
    step = m.steps[-1][0]
    return m.fit(X, y, **{f"{step}__sample_weight": w})


def held_out(X, y, groups, item, length, domain, C=3.0, only=None):
    """Predictions for every whole dance, each from a model that never saw its dancer / source video.
    AIST: 3-fold by dancer. Real clips: one source video left out at a time (AIST always in)."""
    from sklearn.model_selection import GroupKFold

    whole = ~np.isin(length, CHUNKS)
    pred = {}
    aist = domain == "aist"
    for tr, te in GroupKFold(n_splits=3).split(X[aist], y[aist], groups[aist]):
        tr_mask = ~aist.copy()
        tr_mask[np.flatnonzero(aist)[tr]] = True
        te_mask = np.zeros(len(X), bool)
        te_mask[np.flatnonzero(aist)[te]] = True
        te_mask &= whole
        m = fit(X[tr_mask], y[tr_mask], domain[tr_mask], C, calibrate=False)
        pred.update(zip(item[te_mask], m.predict(X[te_mask])))
    for src in sorted(set(groups[domain == "real"])):
        te_mask = (groups == src) & whole
        tr_mask = groups != src
        m = fit(X[tr_mask], y[tr_mask], domain[tr_mask], C, calibrate=False)
        pred.update(zip(item[te_mask], m.predict(X[te_mask])))
    truth = dict(zip(item[whole], y[whole]))
    dom = dict(zip(item[whole], domain[whole]))
    return pred, truth, dom


def report(pred, truth, dom) -> dict:
    out = {}
    for d in ("aist", "real"):
        items = [i for i in truth if dom[i] == d]
        styles = sorted({truth[i] for i in items})
        per = {s: float(np.mean([pred[i] == s for i in items if truth[i] == s])) for s in styles}
        acc = float(np.mean([pred[i] == truth[i] for i in items]))
        n = Counter(truth[i] for i in items)
        print(f"  {d}: {acc:.0%} of {len(items)} dances right, {np.mean(list(per.values())):.0%} averaged over styles")
        print("    " + ", ".join(f"{s} {v:.0%} (n={n[s]})" for s, v in per.items()))
        wrong = Counter((truth[i], pred[i]) for i in items if pred[i] != truth[i])
        if wrong:
            print("    mistakes (true -> said): " + ", ".join(f"{a}->{b} x{k}" for (a, b), k in wrong.most_common(6)))
        out[d] = {"accuracy": acc, "per_style": per, "balanced": float(np.mean(list(per.values()))), "n": len(items)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rebuild", action="store_true", help="recompute features (after changing them)")
    ap.add_argument("--C", type=float, default=3.0)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    print("Building features ...")
    X, y, groups, item, length, domain = build_features(args.workers, args.rebuild)
    whole = ~np.isin(length, CHUNKS)
    for d in ("aist", "real"):
        sel = (domain == d) & whole
        print(f"  {d}: {sel.sum()} dances from {len(set(groups[sel]))} dancers/sources: {dict(Counter(y[sel]))}")

    print("Held-out accuracy (whole dances):")
    acc = report(*held_out(X, y, groups, item, length, domain, args.C))
    if args.no_save:
        return

    import joblib
    import sklearn

    final = fit(X, y, domain, args.C)
    n_aist = len(set(groups[domain == "aist"]))
    summary = (f"trained on real video: AIST Dance Video Database ({n_aist} professional dancers) plus "
               f"{len(set(groups[domain == 'real']))} openly licensed clips; "
               f"{acc['real']['accuracy']:.0%} right on real clips it never saw")
    joblib.dump({"model": final, "classes": list(final.classes_),
                 "meta": {"summary": summary, "n_features": X.shape[1], "accuracy": acc, "sklearn": sklearn.__version__,
                          "examples": len(X)}}, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB): {summary}")


if __name__ == "__main__":
    main()
