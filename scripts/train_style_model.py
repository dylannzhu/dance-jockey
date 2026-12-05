"""Train the dance-style classifier on AIST++ 3D keypoints.

    curl -L -o cache/aist/keypoints3d.zip \
        https://github.com/google/aistplusplus_dataset/releases/download/v1.0/keypoints3d.zip
    python scripts/train_style_model.py

Every dance is filmed by a virtual camera from a few random angles (an orthographic projection onto
the image plane, plus a little tracking jitter), turned into MediaPipe-style landmarks and run
through the app's own motion analysis, so the model sees exactly the features an uploaded video
gives. Stretches of 6 and 12 seconds become training examples. Accuracy is measured on dancers the
model never saw (5-fold, split by dancer), then the final model is fitted on everyone and saved to
dancetrack/style_model.joblib.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dancetrack.motion import compute_motion, window_features  # noqa: E402
from dancetrack.style_model import GENRE_TO_STYLE, MODEL_PATH, feature_vector  # noqa: E402

ZIP = ROOT / "cache" / "aist" / "keypoints3d.zip"
FEATURE_CACHE = ROOT / "cache" / "aist" / "features_v2.npz"
FPS_IN, FPS = 60, 30
VIEWS = 3
CHUNKS = (6.0, 12.0)  # seconds
CHUNK_HOP = 3.0
JITTER = 0.012  # tracking noise, in torso lengths
SENSITIVITIES = (0.35, 0.5, 0.65)

# COCO-17 (AIST++) -> MediaPipe BlazePose index
COCO_TO_BLAZE = {0: 0, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28}


def project(k3: np.ndarray, yaw: float, rng: np.random.Generator) -> np.ndarray:
    """(T,17,3) keypoints in cm, y up -> (T,33,2) image coordinates (y down), unused joints NaN."""
    x, y, z = k3[..., 0], k3[..., 1], k3[..., 2]
    img = np.stack([x * np.cos(yaw) + z * np.sin(yaw), -y], axis=-1)
    torso = np.nanmedian(np.linalg.norm((img[:, 5] + img[:, 6]) / 2 - (img[:, 11] + img[:, 12]) / 2, axis=1))
    img = img + rng.normal(0, JITTER * torso, img.shape)
    out = np.full((len(k3), 33, 2), np.nan)
    for c, b in COCO_TO_BLAZE.items():
        out[:, b] = img[:, c]
    return out


def sequence_examples(args) -> list[tuple[np.ndarray, str, str, str, float]]:
    name, k3 = args
    genre, dancer = name.split("_")[0][1:], name.split("_")[3]
    seed = zlib.crc32(name.encode())
    rng = np.random.default_rng(seed)
    k3 = k3[:: FPS_IN // FPS]
    if not np.isfinite(k3).all() or len(k3) < FPS * 4:
        return []
    out = []
    for v in range(VIEWS):
        yaw = rng.uniform(0, 2 * np.pi)
        coords = project(k3, yaw, rng)
        try:
            m = compute_motion(coords, np.ones(coords.shape[:2]), FPS, sensitivity=SENSITIVITIES[v % len(SENSITIVITIES)])
        except Exception:
            continue
        wf = window_features(m)
        dur = m.duration
        for length in CHUNKS:
            for start in np.arange(0, max(dur - length, 0) + 1e-9, CHUNK_HOP):
                out.append((feature_vector(m, wf, start, start + length), GENRE_TO_STYLE[genre], dancer, name, length))
        out.append((feature_vector(m, wf), GENRE_TO_STYLE[genre], dancer, name, dur))  # the whole dance
    return out


def load_sequences():
    z = zipfile.ZipFile(ZIP)
    for n in sorted(z.namelist()):
        stem = Path(n).stem
        if "__MACOSX" in n or not n.endswith(".pkl") or stem.split("_")[0][1:] not in GENRE_TO_STYLE:
            continue
        d = pickle.load(z.open(n))
        yield stem, np.asarray(d.get("keypoints3d_optim", d["keypoints3d"]), dtype=float)


def build_features(workers: int):
    if FEATURE_CACHE.exists():
        d = np.load(FEATURE_CACHE, allow_pickle=True)
        return d["X"], d["y"], d["groups"], d["seq"], d["length"]
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(sequence_examples, load_sequences(), chunksize=4)):
            rows.extend(res)
            if i % 100 == 0:
                print(f"  {i} dances, {len(rows)} examples, {time.time() - t0:.0f}s", flush=True)
    X = np.stack([r[0] for r in rows])
    y, groups, seq, length = (np.array([r[i] for r in rows]) for i in (1, 2, 3, 4))
    np.savez_compressed(FEATURE_CACHE, X=X, y=y, groups=groups, seq=seq, length=length)
    return X, y, groups, seq, length


def make_model():
    """Fill unmeasured features, standardise, then an RBF support-vector machine with calibrated
    probabilities. (It beat a logistic regression and small neural networks on unseen dancers.)"""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    svm = SVC(C=3.0, gamma="scale", class_weight="balanced")
    return make_pipeline(SimpleImputer(), StandardScaler(), CalibratedClassifierCV(svm, cv=3, ensemble=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import GroupKFold

    print("Building features from AIST++ ...")
    X, y, groups, seq, length = build_features(args.workers)
    print(f"{len(X)} examples from {len(set(seq))} dances by {len(set(groups))} dancers: {dict(Counter(y))}")

    classes = sorted(set(y))
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = make_model().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    report = {}
    for label, sel in (("6 s stretches", length == 6.0), ("12 s stretches", length == 12.0),
                       ("whole dances", ~np.isin(length, CHUNKS))):
        report[label] = balanced_accuracy_score(y[sel], pred[sel].astype(str))
        print(f"  unseen dancers, {label}: {report[label]:.1%} balanced accuracy")
    sel = length == 12.0
    cm = confusion_matrix(y[sel], pred[sel].astype(str), labels=classes, normalize="true")
    print("  confusion on 12 s stretches (rows = true):")
    print("    " + " ".join(f"{c[:6]:>7}" for c in classes))
    for c, row in zip(classes, cm):
        print(f"    {c[:8]:<8}" + " ".join(f"{v:7.0%}" for v in row))

    import joblib
    import sklearn

    final = make_model().fit(X, y)
    summary = (f"trained on AIST++: {len(set(seq))} dances by {len(set(groups))} professional dancers; "
               f"{report['12 s stretches']:.0%} accurate on dancers it never saw")
    joblib.dump({"model": final, "classes": list(final.classes_),
                 "meta": {"summary": summary, "n_features": X.shape[1], "accuracy": report, "sklearn": sklearn.__version__,
                          "examples": len(X)}}, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB): {summary}")


if __name__ == "__main__":
    main()
