"""Measure how well the app recognises dance styles, on clips it was never tuned on.

Put clips in eval/clips/<style>/ (style = a key in dancetrack/styles.py PRESETS: vogue, hiphop,
krump, breaking, popping, house, waacking), e.g. with scripts/fetch_eval_clips.py, then:

    python scripts/eval_style.py            # results table + eval/results.json
    python scripts/eval_style.py --sheets   # also eval/sheets/<clip>.jpg: frames to check each clip by eye

Each clip is scored on its movement alone (no music hints), by both the hand-made profiles that
decide the style in the app and the trained model that is shown as a second opinion.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dancetrack.motion import NoDancerError, compute_motion, extract_landmarks  # noqa: E402
from dancetrack.style_detect import detect_style  # noqa: E402
from dancetrack.styles import PRESETS  # noqa: E402

CLIPS = ROOT / "eval" / "clips"


def contact_sheet(video: Path, out: Path, n: int = 6) -> None:
    import cv2

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frames = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / n))
        ok, f = cap.read()
        if ok:
            h = 180
            frames.append(cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h)))
    cap.release()
    if frames:
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.hstack(frames))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", action="store_true", help="also write frame strips to check each clip by eye")
    ap.add_argument("--exclude", default=str(ROOT / "eval" / "exclude.txt"),
                    help="file listing clips (style/name.mp4) to skip, e.g. ones that turned out not to show the style")
    args = ap.parse_args()
    excluded = set()
    if Path(args.exclude).exists():
        excluded = {ln.split("#")[0].strip() for ln in Path(args.exclude).read_text(encoding="utf-8").splitlines()} - {""}

    results = []
    for style_dir in sorted(p for p in CLIPS.iterdir() if p.is_dir()):
        truth = style_dir.name
        if truth not in PRESETS:
            print(f"skipping folder {truth}: not a style the app knows")
            continue
        for clip in sorted(style_dir.glob("*.mp4")):
            rel = f"{truth}/{clip.name}"
            if rel in excluded:
                continue
            if args.sheets:
                contact_sheet(clip, ROOT / "eval" / "sheets" / truth / (clip.stem + ".jpg"))
            row = {"clip": rel, "truth": truth}
            try:
                coords, vis, fps = extract_landmarks(clip)
                motion = compute_motion(coords, vis, fps)
                g = detect_style(motion)
                row.update(rules=g.key, rules_conf=round(g.confidence, 3), rules_2nd=g.ranking[1][0],
                           model=g.model[0][0] if g.model else None,
                           model_conf=round(g.model[0][1], 3) if g.model else None,
                           tracked=round(float((~np.isnan(coords[:, 0, 0])).mean()), 2), unsure=g.unsure())
            except NoDancerError as e:
                row.update(rules=None, error=str(e)[:80])
            results.append(row)
            print(f"{rel:<40} rules={row.get('rules')!s:<9} ({row.get('rules_conf', 0):.0%})  "
                  f"model={row.get('model')!s:<9} tracked={row.get('tracked', 0):.0%}", flush=True)

    (ROOT / "eval").mkdir(exist_ok=True)
    (ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    report(results)


def report(results: list[dict]) -> None:
    ok = [r for r in results if r.get("rules")]
    print(f"\n{len(results)} clips, {len(results) - len(ok)} with no dancer found\n")
    styles = sorted({r["truth"] for r in ok})
    print(f"{'style':<10} {'clips':>5} {'rules right':>12} {'model right':>12}   rules mostly said")
    per_style_r, per_style_m = [], []
    for s in styles:
        rs = [r for r in ok if r["truth"] == s]
        racc = np.mean([r["rules"] == s for r in rs])
        has_model = [r for r in rs if r.get("model")]
        macc = np.mean([r["model"] == s for r in has_model]) if has_model and s != "vogue" else None
        per_style_r.append(racc)
        if macc is not None:
            per_style_m.append(macc)
        said = ", ".join(f"{k} {v}" for k, v in Counter(r["rules"] for r in rs).most_common(3))
        print(f"{s:<10} {len(rs):>5} {racc:>11.0%} {(f'{macc:.0%}' if macc is not None else 'n/a'):>12}   {said}")
    print(f"\nrules: {np.mean([r['rules'] == r['truth'] for r in ok]):.0%} of clips right, "
          f"{np.mean(per_style_r):.0%} averaged over styles")
    if per_style_m:
        print(f"model: {np.mean(per_style_m):.0%} averaged over the styles it knows (no vogue)")

    agree = [r for r in ok if r.get("model") and r["model"] == r["rules"]]
    disagree = [r for r in ok if r.get("model") and r["model"] != r["rules"]]
    if agree:
        print(f"when rules and model agree ({len(agree)} clips): right {np.mean([r['rules'] == r['truth'] for r in agree]):.0%}")
    if disagree:
        print(f"when they disagree ({len(disagree)} clips): rules right {np.mean([r['rules'] == r['truth'] for r in disagree]):.0%}, "
              f"model right {np.mean([r['model'] == r['truth'] for r in disagree]):.0%}")
    hi = [r for r in ok if r["rules_conf"] >= 0.6]
    lo = [r for r in ok if r["rules_conf"] < 0.6]
    if hi and lo:
        print(f"rules confidence >= 60% ({len(hi)} clips): right {np.mean([r['rules'] == r['truth'] for r in hi]):.0%}; "
              f"below ({len(lo)}): right {np.mean([r['rules'] == r['truth'] for r in lo]):.0%}")
    sure = [r for r in ok if not r.get("unsure")]
    unsure = [r for r in ok if r.get("unsure")]
    if sure and unsure:
        print(f"app says 'detected' ({len(sure)} clips): right {np.mean([r['rules'] == r['truth'] for r in sure]):.0%}; "
              f"app says 'unsure, please check' ({len(unsure)}): right {np.mean([r['rules'] == r['truth'] for r in unsure]):.0%}")
    confusions = Counter((r["truth"], r["rules"]) for r in ok if r["rules"] != r["truth"])
    if confusions:
        print("most common mistakes (true -> said): " + ", ".join(f"{a}->{b} x{n}" for (a, b), n in confusions.most_common(6)))


if __name__ == "__main__":
    main()
