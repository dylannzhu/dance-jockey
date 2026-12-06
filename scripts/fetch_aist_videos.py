"""Download a subset of the AIST Dance Video Database and track the dancer in each video.

The AIST Dance Video Database (https://aistdancedb.ongaaccel.jp) is free for research; fill in its
application form first (see its Terms of Use), credit it, and don't redistribute the videos. This
script keeps only the pose track the app's own tracker (MediaPipe) finds in each video
(cache/aist_video/pose/<name>.npz) and deletes the video once it's tracked.

    python scripts/fetch_aist_videos.py            # ~320 videos, then: python scripts/train_style_model.py

Picked: every advanced routine (sFM) of the 7 styles the app knows, from one random camera each, plus
25 basic routines (sBM) per style, so the model learns from real camera footage and real tracking
noise rather than from motion capture projected to 2D.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dancetrack.style_model import GENRE_TO_STYLE  # noqa: E402

DIR = ROOT / "cache" / "aist_video"
POSE = DIR / "pose"
LIST_URL = "https://aistdancedb.ongaaccel.jp/data/video_refined/2M/refined_2M_all_video_url.csv"
UA = {"User-Agent": "dancetrack-style-eval/0.1 (research script)"}
BASIC_PER_STYLE = 25
NAME = re.compile(r"g([A-Z]{2})_(s[A-Z]{2})_(c\d+)_(d\d+)_(m[A-Z]{2}\d)_(ch\d+)")


def pick(urls: list[str], cameras: int = 1, basic: int = BASIC_PER_STYLE, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    routines: dict[tuple, list[str]] = {}
    for u in urls:
        m = NAME.search(u)
        if m and m.group(1) in GENRE_TO_STYLE and m.group(2) in ("sFM", "sBM"):
            g, s, _cam, d, mus, ch = m.groups()
            routines.setdefault((g, s, d, mus, ch), []).append(u)
    out = []
    for g in GENRE_TO_STYLE:
        adv = [k for k in routines if k[0] == g and k[1] == "sFM"]
        basic_keys = sorted(k for k in routines if k[0] == g and k[1] == "sBM")
        for k in sorted(adv):  # advanced routines: `cameras` random camera angles each
            out.extend(rng.sample(sorted(routines[k]), min(cameras, len(routines[k]))))
        for k in rng.sample(basic_keys, min(basic, len(basic_keys))):
            out.append(rng.choice(sorted(routines[k])))  # basic routines: one random camera each
    return out


def download(url: str) -> Path | None:
    name = url.rsplit("/", 1)[1]
    dst = DIR / name
    if (POSE / (Path(name).stem + ".npz")).exists() or dst.exists():
        return dst
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            dst.with_suffix(".part").write_bytes(data)
            dst.with_suffix(".part").rename(dst)
            return dst
        except Exception as e:  # noqa: BLE001
            print(f"  retry {name}: {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    return None


def track(video: Path) -> str:
    out = POSE / (video.stem + ".npz")
    if out.exists():
        video.unlink(missing_ok=True)
        return "cached"
    from dancetrack.motion import NoDancerError, extract_landmarks

    try:
        coords, vis, fps = extract_landmarks(video)
        np.savez_compressed(out, coords=coords.astype(np.float32), vis=vis.astype(np.float16), fps=fps)
        result = f"{(~np.isnan(coords[:, 0, 0])).mean():.0%} tracked"
    except NoDancerError as e:
        result = f"no dancer: {e}"
    video.unlink(missing_ok=True)  # keep the pose only, never the video
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8, help="videos tracked at once")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (a test run)")
    ap.add_argument("--cameras", type=int, default=1, help="camera angles per advanced routine (up to 9)")
    ap.add_argument("--basic", type=int, default=BASIC_PER_STYLE, help="basic routines per style")
    args = ap.parse_args()
    POSE.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(LIST_URL, headers=UA)
    urls = urllib.request.urlopen(req, timeout=60).read().decode().split()
    chosen = pick(urls, args.cameras, args.basic)
    if args.limit:
        chosen = chosen[: args.limit]
    print(f"{len(chosen)} videos to fetch and track", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(4) as dl, ProcessPoolExecutor(args.workers) as tr:
        jobs = []
        for video in dl.map(download, chosen):
            if video is not None:
                jobs.append((video.name, tr.submit(track, video)))
        for i, (name, job) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)} {time.time() - t0:.0f}s] {name}: {job.result()}", flush=True)


if __name__ == "__main__":
    main()
