"""Download openly licensed dance clips for testing the style detector (see scripts/eval_style.py).

Sources: Wikimedia Commons (free licences; licence recorded per file), Mixkit (Mixkit Stock Video
Free License) and the Internet Archive (Creative Commons BY / BY-SA items only). Long videos are cut into 20 s pieces spread through the video. Everything lands in
eval/clips/<style>/, with eval/clips/sources.csv recording where each piece came from and its licence.

    python scripts/fetch_eval_clips.py
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
import zlib
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dancetrack.media import FFMPEG  # noqa: E402

OUT = ROOT / "eval" / "clips"
UA = {"User-Agent": "dancetrack-style-eval/0.1 (research script)"}
PIECE = 20.0  # seconds per test piece
MAX_PIECES = 3  # from one long video

COMMONS = {
    "vogue": [
        "Concrete Jungle 09 2012 Voguing qualifs.webm",
        "Concrete Jungle 09 2012 Voguing Jazzy vs Sofia.webm",
        "Concrete Jungle 09.2012 Semi Finale - Sofia vs Bruna vs Patric.webm",
        "HOT & HEAVY VOGUE COMPETITION LINCOLN CENTER 2014.webm",
        "Chise Ninja's Vogue Session - Part 1.webm",
        "VOGUE DANCE SHOW - GOOD FOOT STUDIO 2016.webm",
        "VOGUE DANCE - ТАНЕЦ ВОГ - Лучшее видео.webm",
        *[f"Voguing Masquerade Ball {i}.webm" for i in range(1, 11)],
        "Baile Vogue Drag Queen en la marcha del Orgullo.webm",
        "Voguing Masquerade Ball - Gender ain't binary - Male and female don't exist - LGBTQ Rights.webm",
        "Reinas con machetes (video).webm",  # a kiki ball, Universidad de las Artes, Ecuador, 2024
        "Reinas con machetes (video) 2.webm",
        "Reinas con machetes (video) 3.webm",
        "Otra expresión artística, danza.webm",  # phone video, upright, at a march
    ],
    "waacking": ["Waacking.ogv"],  # THE COVE S.1 E.3, Axelle "Ebony" Munezero
    "breaking": [
        "Airflare.webm",
        "2011-07-30-Break-Dancer.ogv",
        "B-boy Steve from Knucklehead Zoo.webm",
        "B-boy Chris 'Cristyle' Gatdula R16 freestyle.webm",
        "The guys break dancing in the street near the mall.webm",
        "Tutorial breakdance - Six Step.webm",
    ],
    "popping": ["Robotdance -Japan-2016 11 5.webm"],
    "hiphop": ["2026-11-06-hip-hop-fin-fest-vol5-pockets-change.webm", "Zer da Hip Hop-a? (2).webm"],
}
# Internet Archive items (identifier), CC BY / BY-SA. The robot is part of the popping family.
ARCHIVE = {
    "popping": ["Elasticillusion-LEARNTHEROBOTDANCETheRobotStance199", "Elasticillusion-LEARNTHEROBOTDANCERobotHydraulics280",
                "Elasticillusion-LEARNTHEROBOTDANCETheOldSkoolRobotWindupWalk376", "Elasticillusion-THECOOLESTMOVEINTHEROBOTDANCEADVANCED706",
                "Elasticillusion-LEARNTHEROBOTDANCETheRobotCWalk918", "Elasticillusion-TheRobotStopLEARNTHEROBOTDANCE707",
                "Elasticillusion-LEARNTHEROBOTADVANCEDMOVETheMatrix508"],
}
MIXKIT = {
    "breaking": {452: "Man breakdancing", 3628: "Urban dancer dancing breakdance", 444: "Breakdancing",
                 458: "A man dancing break dance", 488: "Breakdancer practicing", 449: "Man with dreadlocks breakdancing",
                 3627: "Young man dancing upside down on a pedestrian bridge", 10349: "Skillful boy dancing break dance",
                 36741: "Young break dancer performing in white clothes"},
    "popping": {3613: "Popping dancer wearing a mask with neon lights", 3630: "Popping dancers performing at abandoned place",
                3633: "Two men dancing popping", 3611: "Urban popping dancers performing"},
    "hiphop": {40360: "Low view of an urban man dancing hip hop", 453: "Young people dancing hip hop",
               447: "Dancing hip hop with friends", 4855: "Young people dancing hip hop, low angle shot",
               40354: "Talented urban woman dancing at night on a basketball court",
               51314: "Dynamic choreography by a girl on the street at night", 51304: "Young black haired girl dancing",
               40367: "Skillful girl dancing an intense choreography at night", 10348: "Woman dancing hip-hop looking at the camera",
               40369: "Full shot of an urban fashion dancer",
               8945: "Man in headphones dances hiphop in park", 360: "Man dancing hip hop",
               9146: "Man dances to hiphop while walking in park", 456: "Hip hop dancer",
               51772: "Hip hop style man dancing with party lights", 12960: "Female hip hop dancer freestyles with young group",
               3622: "Two young men in a dance duel", 12947: "Two men face off in dance battle in abandoned building",
               441: "Urban trendy woman dancing", 40372: "Full shot of an urban fashion dancer",
               40362: "Young people dancing hip hop, low angle shot", 40363: "Low view of an urban man dancing hip hop",
               415: "Woman dancing hip hop", 40370: "Hip hop dancers with urban style", 51760: "Man dancing hip hop on a red background",
               51765: "Man with headphones dancing hip hop style", 40351: "Urban friends dancing hiphop",
               40350: "Four hip hop dancers dancing", 40353: "Friends dancing happily hip hop",
               4759: "Young hip-hop dancers in an abandoned building", 10347: "Two young men dancing hip hop under pink lights",
               12959: "Group of young hip hop dancers perform in old building"},
}


def get(url: str, data: bool = False):
    req = urllib.request.Request(url, headers=UA)
    for i in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read() if data else json.load(r)
        except Exception as e:  # noqa: BLE001 - rate limits and hiccups: back off and retry
            if i == 4:
                raise
            print(f"    retry after {e}", flush=True)
            time.sleep(10 * (i + 1))


def commons_info(title: str) -> dict:
    q = urllib.parse.urlencode({"action": "query", "titles": "File:" + title, "prop": "videoinfo", "format": "json",
                                "viprop": "url|size|derivatives|extmetadata"})
    page = next(iter(get("https://commons.wikimedia.org/w/api.php?" + q)["query"]["pages"].values()))
    return page["videoinfo"][0]


def pick_commons_url(vi: dict) -> str:
    """A 480p or 360p transcode when there is one (smaller, plenty for pose tracking), else the original."""
    derivs = [d for d in vi.get("derivatives", []) if d.get("height") and "webm" in d.get("type", "")]
    for h in (480, 360, 720):
        for d in derivs:
            if d["height"] == h:
                return d["src"]
    return vi["url"]


def duration(path: Path) -> float:
    err = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True, errors="ignore").stderr
    for line in err.splitlines():
        if "Duration:" in line:
            h, m, s = line.split("Duration:")[1].split(",")[0].strip().split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 0.0


def cut(src: Path, dst: Path, start: float, length: float) -> None:
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(src), "-t", f"{length:.2f}",
                    "-vf", "scale=-2:'min(480,ih)'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                    "-an", str(dst)], check=True)


# Videos worth more than MAX_PIECES: every 20 s of them the usual pieces don't cover becomes another
# piece (numbered after them, so the usual pieces and eval/exclude.txt keep meaning the same footage).
# The Concrete Jungle battles: the tracker stays on a vogue dancer through most of them.
DENSE = {"Concrete Jungle 09 2012 Voguing qualifs.webm", "Concrete Jungle 09 2012 Voguing Jazzy vs Sofia.webm",
         "Concrete Jungle 09.2012 Semi Finale - Sofia vs Bruna vs Patric.webm"}


def more_pieces(total: float, taken: list[tuple[float, float]], margin: float = 5.0) -> list[tuple[float, float]]:
    out, t = [], margin
    while t + PIECE <= total - margin:
        if all(t + PIECE <= s or t >= s + n for s, n in taken + out):
            out.append((t, PIECE))
            t += PIECE
        else:
            t += 1.0
    return out


def pieces(total: float) -> list[tuple[float, float]]:
    if total <= PIECE * 1.5:
        return [(0.0, total)]
    n = min(MAX_PIECES, int(total // PIECE))
    lo, hi = total * 0.12, total * 0.88 - PIECE
    if hi <= lo:
        return [(max(0.0, (total - PIECE) / 2), PIECE)]
    return [(lo + (hi - lo) * i / max(1, n - 1), PIECE) for i in range(n)]


def main() -> None:
    raw = OUT.parent / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = []
    for style, titles in COMMONS.items():
        for t in titles:
            jobs.append((style, "commons", t))
    for style, ids in ARCHIVE.items():
        for ident in ids:
            jobs.append((style, "archive", ident))
    for style, items in MIXKIT.items():
        for vid, t in items.items():
            jobs.append((style, "mixkit", (vid, t)))
    for style, kind, item in jobs:
        try:
            if kind == "commons":
                vi = commons_info(item)
                url = pick_commons_url(vi)
                meta = vi.get("extmetadata", {})
                lic = meta.get("LicenseShortName", {}).get("value", "?")
                author = meta.get("Artist", {}).get("value", "?")
                page = "https://commons.wikimedia.org/wiki/File:" + urllib.parse.quote(item.replace(" ", "_"))
                name, title = f"commons_{zlib.crc32(item.encode()):08x}", item
                time.sleep(3)
            elif kind == "archive":
                md = get(f"https://archive.org/metadata/{item}")
                m = md["metadata"]
                vids = [f["name"] for f in md["files"] if f["name"].lower().endswith((".mp4", ".ogv", ".webm"))]
                vids.sort(key=lambda n: (not n.lower().endswith(".mp4"), ".ia." in n))
                url = f"https://archive.org/download/{item}/" + urllib.parse.quote(vids[0])
                lic, author, title = str(m.get("licenseurl", "?")), str(m.get("creator", "?")), str(m.get("title", item))
                if not any(x in lic for x in ("/by/", "/by-sa/", "publicdomain/zero")):
                    raise ValueError(f"licence not open enough: {lic}")
                page, name = f"https://archive.org/details/{item}", f"archive_{zlib.crc32(item.encode()):08x}"
            else:
                vid, title = item
                url = f"https://assets.mixkit.co/videos/{vid}/{vid}-720.mp4"
                lic, author, page, name = "Mixkit Stock Video Free License", "Mixkit", f"https://mixkit.co/free-stock-video/{vid}/", f"mixkit_{vid}"
            src = raw / (name + Path(urllib.parse.urlparse(url).path).suffix)
            if not src.exists():
                print(f"  downloading [{style}] {title}", flush=True)
                try:
                    src.write_bytes(get(url, data=True))
                except Exception:  # noqa: BLE001
                    if kind == "mixkit":  # not every clip has a 720p file
                        src.write_bytes(get(url.replace("-720.mp4", "-360.mp4"), data=True))
                    else:
                        raise
            total = duration(src)
            (OUT / style).mkdir(parents=True, exist_ok=True)
            spans = pieces(total)
            if title in DENSE:
                spans += more_pieces(total, spans)
            for i, (start, length) in enumerate(spans):
                dst = OUT / style / f"{name}_{i}.mp4"
                if not dst.exists():
                    cut(src, dst, start, length)
                rows.append({"file": f"{style}/{dst.name}", "style": style, "source": page, "title": title,
                             "start_s": round(start, 1), "length_s": round(length, 1), "licence": lic,
                             "author": " ".join(str(author).split())[:200]})
        except Exception as e:  # noqa: BLE001 - one bad source shouldn't stop the rest
            print(f"  FAILED [{style}] {item}: {e}", flush=True)
    with open(OUT / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} test pieces in {OUT}")


if __name__ == "__main__":
    main()
