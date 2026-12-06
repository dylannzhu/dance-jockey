"""Publish the app to a Hugging Face Space (Gradio SDK).

Uploads only what the app needs to run (main.py, dancetrack/, the landing-page reel, requirements),
never .env, cache/, eval/ or the demo clips, and writes the Space's README header on the way.
It goes through the Hub API rather than git, so large or binary files need no Git LFS setup.

    hf auth login                                          # once, with a write token
    python scripts/deploy_space.py you/dancetrack-editor   # create or update the Space
    python scripts/deploy_space.py you/dancetrack-editor --set-key   # also copy STABILITY_API_KEY
                                                                     # from .env into a Space secret
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

# Files the running app reads. Anything not matched here stays on this machine.
INCLUDE = [
    "main.py",
    "requirements.txt",
    "packages.txt",
    "dancetrack/*.py",
    "dancetrack/*.js",
    "dancetrack/*.css",
    "dancetrack/style_model.joblib",
    "presentation/brhd*.mp4",  # landing-page reel
]

HEADER = """\
---
title: DanceTrack Editor
emoji: 💃
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
python_version: "3.13"
app_file: main.py
pinned: false
short_description: Re-score a dance video with Stable Audio 3
---

"""


def stage(dest: Path) -> list[str]:
    files = sorted({p for pattern in INCLUDE for p in ROOT.glob(pattern) if p.is_file()})
    for p in files:
        target = dest / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (dest / "README.md").write_text(HEADER + readme, encoding="utf-8")
    return [p.relative_to(ROOT).as_posix() for p in files] + ["README.md"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("space", help="Space id, e.g. your-username/dancetrack-editor")
    ap.add_argument("--set-key", action="store_true",
                    help="copy STABILITY_API_KEY (and ANTHROPIC_API_KEY, if set) from .env into Space secrets")
    ap.add_argument("--private", action="store_true", help="create the Space private (default: public)")
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="gradio", private=args.private, exist_ok=True)

    if args.set_key:
        load_dotenv(ROOT / ".env")
        found = False
        for name in ("STABILITY_API_KEY", "ANTHROPIC_API_KEY"):
            value = os.getenv(name, "").strip()
            if value:
                api.add_space_secret(args.space, name, value)
                print(f"secret set: {name}")
                found = True
        if not found:
            sys.exit("--set-key: no STABILITY_API_KEY in .env or the environment")

    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp))
        print(f"uploading {len(files)} files to {args.space}")
        api.upload_folder(
            folder_path=tmp,
            repo_id=args.space,
            repo_type="space",
            commit_message="Deploy DanceTrack Editor",
            # Drop app files removed locally since the last deploy (leaves .gitattributes alone).
            delete_patterns=["*.py", "dancetrack/**", "presentation/**", "*.txt"],
        )
    print(f"done: https://huggingface.co/spaces/{args.space}  (first build takes several minutes)")


if __name__ == "__main__":
    main()
