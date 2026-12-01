"""Assemble the Hugging Face Space from this repo and upload it.

    python scripts/deploy_space.py <user>/<space-name> [--private]

Needs a Hugging Face write token (HF_TOKEN env var or `huggingface-cli login`).
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def assemble(dst: Path) -> None:
    for f in (ROOT / "space").iterdir():
        shutil.copy(f, dst / f.name)
    shutil.copytree(ROOT / "musy", dst / "musy", ignore=shutil.ignore_patterns("__pycache__"))
    (dst / "examples").mkdir()
    shutil.copy(ROOT / "examples" / "test_song.mp3", dst / "examples" / "test_song.mp3")


def main() -> None:
    from huggingface_hub import HfApi

    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id", help="e.g. yourname/musy")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", type=Path, help="only assemble into this folder")
    args = ap.parse_args()

    if args.dry_run:
        args.dry_run.mkdir(parents=True, exist_ok=True)
        assemble(args.dry_run)
        print(f"assembled into {args.dry_run}")
        return

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="space", space_sdk="gradio",
                    private=args.private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        assemble(Path(tmp))
        api.upload_folder(repo_id=args.repo_id, repo_type="space", folder_path=tmp,
                          commit_message="Deploy Musy")
    print(f"https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
