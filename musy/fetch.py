"""Resolve the user's input (local file or URL) into a normalized WAV file."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://", "www.", "youtu"))


def download(url: str, workdir: Path, cookies_from_browser: str | None = None) -> tuple[Path, str]:
    """Download the audio track of a YouTube (or any yt-dlp supported) URL.

    Returns the path of the downloaded file and the video title.
    """
    import yt_dlp

    workdir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(workdir / "download.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        # YouTube needs a JS runtime to solve its challenges; allow node as well as deno.
        "js_runtimes": {"deno": {}, "node": {}},
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    return path, info.get("title") or "untitled"


def to_wav(src: Path, dst: Path, start: float | None = None, duration: float | None = None,
           samplerate: int = 44100) -> Path:
    """Decode any audio/video file to stereo 16-bit WAV, optionally trimmed."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required but was not found on PATH")
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(src)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-vn", "-ac", "2", "-ar", str(samplerate), "-c:a", "pcm_s16le", str(dst)]
    subprocess.run(cmd, check=True)
    return dst
