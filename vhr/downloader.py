"""YouTube (or any yt-dlp supported site) download with a local cache."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

from .config import DOWNLOADS_DIR

FORMAT = "bv*[height<=720][ext=mp4]+ba[ext=m4a]/bv*[height<=720]+ba/b[height<=720]/b"


def download(url: str, dest_dir: Path = DOWNLOADS_DIR,
             progress_cb: Callable[[float, str], None] | None = None) -> Path:
    """Download `url` as <=720p mp4 into `dest_dir` and return the local path.

    Files are cached by video id, so re-running on the same URL is instant.
    """
    import yt_dlp

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg was not found on PATH; yt-dlp needs it to merge video+audio. "
                           "Install it with: winget install Gyan.FFmpeg")

    dest_dir.mkdir(parents=True, exist_ok=True)

    def hook(d: dict) -> None:
        if progress_cb is None:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            frac = done / total if total else 0.0
            progress_cb(frac, f"Downloading {frac * 100:.0f}%")
        elif d.get("status") == "finished":
            progress_cb(1.0, "Download finished, merging")

    opts = {
        "format": FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
        vid = info["id"]
        cached = dest_dir / f"{vid}.mp4"
        if cached.exists() and cached.stat().st_size > 0:
            if progress_cb:
                progress_cb(1.0, "Using cached download")
            return cached
        ydl.download([url])

    if cached.exists():
        return cached
    # Fallback: merged container may differ; pick whatever was written for this id.
    matches = sorted(dest_dir.glob(f"{vid}.*"))
    if not matches:
        raise RuntimeError(f"Download of {url} produced no file.")
    return matches[0]
