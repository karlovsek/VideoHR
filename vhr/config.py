"""Analysis configuration shared by the CLI and the web UI."""

from __future__ import annotations

import os
import sys
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

if getattr(sys, "frozen", False):  # packaged app (PyInstaller): models next to the exe
    PROJECT_ROOT = Path(sys.executable).resolve().parent
    MODELS_DIR = PROJECT_ROOT / "models"
    _user = Path(os.environ.get("USERPROFILE", Path.home())) / "Documents" / "VideoHR"
    DOWNLOADS_DIR = _user / "downloads"
    OUTPUT_DIR = _user / "output"
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    MODELS_DIR = PROJECT_ROOT / "models"
    DOWNLOADS_DIR = PROJECT_ROOT / "data" / "downloads"
    OUTPUT_DIR = PROJECT_ROOT / "output"

METHODS = ("pos", "chrom", "green")

# Camera recordings (desktop app, vhr.camera.Recorder): ffmpeg video settings per quality.
# Inter-frame H.264 at a moderate CRF sends "skip" blocks in a static shot, which also erase the
# sub-grey-level colour change of the pulse (docs/RESEARCH.md §5); intra-only and lossless keep it.
REC_QUALITY = {
    # bit-exact up to the RGB -> YUV 4:4:4 rounding; large, and some players cannot play it
    "Lossless": ["-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv444p"],
    # intra-only (-g 1): every frame is coded on its own, so no skip blocks; plays everywhere
    "Near-lossless": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-g", "1",
                      "-pix_fmt", "yuv420p"],
    # small files for watching; the pulse colour change is mostly compressed away
    "Compact": ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p"],
}
DEFAULT_QUALITY = "Near-lossless"
# Rough file size at 1280x720, 30 fps (MB per minute), for the free-space check. Measured on
# noisy synthetic frames (README); a real scene with more detail or motion can need more.
REC_MB_PER_MIN_720P = {"Lossless": 2000.0, "Near-lossless": 220.0, "Compact": 30.0}


def rec_mb_per_min(quality: str, w: int, h: int, fps: float = 30.0) -> float:
    """Estimated recording size (MB/min) for a frame size and rate."""
    return REC_MB_PER_MIN_720P[quality] * (w * h) / (1280 * 720) * fps / 30.0


def safe_name(text: str, limit: int = 40) -> str:
    """File-system-safe short name derived from a title or file stem."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return (s[:limit] or "video").rstrip("_")


def parse_time(value: str | float | int | None) -> float | None:
    """Parse '90', '1:30', '01:02:03' or a number into seconds. Empty -> None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    parts = text.split(":")
    if len(parts) > 3:
        raise ValueError(f"Invalid time: {value!r}")
    seconds = 0.0
    for part in parts:
        try:
            seconds = seconds * 60 + float(part)
        except ValueError:
            raise ValueError(f"Invalid time {value!r}: use seconds, m:ss or h:mm:ss "
                             "(e.g. 90, 1:30, 1:02:03).") from None
    if seconds < 0:
        raise ValueError(f"Time must be non-negative: {value!r}")
    return seconds


def check_clip(start: float | None, end: float | None) -> None:
    """Raise ValueError unless the clip [start, end) is non-empty (None = open end)."""
    if start is not None and end is not None and end <= start:
        raise ValueError("End time must be after start time.")


def run_dir(root: Path, name: str) -> Path:
    """Output folder of one run: <root>/<safe name>_<YYYYmmdd-HHMMSS>."""
    return Path(root) / f"{safe_name(name)}_{datetime.now():%Y%m%d-%H%M%S}"


@dataclass
class AnalysisConfig:
    # Input (exactly one of url / file)
    url: str | None = None
    file: str | None = None

    # Clip selection in seconds (None = from start / to end)
    start: float | None = None
    end: float | None = None

    # rPPG
    method: str = "pos"
    min_hz: float = 0.7  # 42 BPM
    max_hz: float = 3.5  # 210 BPM
    window_s: float = 10.0  # sliding spectral window
    step_s: float = 1.0  # one estimate per second

    # Performance
    analysis_width: int = 640  # frames are downscaled to this width for face detection
    output_width: int | None = None  # None = keep source width for annotated video
    render_video: bool = True
    blinks: bool = True

    # Output
    out_dir: Path = field(default_factory=lambda: OUTPUT_DIR)

    def validate(self) -> None:
        if bool(self.url) == bool(self.file):
            raise ValueError("Provide exactly one input: a URL or a local file.")
        if self.method not in METHODS:
            raise ValueError(f"Unknown method {self.method!r}; choose from {METHODS}.")
        check_clip(self.start, self.end)
        if not (0 < self.min_hz < self.max_hz):
            raise ValueError("Invalid frequency band.")
        if self.window_s < 4:
            raise ValueError("Window must be at least 4 seconds.")
        if self.analysis_width < 160:
            raise ValueError("Analysis width must be at least 160 px.")
        self.out_dir = Path(self.out_dir)
