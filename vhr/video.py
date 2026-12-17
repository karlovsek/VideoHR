"""Video reading helpers (OpenCV)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoMeta:
    path: Path
    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def probe(path: str | Path) -> VideoMeta:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(fps) or fps <= 1:
        fps = 30.0
    meta = VideoMeta(
        path=Path(path),
        fps=float(fps),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return meta


def frame_range(meta: VideoMeta, start: float | None, end: float | None) -> tuple[int, int]:
    """Return [first, last) frame indices for the requested clip."""
    first = int(round((start or 0.0) * meta.fps))
    last = meta.frame_count if end is None else int(round(end * meta.fps))
    first = max(0, min(first, meta.frame_count))
    last = max(first, min(last, meta.frame_count))
    return first, last


def iter_frames(meta: VideoMeta, first: int, last: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) for frames in [first, last).

    Stops early if the container ends before `last` (frame counts can be approximate).
    """
    cap = cv2.VideoCapture(str(meta.path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {meta.path}")
    try:
        if first > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        idx = first
        while idx < last:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


def resize_to_width(frame: np.ndarray, width: int | None) -> tuple[np.ndarray, float]:
    """Downscale to `width` (never upscale). Returns (frame, scale) with scale = new/old."""
    h, w = frame.shape[:2]
    if not width or width >= w:
        return frame, 1.0
    scale = width / w
    return cv2.resize(frame, (width, int(round(h * scale))), interpolation=cv2.INTER_AREA), scale


def identical_fraction(prev: np.ndarray, cur: np.ndarray, polygons: list[np.ndarray]) -> float:
    """Share of pixels inside `polygons` (each (k, 2), normalized x, y) that are bit-identical
    between two consecutive decoded frames (same shape, any channel count; fixed positions).

    In a static shot an inter-frame codec (H.264) sends "skip" blocks that repeat the previous
    frame exactly, which also removes the sub-grey-level colour change of the pulse. Values
    near 1 on the skin ROIs therefore flag footage where the pulse was likely compressed away.
    NaN if the polygons cover no pixel.
    """
    h, w = cur.shape[:2]
    pts = [np.round(np.asarray(p, float) * (w, h)).astype(np.int32) for p in polygons]
    if not pts:
        return float("nan")
    allp = np.concatenate(pts)
    x0, y0 = np.clip(allp.min(0), 0, [w, h])
    x1, y1 = np.clip(allp.max(0) + 1, 0, [w, h])
    if x1 <= x0 or y1 <= y0:
        return float("nan")
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [p - (x0, y0) for p in pts], 1)
    sel = mask > 0
    if not sel.any():
        return float("nan")
    same = prev[y0:y1, x0:x1] == cur[y0:y1, x0:x1]
    if same.ndim == 3:
        same = same.all(axis=2)
    return float(same[sel].mean())


def audio_args(src: str | Path, start_s: float, dur_s: float) -> list[str]:
    """ffmpeg arguments that add the audio of `src` [start_s, start_s + dur_s) as a second
    input to a video arriving as input 0 (none if the source has no audio track)."""
    return ["-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}", "-i", str(src),
            "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "128k", "-shortest"]


class FFmpegWriter:
    """Pipe raw frames into ffmpeg as browser-playable H.264 (optionally muxing the audio of a
    source clip); falls back to OpenCV mp4v without audio when ffmpeg is missing.

    pix_fmt: 'bgr24' (OpenCV frames) or 'rgb24'. audio: (source path, start s, duration s).
    """

    def __init__(self, path: str | Path, width: int, height: int, fps: float,
                 pix_fmt: str = "bgr24", crf: int = 23, preset: str = "veryfast",
                 audio: tuple[str | Path, float, float] | None = None):
        self.path, self.w, self.h, self.pix_fmt = Path(path), width, height, pix_fmt
        ff = shutil.which("ffmpeg")
        self._proc = self._cv = None
        if ff is None:
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                       (width, height))
            return
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt,
               "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-"]
        if audio:
            cmd += audio_args(*audio)
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self._broken = False

    def write(self, frame: np.ndarray) -> None:
        """Write one uint8 frame of exactly (height, width, 3) in `pix_fmt` order."""
        if self._cv is not None:
            self._cv.write(frame if self.pix_fmt == "bgr24" else cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        elif not self._broken:
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            except BrokenPipeError:  # ffmpeg died; the error is reported by close()
                self._broken = True

    def close(self) -> None:
        if self._cv is not None:
            self._cv.release()
            return
        try:
            self._proc.stdin.close()
        except BrokenPipeError:
            pass
        err = self._proc.stderr.read().decode(errors="replace")
        if self._proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err.strip()}")

    def __enter__(self) -> "FFmpegWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
