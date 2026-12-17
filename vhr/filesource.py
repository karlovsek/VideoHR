"""A video file played as a frame source with the same interface as `vhr.camera.Camera`.

The live app's worker only needs `open()`, `start()`, `get_all()`, `stop()` and a few
properties, so it can analyse a saved video exactly like a webcam. Differences to a camera:

- Frames carry their **video time** (`frame_index / fps`, seconds in the source file) as `t`,
  so reports refer to the source video.
- Frames are never dropped: the producer blocks while the queue is full.
- `realtime=True` paces frames by the wall clock. If processing is slower, playback slows down
  (the clock is re-based) instead of skipping frames. `realtime=False` plays as fast as the
  consumer takes frames.
- `pause()`, `resume()` and `seek(t)`. Every seek increments `generation`, carried on each
  `Frame`, so the consumer can tell old frames from new ones and restart its analysis.
- `clock()`: the video time playing right now (real time only), for sound playback.

All VideoCapture calls happen on the producer thread (VideoCapture is not thread-safe).
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from .camera import Frame
from .config import check_clip, parse_time
from .video import frame_range, probe

REBASE_LAG_S = 0.25  # real time: re-base the clock when playback falls this far behind


class FileSource(threading.Thread):
    """Plays [start_s, end_s) of a video file. Use `open()`, `start()`, `get_all()`, `stop()`."""

    def __init__(self, path: str | Path, start_s: str | float | None = None,
                 end_s: str | float | None = None, realtime: bool = True, queue_len: int = 30):
        super().__init__(name="filesource", daemon=True)
        self.path = Path(path)
        self.start_s = parse_time(start_s)
        self.end_s = parse_time(end_s)
        self.realtime = realtime
        self._q: deque[Frame] = deque()
        self._qlen = queue_len
        self._cv = threading.Condition()
        self._running = threading.Event()
        self._paused = False
        self._seek_to: float | None = None
        self._cap: cv2.VideoCapture | None = None
        self._stamps: deque[float] = deque(maxlen=60)
        self.size = (0, 0)
        self.nominal_fps = 30.0
        self.dropped = 0  # a file never drops frames; kept for the Camera interface
        self.error: str | None = None
        self.messages: queue.Queue[str] = queue.Queue()
        self.generation = 0
        self.first = self.last = 0  # frame range [first, last)
        self._idx = 0
        self._eof = False  # the last frame of the range has been queued
        self._ref: tuple[float, float] | None = None  # (wall time, video time) of the last frame

    # ------------------------------------------------------------------ lifecycle
    def open(self) -> None:
        """Probe and open the file (raises FileNotFoundError, ValueError or RuntimeError)."""
        if not self.path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        check_clip(self.start_s, self.end_s)
        meta = probe(self.path)
        self.first, self.last = frame_range(meta, self.start_s, self.end_s)
        if self.last - self.first < 2:
            raise ValueError(f"Start time is beyond the end of the video "
                             f"({meta.duration:.1f} s long).")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.path}")
        if self.first > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.first)
        self._cap = cap
        self.nominal_fps = meta.fps
        self.size = (meta.width, meta.height)
        self._idx = self.first

    def stop(self) -> None:
        self._running.clear()
        with self._cv:
            self._cv.notify_all()
        if self.is_alive():
            self.join(timeout=3)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def run(self) -> None:
        self._running.set()
        fps = self.nominal_fps
        clock: tuple[float, float] | None = None  # (wall time, video time) pacing reference
        pending = None  # frame read but not yet queued (pacing interrupted by a pause)
        while self._running.is_set():
            with self._cv:
                while self._running.is_set() and self._seek_to is None and (
                        self._paused or self._eof):
                    self._cv.wait(0.2)
                    clock = None  # re-base after a pause
                if not self._running.is_set():
                    break
                seek, self._seek_to = self._seek_to, None
            if seek is not None:
                self._idx = min(max(int(round(seek * fps)), self.first), self.last - 1)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._idx)
                clock = pending = None
                with self._cv:
                    self.generation += 1
                    self._eof = False
                    self._ref = None
                    self._q.clear()
            if pending is None:
                if self._idx >= self.last:
                    self._set_eof()
                    continue
                ok, img = self._cap.read()
                if not ok or img is None:  # frame counts can be approximate: treat as the end
                    self._set_eof()
                    continue
                pending = img
            t = self._idx / fps
            if self.realtime:
                now = time.perf_counter()
                if clock is None or now - (clock[0] + t - clock[1]) > REBASE_LAG_S:
                    clock = (now, t)
                wait = clock[0] + (t - clock[1]) - now
                if wait > 0 and not self._sleep(wait):
                    continue  # paused, seeking or stopping: keep the frame for later
            with self._cv:
                while (len(self._q) >= self._qlen and self._running.is_set()
                       and self._seek_to is None):
                    self._cv.wait(0.2)
                if self._seek_to is not None or not self._running.is_set():
                    continue
                self._q.append(Frame(pending, t, self._idx, self.generation))
                pending = None
                self._idx += 1
                self._stamps.append(time.perf_counter())
                self._ref = (self._stamps[-1], t)
                if self._idx >= self.last:
                    self._eof = True
                self._cv.notify_all()
        with self._cv:
            self._cv.notify_all()

    def _set_eof(self) -> None:
        with self._cv:
            self._eof = True
            self._cv.notify_all()

    def _sleep(self, seconds: float) -> bool:
        """Sleep for pacing; False if interrupted by pause, seek or stop."""
        with self._cv:
            self._cv.wait_for(lambda: (self._paused or self._seek_to is not None
                                       or not self._running.is_set()), seconds)
            return not (self._paused or self._seek_to is not None or not self._running.is_set())

    # ------------------------------------------------------------------ consumer side
    def get_all(self, timeout: float = 0.5) -> list[Frame]:
        """All queued frames (oldest first); waits up to `timeout` for at least one."""
        with self._cv:
            if not self._q:
                self._cv.wait(timeout)
            out = list(self._q)
            self._q.clear()
            self._cv.notify_all()  # room in the queue again
        return out

    @property
    def done(self) -> bool:
        """End of the range reached and every frame handed to the consumer."""
        with self._cv:
            return self._eof and not self._q and self._seek_to is None

    def clock(self) -> float | None:
        """Video time being played now: the last released frame's time plus the time since,
        at most two frames ahead (so it stops when playback stalls). None when not playing
        in real time (paused, finished, seeking, or 'as fast as possible')."""
        if not self.realtime:
            return None
        with self._cv:
            ref = self._ref
            if ref is None or self._paused or self._seek_to is not None:
                return None
            dt = time.perf_counter() - ref[0]
            if self._eof and dt > 2 / self.nominal_fps:
                return None
        return ref[1] + min(dt, 2 / self.nominal_fps)

    @property
    def fps(self) -> float:
        """Frames produced per wall-clock second (recent)."""
        s = list(self._stamps)
        return (len(s) - 1) / (s[-1] - s[0]) if len(s) > 2 and s[-1] > s[0] else 0.0

    @property
    def start_time(self) -> float:
        return self.first / self.nominal_fps

    @property
    def end_time(self) -> float:
        return self.last / self.nominal_fps

    # ------------------------------------------------------------------ commands (any thread)
    def pause(self) -> None:
        with self._cv:
            self._paused = True
            self._cv.notify_all()

    def resume(self) -> None:
        with self._cv:
            self._paused = False
            self._cv.notify_all()

    def seek(self, t: float) -> None:
        """Continue from video time `t` (s in the source, clamped to the clip). Queued frames
        are discarded; frames after the seek carry a new `generation`."""
        with self._cv:
            self._seek_to = float(t)
            self._q.clear()
            self._cv.notify_all()
