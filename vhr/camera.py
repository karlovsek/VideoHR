"""Webcam capture on a background thread (OpenCV + DirectShow).

Every frame gets its capture time (time.perf_counter) the moment `read()` returns. Frames go
into a short queue. The consumer processes all of them for the signal and shows only the
newest one, so a slow analysis step costs display latency for a moment, not data. If the
consumer falls behind by more than the queue length, the oldest frames are dropped and counted.

All VideoCapture calls happen on the capture thread (VideoCapture is not thread-safe).
Settings requests from the UI are queued as commands.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


LOCK_VERIFY_S = 1.0  # how long after locking the image is compared with the auto image
LOCK_MAX_BRIGHTNESS_CHANGE = 0.20  # relative change of mean brightness that rejects the lock
LOCK_MAX_COLOUR_CHANGE = 0.08  # change of the R/G or B/G ratio that rejects the lock


def lock_changed_image(before_bgr: np.ndarray, after_bgr: np.ndarray) -> bool:
    """True if locking exposure/white balance visibly changed the image.

    Some drivers (e.g. the ThinkPad Integrated Camera) report a placeholder exposure value
    instead of the one auto exposure is using; "locking" to it can turn the image almost black.
    A good lock freezes the image as it was, so brightness and colour balance stay put."""
    b0, a0 = float(np.mean(before_bgr)), float(np.mean(after_bgr))
    if b0 <= 1:
        return False
    if abs(a0 - b0) / b0 > LOCK_MAX_BRIGHTNESS_CHANGE:
        return True
    g0, g1 = max(before_bgr[1], 1e-6), max(after_bgr[1], 1e-6)
    return bool(abs(before_bgr[2] / g0 - after_bgr[2] / g1) > LOCK_MAX_COLOUR_CHANGE or
                abs(before_bgr[0] / g0 - after_bgr[0] / g1) > LOCK_MAX_COLOUR_CHANGE)


@dataclass
class Frame:
    image: np.ndarray  # BGR
    t: float  # perf_counter at capture (camera) or video time in s (file, see filesource)
    seq: int
    generation: int = 0  # file sources: incremented by every seek


def list_cameras(max_probe: int = 4) -> list[tuple[int, str]]:
    """(index, name) of DirectShow cameras, in the order OpenCV's CAP_DSHOW numbers them."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        names = FilterGraph().get_input_devices()
        if names:
            return list(enumerate(names))
    except Exception:  # noqa: BLE001 - pygrabber/COM unavailable: fall back to probing
        pass
    found = []
    for i in range(max_probe):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            found.append((i, f"Camera {i}"))
        cap.release()
    return found


class Recorder:
    """Raw camera frames -> H.264 mp4 through ffmpeg (OpenCV mp4v fallback, without audio).

    Frames are encoded on a writer thread: a 2.7 MB pipe write per 720p frame would otherwise
    block the capture thread long enough for the driver to drop frames.
    audio: (source path, start s, duration s) muxes that part of a source file's audio."""

    def __init__(self, path: Path, w: int, h: int, fps: float, max_queue: int = 90,
                 audio: tuple[Path, float, float] | None = None):
        self.path = path
        self.dropped = 0
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        ffmpeg = shutil.which("ffmpeg")
        self._proc = self._cv = None
        if ffmpeg:
            from .video import audio_args
            self._proc = subprocess.Popen(
                [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
                 *(audio_args(*audio) if audio else []), "-c:v", "libx264",
                 "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            self._cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    def write(self, img: np.ndarray, block: bool = False) -> None:
        """Queue the frame. Non-blocking by default (a camera cannot wait: the frame is dropped
        and counted if the encoder falls behind); `block=True` waits instead (video files)."""
        if block:
            self._q.put(img)
            return
        try:
            self._q.put_nowait(img)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            img = self._q.get()
            if img is None:
                return
            try:
                if self._proc:
                    self._proc.stdin.write(memoryview(np.ascontiguousarray(img)))
                elif self._cv:
                    self._cv.write(img)
            except (BrokenPipeError, OSError):
                self._proc = None

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=60)
        if self._proc:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            self._proc.wait(timeout=60)
        if self._cv:
            self._cv.release()


class Camera(threading.Thread):
    """Owns a cv2.VideoCapture. Use `start()` (after `open()`), `get()` and `stop()`."""

    def __init__(self, index: int, width: int = 1280, height: int = 720, fps: float = 30.0,
                 queue_len: int = 30):
        super().__init__(name="camera", daemon=True)
        self.index, self.req = index, (width, height, fps)
        self._cap: cv2.VideoCapture | None = None
        self._q: deque[Frame] = deque(maxlen=queue_len)
        self._cv = threading.Condition()
        self._cmds: queue.Queue = queue.Queue()
        self._running = threading.Event()
        self._recorder: Recorder | None = None
        self.record_t0: float | None = None  # perf_counter of the first recorded frame
        self.size = (0, 0)
        self.nominal_fps = fps
        self.dropped = 0
        self.error: str | None = None
        self.messages: queue.Queue[str] = queue.Queue()
        self._seq = 0
        self._colour: deque[np.ndarray] = deque(maxlen=10)  # mean BGR of recent frames
        self._locked = False
        self._verify: tuple[float, np.ndarray] | None = None  # (deadline, BGR before lock)
        self._stamps: deque[float] = deque(maxlen=60)

    # ------------------------------------------------------------------ lifecycle
    def open(self) -> None:
        """Open the device on the calling thread and read one frame (raises RuntimeError)."""
        w, h, fps = self.req
        # Open-time parameters: ~1 s. Setting size/format after opening rebuilds the
        # DirectShow graph for every property (~1.2 s each).
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW, [
            cv2.CAP_PROP_FRAME_WIDTH, w, cv2.CAP_PROP_FRAME_HEIGHT, h,
            cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")])
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Camera {self.index} could not be opened. It may be used by another app, "
                "or camera access for desktop apps is off (Windows Settings > Privacy & "
                "security > Camera).")
        ok, img = cap.read()
        if not ok or img is None:
            cap.release()
            raise RuntimeError(f"Camera {self.index} opened but delivers no frames "
                               "(in use by another app?).")
        self._cap = cap
        self.size = (img.shape[1], img.shape[0])
        rep = cap.get(cv2.CAP_PROP_FPS)
        self.nominal_fps = rep if 5 <= rep <= 120 else fps

    def stop(self) -> None:
        self._running.clear()
        with self._cv:
            self._cv.notify_all()
        if self.is_alive():
            self.join(timeout=3)
        self._close_recorder()
        if self._cap is not None:
            if self._locked:  # the driver keeps manual settings for every app: give auto back
                self._unlock()
            self._cap.release()
            self._cap = None

    def run(self) -> None:
        self._running.set()
        cap = self._cap
        fails = 0
        while self._running.is_set():
            self._do_commands()
            ok, img = cap.read()
            t = time.perf_counter()
            if not ok or img is None:
                fails += 1
                if fails > 30:
                    self.error = "Camera stopped delivering frames (unplugged or taken by another app?)."
                    break
                time.sleep(0.01)
                continue
            fails = 0
            self._seq += 1
            self._stamps.append(t)
            self._colour.append(img[::16, ::16].reshape(-1, 3).mean(axis=0))
            if self._verify is not None and t >= self._verify[0]:
                self._check_lock()
            with self._cv:
                if len(self._q) == self._q.maxlen:
                    self.dropped += 1
                self._q.append(Frame(img, t, self._seq))
                self._cv.notify()
            if self._recorder:
                if self.record_t0 is None:
                    self.record_t0 = t
                self._recorder.write(img)
        with self._cv:
            self._cv.notify_all()

    # ------------------------------------------------------------------ consumer side
    def get_all(self, timeout: float = 0.5) -> list[Frame]:
        """All queued frames (oldest first); waits up to `timeout` for at least one."""
        with self._cv:
            if not self._q:
                self._cv.wait(timeout)
            out = list(self._q)
            self._q.clear()
        return out

    @property
    def fps(self) -> float:
        s = list(self._stamps)
        return (len(s) - 1) / (s[-1] - s[0]) if len(s) > 2 and s[-1] > s[0] else 0.0

    # ------------------------------------------------------------------ commands (UI thread)
    def request_settings_dialog(self) -> None:
        self._cmds.put(("settings",))

    def request_lock(self, lock: bool) -> None:
        self._cmds.put(("lock", lock))

    def start_recording(self, path: Path) -> None:
        self._cmds.put(("record", path))

    def _do_commands(self) -> None:
        while True:
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                return
            if cmd[0] == "settings":
                self._cap.set(cv2.CAP_PROP_SETTINGS, 1)  # DirectShow driver property page
            elif cmd[0] == "lock":
                self.messages.put(self._lock(cmd[1]))
            elif cmd[0] == "record":
                w, h = self.size
                self._recorder = Recorder(cmd[1], w, h, self.nominal_fps)

    def _unlock(self) -> tuple[bool, bool]:
        a = self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        b = self._cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        self._locked = False
        return a, b

    def _check_lock(self) -> None:
        """Called LOCK_VERIFY_S after locking: undo the lock if it changed the image."""
        before = self._verify[1]
        self._verify = None
        after = np.mean(list(self._colour)[-5:], axis=0)
        if lock_changed_image(before, after):
            self._unlock()
            self.messages.put(
                f"Camera: exposure lock changed the image (brightness {before.mean():.0f} -> "
                f"{after.mean():.0f}); this camera's driver does not support it - kept auto exposure")

    def _lock(self, lock: bool) -> str:
        """Fix exposure and white balance at their current auto values (DirectShow: 0.25 =
        manual, 0.75 = auto). Drivers differ: the image is compared before and after
        (`_check_lock`) and the lock is undone if it changed. Reports what was accepted."""
        cap = self._cap
        if not lock:
            a, b = self._unlock()
            return f"Auto exposure {'on' if a else 'unchanged'}, auto white balance {'on' if b else 'unchanged'}"
        if self._colour:
            self._verify = (time.perf_counter() + LOCK_VERIFY_S,
                            np.mean(list(self._colour)[-5:], axis=0))
        exp = cap.get(cv2.CAP_PROP_EXPOSURE)
        wb = cap.get(cv2.CAP_PROP_WB_TEMPERATURE)
        a = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        if a and exp:
            cap.set(cv2.CAP_PROP_EXPOSURE, exp)
        b = cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        if b and wb > 0:
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb)
        self._locked = a or b
        parts = [f"exposure {'locked' if a else 'not supported by driver'}",
                 f"white balance {'locked' if b else 'not supported by driver'}"]
        return "Camera: " + ", ".join(parts)

    def _close_recorder(self) -> None:
        if self._recorder:
            self._recorder.close()
            self._recorder = None
