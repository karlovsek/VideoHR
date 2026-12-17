"""Sound playback for saved videos in the desktop app, kept in sync with the video picture.

The video (`vhr.filesource.FileSource`) is paced by the wall clock and may slow down, pause or
jump. So the sound does not run on its own clock: the output callback asks the source for the
video time being shown (`FileSource.clock()`) and plays the samples for that time. A small
offset is ignored; a larger one is corrected by skipping samples or inserting silence, and a
jump (seek) restarts the decoder at the new position. When the video cannot keep up with real
time, the sound therefore stutters along with it instead of running ahead.

Audio is decoded by ffmpeg in a background thread, about a second ahead of the picture.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from collections.abc import Callable

import numpy as np

RATE = 48000
CHANNELS = 2
TOLERANCE_S = 0.06  # A/V offset that is left alone (smaller corrections would click)
RESTART_S = 0.5  # offset beyond which the decoder restarts at the video position
AHEAD_S = 1.5  # decoded audio kept ahead of the picture
LOW_S = 1.0  # refill the buffer when it holds less than this
CHUNK = RATE // 20  # 50 ms per read


class AudioPlayer:
    """Plays the audio track of `path` following `clock()` (video time in s, or None while
    the video is paused, finished or not playing). Use `start()`, `stop()`, `muted`."""

    def __init__(self, path, clock: Callable[[], float | None]):
        self.path, self.clock = str(path), clock
        self.muted = False
        self._lock = threading.Lock()
        self._buf = np.zeros((0, CHANNELS), np.int16)
        self._t: float | None = None  # video time of the first sample in _buf
        self._want: float | None = None  # restart the decoder here
        self._eof = False
        self._running = threading.Event()
        self._wake = threading.Condition(self._lock)
        self._proc: subprocess.Popen | None = None
        self._stream = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Open the default output device (raises RuntimeError with a readable message)."""
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found: no sound")
        try:
            import sounddevice as sd
            self._stream = sd.OutputStream(samplerate=RATE, channels=CHANNELS, dtype="int16",
                                           blocksize=RATE // 50, callback=self._callback)
        except Exception as exc:  # noqa: BLE001 - no PortAudio / no output device
            raise RuntimeError(f"No sound output: {exc}") from exc
        self._running.set()
        self._thread = threading.Thread(target=self._reader, name="audio-player", daemon=True)
        self._thread.start()
        self._stream.start()

    def stop(self) -> None:
        self._running.clear()
        with self._wake:
            self._wake.notify_all()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
        self._kill()
        if self._thread is not None:
            self._thread.join(timeout=2)

    # ------------------------------------------------------------------ output side
    def _callback(self, outdata, frames, time_info, status) -> None:  # PortAudio thread
        target = None
        try:
            target = self.clock()
            if target is not None:  # the samples written now are heard after the latency
                target += max(float(time_info.outputBufferDacTime - time_info.currentTime), 0.0)
        except Exception:  # noqa: BLE001
            pass
        self.fill(outdata, None if self.muted else target)

    def fill(self, out: np.ndarray, target: float | None) -> None:
        """Write the samples for video time `target` into `out` ((n, CHANNELS) int16);
        silence if `target` is None or the audio is not decoded yet."""
        out.fill(0)
        if target is None:
            return
        n = len(out)
        with self._lock:
            if self._t is None:
                self._request(target)
                return
            if self._want is not None:  # decoder restarting: wait for it
                return
            off = self._t - target  # > 0: the audio is ahead of the picture
            have = len(self._buf)
            end = self._t + have / RATE
            far_ahead = off > RESTART_S  # e.g. a jump back
            past_buffer = off < -RESTART_S and target >= end  # e.g. a jump forward
            if far_ahead or past_buffer:
                if not (self._eof and past_buffer):  # past the end of the sound: stay silent
                    self._request(target)
                return
            start = 0
            if off > TOLERANCE_S:  # audio ahead: silence until the picture catches up
                start = min(int(round(off * RATE)), n)
            elif off < -TOLERANCE_S:  # audio behind: skip to the picture
                skip = min(int(round(-off * RATE)), have)
                self._buf = self._buf[skip:]
                self._t += skip / RATE
                have -= skip
            k = min(n - start, have)
            if k > 0:
                out[start:start + k] = self._buf[:k]
                self._buf = self._buf[k:]
                self._t += k / RATE
            if len(self._buf) < LOW_S * RATE:
                self._wake.notify_all()  # the decoder may read again

    def _request(self, t: float) -> None:  # with the lock held
        self._want = max(t, 0.0)
        self._buf = self._buf[:0]
        self._wake.notify_all()

    # ------------------------------------------------------------------ decoder side
    def push(self, samples: np.ndarray) -> None:
        """Append decoded samples (tests use it instead of the decoder)."""
        with self._lock:
            self._append(samples)

    def _append(self, samples: np.ndarray) -> None:  # with the lock held
        self._buf = np.concatenate([self._buf, samples.reshape(-1, CHANNELS)])

    def _kill(self) -> None:
        p, self._proc = self._proc, None
        if p is not None:
            try:
                p.kill()
                p.wait(timeout=2)
            except Exception:  # noqa: BLE001
                pass

    def _reader(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        while self._running.is_set():
            with self._wake:
                want = self._want
                if want is None and (self._proc is None or self._eof
                                     or len(self._buf) >= AHEAD_S * RATE):
                    self._wake.wait(0.1)
                    continue
            if want is not None:
                self._kill()
                self._proc = subprocess.Popen(
                    [ffmpeg, "-loglevel", "error", "-ss", f"{want:.3f}", "-i", self.path,
                     "-vn", "-ac", str(CHANNELS), "-ar", str(RATE), "-f", "s16le", "-"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                with self._lock:
                    if self._want == want:
                        self._want = None
                    self._t, self._eof = want, False
                    self._buf = self._buf[:0]
            proc = self._proc
            if proc is None:
                continue
            data = proc.stdout.read(CHUNK * CHANNELS * 2)
            with self._lock:
                if proc is not self._proc or self._want is not None:
                    continue  # restarted meanwhile: these samples belong to the old position
                if not data:
                    self._eof = True
                    continue
                self._append(np.frombuffer(data[:len(data) - len(data) % (CHANNELS * 2)], np.int16))
