"""VideoHR Live - native Windows desktop app for live webcam heart rate and arousal.

Run: python live_app.py   (packaged: "VideoHR Live.exe", see build_live.ps1)

The source is a webcam (vhr.camera.Camera) or a saved video (vhr.filesource.FileSource, same
interface, frames stamped with video time); the worker does not care which.

Threads
-------
source thread      camera: cv2.VideoCapture (DirectShow) -> timestamped frame queue (+ recording)
                   file: decode -> frame queue, paced to real time or as fast as possible
audio              camera: microphone (PortAudio callback) -> AudioBuffer, same clock as frames
                   file: the video's audio track, decoded once in a background thread
processing thread  FaceTracker (+ HandTracker when "Track hands" is on) on every frame ->
                   LiveAnalyzer.add; tick() once per second;
                   overlay drawn on the newest frame only (file export: on every frame)
UI thread (Qt)     paints the newest frame and the side panel; never blocks on analysis

NOT a lie detector: arousal is physiological activation relative to this session's baseline.
"""

from __future__ import annotations

import ctypes
import datetime
import json
import math
import os
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QFont, QIcon, QImage, QPainter,
                           QPainterPath, QPalette, QPen, QPixmap)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy,
                               QSlider, QTextBrowser, QVBoxLayout, QWidget)

from vhr.config import METHODS, OUTPUT_DIR
from vhr.report import fmt_ts

APP_NAME = "VideoHR Live"
RESOLUTIONS = {"640 x 480": (640, 480), "1280 x 720": (1280, 720), "1920 x 1080": (1920, 1080)}
TARGET_FACE_PX = 320  # landmarks + skin colour: scale frames so the face is ~this wide
MIN_ANALYSIS_W = 640
DISPLAY_MAX_W = 1280  # initial preview size before the view reports its size
FRAME_TIMEOUT_S = 0.5  # resend a frame if the UI has not painted the previous one by then
PULSE_VIEW_HZ = 4.0  # side-panel pulse-map picture updates per second
PULSE_VIEW_PX = 140  # fits beside the heart rate in the side panel
PULSE_MAP_HELP = ("Pulse map: how clearly each spot of the face pulses at the shown heart rate. "
                  "Blue = little pulse, red = clear pulse. Blue areas usually come from hair, "
                  "a beard, shadow, glare, the face edge or movement (the mouth while talking): "
                  "aim the light at the face and keep hair off the forehead. It shows signal "
                  "quality, not emotions; this is not a lie detector.")
HANDS_HELP = ("Also measure the pulse on a hand held still, palm towards the camera. It is a "
              "second, independent reading of the same heart: when face and hand agree, "
              "confidence rises; when they clearly differ, it falls. The heart rate shown stays "
              "the face's. Costs extra CPU (a second model on every frame). Not a lie detector.")
HAND_EVERY = 2  # run the hand model on every Nth frame (ROI colour is measured on every frame)
DARK_SKIN = 70.0  # mean skin brightness (0-255) below which the pulse signal drowns in noise
SMALL_FACE = 0.15  # face narrower than this share of the frame: ask to move closer
LOCK_AFTER_S = 2.0  # let auto exposure settle before locking it
TREND_S = 120
FILE_ITEM = -2  # source dropdown: data of the "Video file..." entry
FILE_ENTRY = "Video file..."
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv")
VIDEO_FILTER = f"Videos ({' '.join('*' + e for e in VIDEO_EXTS)});;All files (*)"
SPEEDS = {"Real time": True, "As fast as possible": False}
QUALITY_TIPS = {  # keys = vhr.camera.REC_QUALITY
    "Lossless": "Bit-exact colours, best for later pulse analysis. Very large files "
                "(~2 GB per minute at 720p); some players cannot play them.",
    "Near-lossless": "Every frame coded on its own (no skip blocks), so the pulse survives. "
                     "~200 MB per minute at 720p; plays everywhere. Recommended.",
    "Compact": "Small files for watching. Static skin areas are compressed away, which also "
               "removes most of the pulse signal.",
}

METHOD_TIPS = {
    "POS": "Best choice (default). Most robust to head movement and lighting changes.",
    "CHROM": "Second opinion. Similar to POS; can do slightly better under coloured or warm light.",
    "GREEN": "Baseline only. Works just with good light and a perfectly still face.",
}

METHOD_HELP = """
## Which rPPG method should I use?

All three read the pulse from tiny colour changes of the skin (well under 1 % per heartbeat).
They differ in how they separate that pulse from everything else that changes the colour:
head movement, lighting flicker, auto exposure, shadows.

| Method | Use it when | Robustness to movement | Robustness to light changes |
|---|---|---|---|
| **POS** (recommended) | always, as the default | best | best |
| **CHROM** | as a second opinion, or under warm / coloured light | good | good |
| **GREEN** | only for comparison, with a still face and bright even light | poor | poor |

### POS - Plane-Orthogonal-to-Skin (Wang et al., 2017)
Projects the colour signal onto a plane that is orthogonal to the skin tone, so brightness
changes (head moves toward a lamp, shadows, auto exposure) largely cancel out while the pulse
remains. It makes no assumption about the skin tone, which makes it the most robust classical
method across people and cameras. **Start with POS and only switch if it gives no reliable values.**

### CHROM - Chrominance (de Haan & Jeanne, 2013)
Builds two colour-difference signals with a fixed, standardised skin-tone model and combines
them so that intensity and specular (shiny-skin) changes cancel. In practice it performs close to
POS. Because it relies on a fixed skin-tone model, it can be a little better or worse than POS
depending on the light colour - try it when POS stays unreliable under warm or coloured light.

### GREEN - green channel (Verkruysse et al., 2008)
Uses only the green channel, where blood absorbs light most strongly. It does nothing to
remove motion or lighting changes, so any movement, talking or flicker swamps the pulse. It is
kept as a baseline to show how much POS/CHROM improve on it.

### More important than the method
The method matters less than the recording conditions. For a reliable reading:
- **Light the face from the front** (lamp or window facing you); avoid dim, coloured or flickering light.
- **Fill the frame** - sit close enough that the face is large in the image.
- **Sit still, face the camera**, keep hands and hair away from forehead and cheeks.
- Switch off camera effects (background blur, Windows Studio Effects, beauty filters).
  **Lock exposure & white balance** helps only if your camera's driver supports it; if the
  image changes when it locks, the app switches back to auto by itself.

Watch the **confidence** value: below 40 % the heart rate is shown in grey and should not be
interpreted, whatever the method. If you want to compare methods, run the same conditions with
each and keep the one with the higher average confidence (shown in the session summary).

### Saved videos
Choose **Video file...** as the source (or drop a video onto the window) to analyse a recording
with the same overlay. Video compression works against rPPG: encoders throw away exactly the
small, slow colour changes the pulse consists of, and YouTube or messenger copies are compressed
hard. Expect lower confidence than with a live webcam, especially for small faces, dark footage or
low bit rates. Original camera files work best. Jumping with the position slider restarts the
analysis from the new position (10 s until the first heart rate, 60 reliable seconds until the
arousal baseline is ready); the report covers the part played since the last jump.
"""

HAND_COLOR = "#28d2e6"  # hand pulse channel (= render COL["hand"])
HAND_AGREE_SHOW = 5.0  # |face - hand| BPM shown as agreeing (= vhr.live.HAND_AGREE_SHOW)
LABEL_COLORS = {"Calm": "#5ac878", "Elevated": "#fabe28", "High": "#eb3c3c",
                "Unreliable": "#969696", "Calibrating": "#78aac8"}


# =========================================================================== processing
HINTS = {  # cause: (live webcam: what the user can change, video file: what the footage has)
    "no_face": ("No face found - face the camera", "No face found in this frame"),
    "dark": ("Face too dark - add light in front of you (lamp or window facing you)",
             "Face dark in this video - weak pulse signal"),
    "hidden": ("Part of the face hidden or turned away - face the camera, keep hands off the face",
               "Part of the face hidden or turned away"),
    "small": ("Face small in the image - move closer to the camera",
              "Face small in the image - weak pulse signal"),
    "motion": ("Head moving a lot - sit still for a steadier reading",
               "Head moving a lot - values less steady"),
}


HAND_HINTS = {  # hand channel causes, checked after the face ones (same (live, file) pairs)
    "covers": ("Hand covers the face - move it away", "Hand covers the face"),
    "moving": ("Hold your hand still, palm to the camera", "Hand is moving - hand pulse paused"),
    "back": ("Turn your palm to the camera", "Back of the hand towards the camera"),
    "edge": ("Turn your palm to the camera", "Hand seen edge-on"),
}


def capture_hint(m, st, file_mode: bool = False, hand=None) -> str | None:
    """What limits the signal right now (None = nothing to say). Live: what the user can
    change. Video file (`file_mode`): describes the footage, since nothing can be changed.
    `hand`: the newest vhr.hands.HandMeasure (hand tracking on), hinted after the face."""
    if st is not None and st.low_fps:
        return f"Frame rate too low for pulse ({st.input_fps:.0f} fps < 15) - values unreliable"
    if m is None:
        cause = "no_face"
    elif np.isfinite(m.rgb).any() and np.nanmean(m.rgb) < DARK_SKIN:
        cause = "dark"
    elif np.isnan(m.rgb).any():
        cause = "hidden"
    elif m.bbox[2] - m.bbox[0] < SMALL_FACE:
        cause = "small"
    elif st is not None and st.motion > 0.5:
        cause = "motion"
    else:
        return _hand_hint(st, hand, file_mode)
    return HINTS[cause][file_mode]


def _hand_hint(st, hand, file_mode: bool) -> str | None:
    if hand is None:
        return None
    if hand.covers_face:
        cause = "covers"
    elif st is not None and st.hand_status == "hand moving":
        cause = "moving"
    elif hand.palm_facing is False:
        cause = "back"
    elif hand.palm_facing is None:
        cause = "edge"
    else:
        return None
    return HAND_HINTS[cause][file_mode]


def analysis_widths(frame_w: int, face_frac: float | None, current: int | None) -> tuple[int, int]:
    """(analysis width, detection width) for a frame.

    Skin colour needs pixels: a face 12 % of a 1280 px frame is only 77 px wide at 640 px,
    which gives a weak pulse signal. Small faces are therefore analysed at full resolution
    (cheap: the crop and the ROIs are small), large faces are scaled down to ~TARGET_FACE_PX
    (a full-res close-up costs ~2x more for no gain). 25 % hysteresis avoids flip-flopping.
    The face detector runs at 320 px (8 ms vs 14 ms at 640) while the face is >= 32 px
    wide there, which YuNet still finds reliably."""
    if face_frac is None or face_frac <= 0:
        want = current or frame_w
    else:
        want = min(frame_w, max(MIN_ANALYSIS_W, int(TARGET_FACE_PX / face_frac)))
    if current and abs(want - current) / current < 0.25:
        want = current
    det = 320 if face_frac is not None and face_frac * 320 >= 32 else 640
    return want, min(det, want)



@dataclass
class SessionSpec:
    """What a session analyses: a camera (index, size) or a video file (path, clip, speed)."""
    cam_index: int = -1
    size: tuple[int, int] = (1280, 720)
    file: Path | None = None
    start: str | None = None  # "mm:ss", seconds or None
    end: str | None = None
    realtime: bool = True
    export: bool = False  # file only: save annotated.mp4 with the source audio
    sound: bool = True  # file only: play the video's sound (real-time playback)
    mic: int | None = None  # camera only: microphone device index (None = no voice analysis)
    analyse: bool = True  # camera only: False = record only (no face tracking, no report)
    cam_name: str = ""
    mic_name: str = ""

    @property
    def is_file(self) -> bool:
        return self.file is not None


class _Segment:
    """Analysis state of one continuous stretch of input. A file session starts a new segment
    after every seek, so the analysis never sees time jump backwards."""

    def __init__(self, method: str, hands: bool = False):
        from vhr.live import LiveAnalyzer
        from vhr.render import Overlay
        self.analyzer = LiveAnalyzer(method, hands=hands)
        self.overlay = Overlay(self.analyzer.overlay_data(), fps=1.0, first=0)
        self.export_overlay = Overlay(self.analyzer.overlay_data(), fps=1.0, first=0)
        self.aw: int | None = None
        self.last_m = None
        self.last_hand = None  # vhr.hands.HandMeasure of the newest frame (hand tracking on)
        self.last_tick = -math.inf
        self.t_first: float | None = None


class LiveWorker(QThread):
    frame_ready = Signal(QImage)
    pulse_view = Signal(QImage)  # face picture with the pulse map, <= PULSE_VIEW_HZ
    state_ready = Signal(object)  # LiveState
    stats_ready = Signal(dict)
    source_ready = Signal(float, float)  # file sessions: clip start and end (s in the video)
    message = Signal(str)
    failed = Signal(str)
    finished_session = Signal(object)  # dict with out_dir, summary_md, files or None

    def __init__(self, spec: SessionSpec, method: str, lock: bool, record: bool, mirror: bool,
                 out_root: Path, quality: str = "Near-lossless", hands: bool = False,
                 hand_every: int = HAND_EVERY):
        super().__init__()
        self.hands, self.hand_every = hands, hand_every  # hand pulse channel (default off)
        self.spec, self.method, self.out_root = spec, method, out_root
        file = spec.is_file
        self.lock, self.record, self.mirror = lock and not file, record and not file, mirror and not file
        self.quality = quality
        self._stop = threading.Event()
        self._frame_busy = threading.Event()  # UI has not painted the last frame yet
        self.camera = None  # the frame source (vhr.camera.Camera or vhr.filesource.FileSource)
        self.view_size = (DISPLAY_MAX_W, 720)
        self._frame_sent = 0.0
        self._pulse_sent = 0.0
        self.pulse_overlay = False  # draw the pulse map on the preview (never into files)
        self._sound_on = spec.sound
        self.player = None  # vhr.player.AudioPlayer: file sessions in real time

    def stop(self) -> None:
        self._stop.set()

    def frame_consumed(self) -> None:
        self._frame_busy.clear()

    def open_camera_settings(self) -> None:
        if self.camera is not None and not self.spec.is_file:
            self.camera.request_settings_dialog()

    def set_mirror(self, on: bool) -> None:
        self.mirror = on and not self.spec.is_file

    def set_pulse_overlay(self, on: bool) -> None:
        self.pulse_overlay = on

    def set_view_size(self, w: int, h: int) -> None:
        """Target size of the preview: frames are scaled here (OpenCV releases the GIL),
        so the UI thread only blits them."""
        self.view_size = (max(w, 16), max(h, 16))

    # ------------------------------------------------------------------ file playback
    def set_paused(self, paused: bool) -> None:
        src = self.camera
        if src is not None and self.spec.is_file:
            src.pause() if paused else src.resume()

    def seek(self, t: float) -> None:
        if self.camera is not None and self.spec.is_file:
            self.camera.seek(t)

    def set_sound(self, on: bool) -> None:
        self._sound_on = on
        if self.player is not None:
            self.player.muted = not on

    def _make_source(self):
        sp = self.spec
        if sp.is_file:
            from vhr.filesource import FileSource
            return FileSource(sp.file, sp.start, sp.end, realtime=sp.realtime)
        from vhr.camera import Camera
        return Camera(sp.cam_index, *sp.size)

    def run(self) -> None:  # noqa: C901 - linear session flow
        if not self.spec.analyse and not self.spec.is_file:
            self._run_record_only()
            return
        import cv2

        from vhr import audio as audio_mod
        from vhr import resp
        from vhr.camera import Recorder
        from vhr.config import run_dir
        from vhr.face import FaceTracker
        from vhr.video import resize_to_width

        sp, file = self.spec, self.spec.is_file
        t_begin = time.perf_counter()
        self.message.emit("Opening video and loading face model..." if file
                          else "Opening camera and loading face model...")
        # The face model loads while the source opens (each takes ~1-2 s).
        model: dict = {}

        def load_model():
            try:
                model["tracker"] = FaceTracker(blinks=True, patches=True)  # + pulse map
                if self.hands:
                    from vhr.hands import HandTracker
                    model["hands"] = HandTracker(every=self.hand_every)
            except Exception as exc:  # noqa: BLE001 - model missing / download failed
                model["error"] = exc
        loader = threading.Thread(target=load_model, daemon=True)
        loader.start()
        cam = self._open_source()
        loader.join()
        if cam is None or "error" in model:
            for k in ("tracker", "hands"):
                if k in model:
                    model[k].close()
        if cam is None:
            return
        if "error" in model:
            cam.stop()
            self.failed.emit(f"Face model could not be loaded: {model['error']}")
            self.finished_session.emit(None)
            return
        tracker = model["tracker"]
        hand_tracker = model.get("hands")
        self.camera = cam
        out_dir = run_dir(self.out_root, sp.file.stem if file else "webcam")
        seg = _Segment(self.method, self.hands)

        cam.start()
        started = datetime.datetime.now().isoformat(timespec="seconds")
        if self.record:
            out_dir.mkdir(parents=True, exist_ok=True)
            cam.start_recording(out_dir / "recording.mp4", self.quality)
        if file and sp.realtime:
            self._start_player(cam)
        if file:
            self.source_ready.emit(cam.start_time, cam.end_time)
            self.message.emit(f"{sp.file.name}: {cam.size[0]}x{cam.size[1]}, "
                              f"{cam.nominal_fps:.1f} fps, {cam.end_time - cam.start_time:.0f} s "
                              f"(ready in {time.perf_counter() - t_begin:.1f} s)")
        else:
            self.message.emit(f"Camera {cam.size[0]}x{cam.size[1]} running "
                              f"(ready in {time.perf_counter() - t_begin:.1f} s)")
        t0 = 0.0 if file else None  # analysis time = video time (file) or time since start
        locked = False
        proc_times: deque[float] = deque(maxlen=60)
        speed_pts: deque[tuple[float, float]] = deque(maxlen=60)  # (wall, video time)
        last_stats = 0.0
        frame_ms_max = tick_ms = 0.0
        max_batch = 0
        generation = 0
        writer = None  # file export: Recorder of annotated frames (+ source audio)
        export_path = out_dir / "annotated.mp4"
        reached_end = False
        prev_gray = None  # previous analysis frame (grey) for the chest-motion optical flow

        # ---- audio for the voice channel: the file's own track, or the microphone
        audio: dict = {}  # "buf": AudioBuffer once available
        mic = None
        audio_src = "none"
        if file:
            def load_audio():
                buf = audio_mod.load_file_audio(sp.file, cam.start_time, cam.end_time)
                if buf is None:
                    self.message.emit("The video has no audio track - voice is not analysed")
                    return
                audio["buf"] = buf
            threading.Thread(target=load_audio, name="audio-load", daemon=True).start()
            audio_src = "video audio track"
        else:
            mic = self._start_mic(out_dir if self.record else None, analyse=True)
            if mic is not None:
                audio["buf"] = mic.buffer
                audio_src = "microphone"

        def tick(t_now: float) -> None:
            nonlocal tick_ms
            seg.last_tick = t_now
            a = time.perf_counter()
            st = seg.analyzer.tick()
            tick_ms = 1000 * (time.perf_counter() - a)
            if st is not None:
                seg.overlay.d = seg.export_overlay.d = seg.analyzer.overlay_data()
                self.state_ready.emit(st)

        def close_writer(discard: bool) -> None:
            nonlocal writer
            if writer is not None:
                writer.close()
                writer = None
                if discard:
                    export_path.unlink(missing_ok=True)

        rec_failed = False  # a recording error is reported once; the analysis goes on
        try:
            while not self._stop.is_set():
                frames = cam.get_all(0.5)
                if cam.error:
                    self.failed.emit(cam.error)
                    break
                if self.record and cam.recorder.error and not rec_failed:
                    rec_failed = True
                    self.failed.emit(f"Recording stopped: {rec.error}")
                if not frames:
                    if file and cam.done:
                        reached_end = True
                        break
                    continue
                if t0 is None:
                    t0 = frames[0].t
                    if "buf" in audio and not file:
                        audio["buf"].offset = t0  # mic stamps perf_counter, analysis t = f.t - t0
                if "buf" in audio and seg.analyzer.audio is None:
                    seg.analyzer.audio = audio["buf"]
                for f in frames:  # every frame feeds the signal
                    if f.generation != generation:  # seek: start a fresh analysis
                        generation = f.generation
                        seg = _Segment(self.method, self.hands)
                        seg.analyzer.audio = audio.get("buf")
                        prev_gray = None
                        tracker.reset()
                        if hand_tracker is not None:
                            hand_tracker.reset()
                        close_writer(discard=True)
                        speed_pts.clear()
                        self.state_ready.emit(None)
                    a = time.perf_counter()
                    face_frac = (None if seg.last_m is None
                                 else float(seg.last_m.bbox[2] - seg.last_m.bbox[0]))
                    seg.aw, dw = analysis_widths(f.image.shape[1], face_frac, seg.aw)
                    small, _ = resize_to_width(f.image, seg.aw)
                    det, _ = resize_to_width(small, dw)
                    t = f.t - t0
                    seg.last_m = tracker.process(small, det, int(t * 1000))
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    chest = (resp.chest_motion(prev_gray, gray, seg.last_m.bbox)
                             if seg.last_m is not None and prev_gray is not None
                             and prev_gray.shape == gray.shape else math.nan)
                    prev_gray = gray
                    if hand_tracker is not None:  # independent of the face (also without one)
                        seg.last_hand = hand_tracker.process(
                            small, None if seg.last_m is None else seg.last_m.bbox, int(t * 1000))
                    seg.analyzer.add(t, seg.last_m, chest, hand=seg.last_hand)
                    if seg.t_first is None:
                        seg.t_first = t
                    now = time.perf_counter()
                    proc_times.append(now)
                    speed_pts.append((now, t))
                    frame_ms_max = max(frame_ms_max, 1000 * (now - a))
                    if file:
                        if t - seg.last_tick >= 1.0:
                            tick(t)
                        if sp.export:
                            if writer is None:
                                out_dir.mkdir(parents=True, exist_ok=True)
                                # writes block, so 1 s of buffer is enough (8 frames
                                # measured ~10 % slower, 90 frames hold ~250 MB at 720p)
                                writer = Recorder(export_path, *cam.size, cam.nominal_fps,
                                                  max_queue=30,
                                                  audio=(sp.file, t, cam.end_time - t))
                            # only the newest frame is used again (for the preview)
                            img = f.image.copy() if f is frames[-1] else f.image
                            writer.write(self._annotate(img, t, seg.last_m, seg.analyzer,
                                                        seg.export_overlay,
                                                        hand=seg.last_hand), block=True)
                newest = frames[-1]
                t_now = newest.t - t0

                locked = self._camera_upkeep(cam, t_now, locked)

                if not file and t_now - seg.last_tick >= 1.0:
                    tick(t_now)
                if len(seg.analyzer.recent_boxes) < 15:
                    # pick the panel corner once the face position is known
                    seg.overlay._corner = seg.export_overlay._corner = None

                # ---- display: newest frame only, skipped while the UI is still painting
                if (not self._frame_busy.is_set()
                        or time.perf_counter() - self._frame_sent > FRAME_TIMEOUT_S):
                    self._emit_frame(newest, t_now, seg)
                if time.perf_counter() - self._pulse_sent >= 1.0 / PULSE_VIEW_HZ:
                    self._emit_pulse_view(newest, seg)

                now = time.perf_counter()
                if now - last_stats >= 0.5:
                    last_stats = now
                    pt = list(proc_times)
                    stats = {
                        "file": file, "cam_fps": cam.fps,
                        "proc_fps": (len(pt) - 1) / (pt[-1] - pt[0]) if len(pt) > 2 else 0.0,
                        "latency_ms": 1000 * (now - newest.t) if not file else 0.0,
                        "dropped": cam.dropped, "session_s": t_now - (seg.t_first or 0.0),
                        "face": seg.last_m is not None, "frame_ms_max": frame_ms_max,
                        "tick_ms": tick_ms, "batch": max_batch}
                    if file:
                        sw = list(speed_pts)
                        dw_ = sw[-1][0] - sw[0][0] if len(sw) > 2 else 0.0
                        stats.update(
                            position_s=t_now, end_s=cam.end_time, video_fps=cam.nominal_fps,
                            speed=(sw[-1][1] - sw[0][1]) / dw_ if dw_ > 0 else 0.0)
                    elif self.record:
                        stats["rec"] = self._rec_stats(cam)
                    self.stats_ready.emit(stats)
                    frame_ms_max, max_batch = 0.0, 0
                max_batch = max(max_batch, len(frames))
        except Exception as exc:  # noqa: BLE001 - keep the app alive, report the error
            self.failed.emit(f"Processing error: {exc}")
        finally:
            if mic is not None:
                mic.stop()
            if self.player is not None:
                self.player.stop()
                self.player = None
            cam.stop()
            tracker.close()
            if hand_tracker is not None:
                hand_tracker.close()
            self.camera = None
            try:
                close_writer(discard=False)
            except Exception as exc:  # noqa: BLE001
                self.failed.emit(f"Annotated video could not be finished: {exc}")

        # ---- recording: sound and recording.json, also when no report follows
        rec_fin = self._finish_recording(cam, mic, out_dir, started) if self.record else None

        # ---- reports
        result = None
        analyzer = seg.analyzer
        if analyzer.ready:
            self.message.emit("Writing session report...")
            try:
                if file:
                    meta = {"source": "file", "source_name": sp.file.name,
                            "resolution": f"{cam.size[0]}x{cam.size[1]}",
                            "video_fps": round(cam.nominal_fps, 3),
                            "playback": "real time" if sp.realtime else "as fast as possible",
                            "processing_s": round(time.perf_counter() - t_begin, 1),
                            "reached_end": reached_end}
                    title = sp.file.stem[:80]
                else:
                    meta = {"camera_index": sp.cam_index,
                            "resolution": f"{cam.size[0]}x{cam.size[1]}",
                            "frames_dropped": cam.dropped}
                    title = None
                meta["audio_source"] = audio_src if "buf" in audio else "none"
                if self.hands:
                    meta["hand_tracking"] = f"on (model every {self.hand_every}. frame)"
                summary, md, files = analyzer.finalize(out_dir, meta, title=title)
                if export_path.exists():
                    files["annotated"] = export_path
                result = {"out_dir": out_dir, "summary_md": md, "files": files}
            except Exception as exc:  # noqa: BLE001
                self.failed.emit(f"Report could not be written: {exc}")
        else:
            export_path.unlink(missing_ok=True)
            self.message.emit("Session shorter than 10 s - no report written"
                              + (" (the recording is saved)" if rec_fin else ""))
        self.finished_session.emit(self._session_result(result, rec_fin, out_dir))

    @staticmethod
    def _annotate(img, t_now, m, analyzer, overlay, footer=None, mirror=False, hand=None):
        """Draw the overlay for face measurement `m` (and hand measurement `hand`, hand
        tracking on) onto `img` (in place, returned)."""
        bbox = polys = None
        if m is not None:
            bbox, polys = m.bbox, m.polys
            if mirror:
                bbox = np.array([1 - bbox[2], bbox[1], 1 - bbox[0], bbox[3]])
                polys = polys.copy()
                polys[:, 0] = 1 - polys[:, 0]
        st = analyzer.last
        label = st.label if st else ("Calibrating" if m is not None else "Unreliable")
        if hand is not None and mirror:
            import dataclasses
            hp = hand.polys.copy()
            hp[:, 0] = 1 - hp[:, 0]
            hb = hand.bbox
            hand = dataclasses.replace(hand, polys=hp,
                                       bbox=np.array([1 - hb[2], hb[1], 1 - hb[0], hb[3]]))
        return overlay.draw_at(img, t_now, bbox, polys, label, footer, hand=hand)

    def _preview(self, fr) -> tuple[np.ndarray, bool]:
        """The frame scaled to the view and mirrored if asked: a copy, safe to draw on."""
        import cv2
        img = fr.image
        vw, vh = self.view_size
        scale = min(vw / img.shape[1], vh / img.shape[0], 1.0)  # never upscale here: the view does
        if abs(scale - 1) > 0.02:
            img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        else:
            img = img.copy()  # the recorder may still be writing this frame
        mirror = self.mirror
        if mirror:
            img = cv2.flip(img, 1)
        return img, mirror

    def _send(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        qimg = QImage(img.data, w, h, img.strides[0], QImage.Format.Format_BGR888).copy()
        self._frame_busy.set()
        self._frame_sent = time.perf_counter()
        self.frame_ready.emit(qimg)

    def _emit_frame(self, fr, t_now, seg: _Segment) -> None:
        img, mirror = self._preview(fr)
        m, analyzer = seg.last_m, seg.analyzer
        footer = capture_hint(m, analyzer.last, file_mode=self.spec.is_file, hand=seg.last_hand)
        if footer is None and analyzer.last is None:
            footer = f"Collecting signal... {max(analyzer.window_s - analyzer.duration, 0):.0f} s"
        if self.pulse_overlay and m is not None and analyzer.pulse_map is not None:
            from vhr.pulsemap import draw_heatmap
            draw_heatmap(img, m.landmarks, analyzer.pulse_map, mirror=mirror)
        self._annotate(img, t_now, m, analyzer, seg.overlay, footer, mirror, hand=seg.last_hand)
        self._send(img)

    def _emit_pulse_view(self, fr, seg: _Segment) -> None:
        """Side-panel face picture with the pulse map (newest frame only)."""
        m, pmap = seg.last_m, seg.analyzer.pulse_map
        if m is None or pmap is None:
            return
        from vhr.pulsemap import face_picture
        pic = face_picture(fr.image, m.landmarks, pmap, size=PULSE_VIEW_PX, mirror=self.mirror)
        h, w = pic.shape[:2]
        self._pulse_sent = time.perf_counter()
        self.pulse_view.emit(QImage(pic.data, w, h, pic.strides[0],
                                    QImage.Format.Format_BGR888).copy())

    # ------------------------------------------------------------------ shared session steps
    def _open_source(self):
        """Create and open the frame source; None (after reporting the error) if it fails."""
        cam = None
        try:
            cam = self._make_source()
            cam.open()
            return cam
        except (RuntimeError, ValueError, OSError) as exc:
            if cam is not None:
                cam.stop()
            self.failed.emit(str(exc))
            self.finished_session.emit(None)
            return None

    def _camera_upkeep(self, cam, t_now: float, locked: bool) -> bool:
        """Lock exposure once it has settled and pass on the source's messages. Returns
        whether the lock was requested."""
        if self.lock and not locked and t_now >= LOCK_AFTER_S:
            cam.request_lock(True)
            locked = True
        while not cam.messages.empty():
            self.message.emit(cam.messages.get_nowait())
        return locked

    def _start_player(self, cam) -> None:
        """Play the video's sound in sync with the picture (silent if it has none)."""
        from vhr.player import AudioPlayer
        player = AudioPlayer(self.spec.file, cam.clock)
        player.muted = not self._sound_on
        try:
            player.start()
            self.player = player
        except RuntimeError as exc:
            self.message.emit(f"{exc} - the video plays without sound")

    # ------------------------------------------------------------------ recording
    def _start_mic(self, wav_dir: Path | None, analyse: bool):
        """Open the chosen microphone (None if none is chosen or it fails, with a message).
        `wav_dir`: also save the sound there as microphone.wav (for the recording).
        `analyse`: also keep it in memory for the voice channel (`mic.buffer`)."""
        from vhr import audio as audio_mod
        sp = self.spec
        if sp.mic is None:
            return None
        wav = wav_dir / "microphone.wav" if wav_dir is not None else None
        mic = audio_mod.Microphone(sp.mic, audio_mod.AudioBuffer() if analyse else None, wav)
        try:
            mic.start()
        except RuntimeError as exc:
            if wav is not None:
                wav.unlink(missing_ok=True)
            self.message.emit(f"{exc} - continuing without sound")
            return None
        return mic

    @staticmethod
    def _rec_stats(cam) -> dict | None:
        rec = cam.recorder
        if rec is None:
            return None
        return {"s": rec.duration, "mb": rec.size_mb, "dropped": rec.dropped, "dup": rec.duplicated,
                "quality": rec.quality}

    def _finish_recording(self, cam, mic, out_dir: Path, started: str):
        """After the camera and microphone have stopped: add the sound to recording.mp4 and
        write recording.json. Returns (recording_info, files) or None if nothing was recorded
        (or finishing failed, reported)."""
        self.message.emit("Finishing the recording...")
        try:
            return self._finish_recording_files(cam, mic, out_dir, started)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"Recording could not be finished: {exc}")
            return None

    @staticmethod
    def _session_result(result: dict | None, rec_fin, out_dir: Path) -> dict | None:
        """The finished-session dict: the report's (or None) plus the recording, if any.
        Removes the session folder if nothing was saved."""
        if rec_fin is not None:
            from vhr.camera import recording_markdown
            info, rec_files = rec_fin
            md = recording_markdown(info)
            if result is None:
                result = {"out_dir": out_dir, "summary_md": md, "files": {}, "record_only": True}
            else:
                result["summary_md"] += "\n" + md
            result["files"].update(rec_files)
        if result is None and out_dir.exists() and not any(out_dir.iterdir()):
            out_dir.rmdir()
        return result

    def _finish_recording_files(self, cam, mic, out_dir: Path, started: str):
        from vhr import audio as audio_mod
        from vhr.camera import recording_info
        rec = cam.recorder
        wav = out_dir / "microphone.wav"
        if rec is None or not rec.path.exists() or rec.written == 0:
            if rec is not None:
                rec.path.unlink(missing_ok=True)
            wav.unlink(missing_ok=True)
            return None
        sp = self.spec
        files = {"recording": rec.path}
        offset = None
        if mic is None:
            sound = ("none (no microphone chosen)" if sp.mic is None
                     else "none (the microphone could not be opened)")
        elif mic.t_first is None or rec.t0 is None:
            sound = "none (the microphone delivered no sound)"
            wav.unlink(missing_ok=True)
        else:
            offset = mic.t_first - rec.t0
            if audio_mod.mux_audio(rec.path, wav, offset, rec.duration):
                wav.unlink(missing_ok=True)
                sound = sp.mic_name or "microphone"
            else:
                sound = "microphone.wav, a separate file (it could not be added to the video)"
                files["microphone"] = wav
                self.failed.emit("The sound could not be added to the recording; it is saved "
                                 "as microphone.wav next to it.")
        info = recording_info(rec, started, sp.cam_name or f"camera {sp.cam_index}", sound, offset)
        info_path = out_dir / "recording.json"
        info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
        files["recording_info"] = info_path
        if rec.error:
            self.failed.emit(f"The recording may be incomplete: {rec.error}")
        return info, files

    def _run_record_only(self) -> None:
        """Record the camera (and microphone) without analysis: the CPU goes to encoding."""
        from vhr.config import run_dir
        t_begin = time.perf_counter()
        self.message.emit("Opening camera...")
        cam = self._open_source()
        if cam is None:
            return
        self.camera = cam
        out_dir = run_dir(self.out_root, "recording")
        out_dir.mkdir(parents=True, exist_ok=True)
        mic = self._start_mic(out_dir, analyse=False)
        cam.start()
        started = datetime.datetime.now().isoformat(timespec="seconds")
        cam.start_recording(out_dir / "recording.mp4", self.quality)
        self.message.emit(f"Recording {cam.size[0]}x{cam.size[1]}, {self.quality}"
                          + (", with sound" if mic else ", no sound")
                          + f" (ready in {time.perf_counter() - t_begin:.1f} s)")
        t0 = None
        locked = False
        last_stats = 0.0
        try:
            while not self._stop.is_set():
                frames = cam.get_all(0.5)
                if cam.error:
                    self.failed.emit(cam.error)
                    break
                rec = cam.recorder
                if rec is not None and rec.error:
                    self.failed.emit(f"Recording stopped: {rec.error}")
                    break
                if not frames:
                    continue
                newest = frames[-1]
                if t0 is None:
                    t0 = frames[0].t
                t_now = newest.t - t0
                locked = self._camera_upkeep(cam, t_now, locked)
                if (not self._frame_busy.is_set()
                        or time.perf_counter() - self._frame_sent > FRAME_TIMEOUT_S):
                    img, _ = self._preview(newest)
                    self._send(_rec_badge(img, rec.duration if rec is not None else t_now))
                now = time.perf_counter()
                if now - last_stats >= 0.5:
                    last_stats = now
                    self.stats_ready.emit({
                        "file": False, "cam_fps": cam.fps, "proc_fps": 0.0,
                        "latency_ms": 1000 * (now - newest.t), "dropped": cam.dropped,
                        "session_s": t_now, "rec": self._rec_stats(cam)})
        except Exception as exc:  # noqa: BLE001 - keep the app alive, report the error
            self.failed.emit(f"Recording error: {exc}")
        finally:
            if mic is not None:
                mic.stop()
            cam.stop()
            self.camera = None
        rec_fin = self._finish_recording(cam, mic, out_dir, started)
        self.finished_session.emit(self._session_result(None, rec_fin, out_dir))


def _rec_badge(img: np.ndarray, seconds: float) -> np.ndarray:
    """Record-only preview: red dot, elapsed time and a 'no analysis' note (in place)."""
    import cv2
    h = img.shape[0]
    k = max(h / 720, 0.5)
    cv2.circle(img, (int(28 * k), int(30 * k)), int(10 * k), (40, 40, 230), -1)
    cv2.putText(img, f"REC {fmt_ts(seconds)}", (int(46 * k), int(40 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9 * k, (255, 255, 255), max(int(2 * k), 1), cv2.LINE_AA)
    cv2.putText(img, "Recording only - no analysis", (int(18 * k), h - int(18 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (220, 220, 220), max(int(1.5 * k), 1),
                cv2.LINE_AA)
    return img


# =========================================================================== widgets
class VideoView(QWidget):
    consumed = Signal()
    resized = Signal(int, int)

    def __init__(self):
        super().__init__()
        self._img: QImage | None = None
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.placeholder = "Choose a camera and press Start"

    def resizeEvent(self, ev) -> None:
        dpr = self.devicePixelRatioF()
        self.resized.emit(int(self.width() * dpr), int(self.height() * dpr))
        super().resizeEvent(ev)

    def set_image(self, img: QImage) -> None:
        self._img = img
        self.update()

    def clear(self, text: str) -> None:
        self._img = None
        self.placeholder = text
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101214"))
        if self._img is None:
            p.setPen(QColor("#8a9099"))
            p.setFont(QFont("Segoe UI", 12))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
        else:
            # Frames arrive pre-scaled to the view's device pixels (a plain blit), or at camera
            # resolution when the view is larger (then scaled up here to fill the view).
            iw, ih = self._img.width(), self._img.height()
            s = min(self.width() / iw, self.height() / ih)
            w, h = iw * s, ih * s
            target = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,
                            s * self.devicePixelRatioF() > 1.01)
            p.drawImage(target, self._img)
        p.end()
        if self._img is not None:
            self.consumed.emit()


class TrendChart(QWidget):
    """Last TREND_S seconds: heart rate (reliable seconds bold) and arousal."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(170)
        self.t: deque[float] = deque(maxlen=TREND_S + 5)
        self.bpm: deque[float] = deque(maxlen=TREND_S + 5)
        self.rel: deque[bool] = deque(maxlen=TREND_S + 5)
        self.aro: deque[float] = deque(maxlen=TREND_S + 5)
        self.hand: deque[float] = deque(maxlen=TREND_S + 5)  # valid hand BPM, NaN otherwise

    def reset(self) -> None:
        for d in (self.t, self.bpm, self.rel, self.aro, self.hand):
            d.clear()
        self.update()

    def add(self, st) -> None:
        self.t.append(st.t)
        self.bpm.append(st.bpm)
        self.rel.append(st.confidence >= 40)
        self.aro.append(st.arousal)
        self.hand.append(st.hand_bpm if st.hand_valid else math.nan)
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect().adjusted(34, 8, -8, -18)
        p.fillRect(self.rect(), QColor("#171a1d"))
        p.setPen(QPen(QColor("#2a2f35"), 1))
        for frac in (0, 0.5, 1):
            y = r.top() + frac * r.height()
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        p.setFont(QFont("Segoe UI", 8))
        p.setPen(QColor("#8a9099"))
        hand = np.array(self.hand, float)
        caption = (f"last {TREND_S // 60} min  -  HR (blue)  -  hand (cyan)  -  arousal (grey)"
                   if np.isfinite(hand).any() else
                   f"last {TREND_S // 60} min  -  HR (blue, bold = reliable)  -  arousal (grey)")
        p.drawText(QRectF(0, r.bottom() + 2, self.width(), 14), Qt.AlignmentFlag.AlignHCenter,
                   caption)
        if len(self.t) < 2:
            p.end()
            return
        t = np.array(self.t)
        bpm = np.array(self.bpm, float)
        t_end = t[-1]
        fin = np.isfinite(bpm)
        lo = min(np.nanmin(bpm[fin]) if fin.any() else 60, 60) - 5
        hi = max(np.nanmax(bpm[fin]) if fin.any() else 100, 100) + 5
        p.drawText(QRectF(0, r.top() - 6, 30, 12), Qt.AlignmentFlag.AlignRight, f"{hi:.0f}")
        p.drawText(QRectF(0, r.bottom() - 6, 30, 12), Qt.AlignmentFlag.AlignRight, f"{lo:.0f}")

        def x(tt):
            return r.left() + (1 - (t_end - tt) / TREND_S) * r.width()

        def path(vals, vmin, vmax, mask=None):
            pth, started = QPainterPath(), False
            for tt, v, ok in zip(t, vals, mask if mask is not None else [True] * len(t)):
                if not (np.isfinite(v) and ok) or t_end - tt > TREND_S:
                    started = False
                    continue
                pt = QPointF(x(tt), r.bottom() - (v - vmin) / (vmax - vmin) * r.height())
                pth.lineTo(pt) if started else pth.moveTo(pt)
                started = True
            return pth

        p.setPen(QPen(QColor("#6b7380"), 1.2))
        p.drawPath(path(np.array(self.aro, float), 0, 100))
        p.setPen(QPen(QColor("#3c5a80"), 1.2))
        p.drawPath(path(bpm, lo, hi))
        p.setPen(QPen(QColor("#5aa0ff"), 2.4))
        p.drawPath(path(bpm, lo, hi, list(self.rel)))
        if np.isfinite(hand).any():
            p.setPen(QPen(QColor(HAND_COLOR), 1.2))
            p.drawPath(path(hand, lo, hi))
        p.end()


def _bar(color: str = "#5aa0ff") -> QProgressBar:
    b = QProgressBar()
    b.setRange(0, 100)
    b.setTextVisible(False)
    b.setFixedHeight(10)
    _bar_color(b, color)
    return b


def _bar_color(b: QProgressBar, color: str) -> None:
    b.setStyleSheet("QProgressBar{background:#2a2f35;border:none;border-radius:5px}"
                    f"QProgressBar::chunk{{background:{color};border-radius:5px}}")


class SidePanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setFixedWidth(330)
        self.setStyleSheet("SidePanel{background:#171a1d}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(6)

        def small(text):
            lab = QLabel(text)
            lab.setStyleSheet("color:#8a9099;font-size:9pt")
            return lab

        # header: heart rate + confidence (left), pulse-map face picture (right)
        head = QHBoxLayout()
        head.setSpacing(8)
        hl = QVBoxLayout()
        hl.setSpacing(6)
        hl.addWidget(small("HEART RATE"))
        row = QHBoxLayout()
        self.hr = QLabel("--")
        self.hr.setStyleSheet("font-size:44pt;font-weight:600;color:#f0f0f0")
        unit = QLabel("BPM")
        unit.setStyleSheet("font-size:12pt;color:#8a9099;padding-top:26px")
        row.addWidget(self.hr)
        row.addWidget(unit)
        row.addStretch()
        hl.addLayout(row)
        # hand pulse channel (Track hands): fits the header's free space, so the panel keeps
        # its height at 1360 x 820
        self.hand_lbl = QLabel("HAND  --")
        self.hand_lbl.setToolTip(HANDS_HELP)
        self.hand_lbl.hide()
        hl.addWidget(self.hand_lbl)
        hl.addStretch()
        self.conf_lbl = small("CONFIDENCE  --")
        hl.addWidget(self.conf_lbl)
        self.conf = _bar()
        hl.addWidget(self.conf)
        head.addLayout(hl, 1)
        pv = QVBoxLayout()
        pv.setSpacing(2)
        pm_title = small("PULSE MAP")
        pm_title.setToolTip(PULSE_MAP_HELP)
        pv.addWidget(pm_title)
        self.pulse_pic = QLabel("--")
        self.pulse_pic.setFixedSize(PULSE_VIEW_PX, PULSE_VIEW_PX)
        self.pulse_pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pulse_pic.setStyleSheet("color:#6b7380;background:#1d2125;border-radius:4px")
        self.pulse_pic.setToolTip(PULSE_MAP_HELP)
        pv.addWidget(self.pulse_pic)
        head.addLayout(pv)
        lay.addLayout(head)
        lay.addSpacing(8)

        self.aro_lbl = QLabel("AROUSAL  --")
        self.aro_lbl.setStyleSheet("color:#c8ccd2;font-size:10pt;font-weight:600")
        lay.addWidget(self.aro_lbl)
        self.aro = _bar("#969696")
        lay.addWidget(self.aro)
        self.calib_lbl = small("Baseline calibration")
        lay.addWidget(self.calib_lbl)
        self.calib = _bar("#78aac8")
        lay.addWidget(self.calib)
        lay.addSpacing(8)

        self.chart = TrendChart()
        lay.addWidget(self.chart)
        lay.addSpacing(6)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        self.vals: dict[str, QLabel] = {}
        self.names: dict[str, QLabel] = {}
        items = [("rmssd", "HRV (RMSSD)"), ("blink", "Blink rate"), ("motion", "Head motion"),
                 ("face", "Face visible"), ("resp", "Breathing (exp.)"), ("voice", "Voice"),
                 ("expr", "Expression"), ("cam", "Camera"), ("proc", "Processing"),
                 ("lat", "Latency"), ("drop", "Dropped frames"), ("time", "Session")]
        for i, (k, name) in enumerate(items):
            self.names[k] = small(name)
            grid.addWidget(self.names[k], i, 0)
            v = QLabel("--")
            v.setStyleSheet("color:#d8dce2;font-size:9pt")
            v.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(v, i, 1)
            self.vals[k] = v
        lay.addLayout(grid)
        lay.addStretch(1)  # spare height goes here, so the header stays compact

        note = QLabel("Physiological arousal relative to the baseline of this session. "
                      "This is <b>not a lie detector</b>: arousal also rises with talking, "
                      "excitement, movement or poor lighting. Grey values are unreliable.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#8a9099;font-size:8pt")
        lay.addWidget(note)
        self.open_btn = QPushButton("Open last session folder")
        self.open_btn.setEnabled(False)
        lay.addWidget(self.open_btn)

    def set_file_mode(self, file: bool) -> None:
        """Statistics rows: camera rate, latency and drops for a webcam; video frame rate,
        playback speed and position for a video file."""
        for k, cam_name, file_name in (("cam", "Camera", "Video"), ("lat", "Latency", "Speed"),
                                       ("drop", "Dropped frames", "Position"),
                                       ("time", "Session", "Analysed")):
            self.names[k].setText(file_name if file else cam_name)

    def set_hands(self, on: bool) -> None:
        self.hand_lbl.setVisible(on)
        self._hand_text("HAND  --", "#8a9099")

    def _hand_text(self, text: str, color: str) -> None:
        self.hand_lbl.setText(text)
        self.hand_lbl.setStyleSheet(f"color:{color};font-size:9pt")

    def _update_hand(self, st) -> None:
        if not st.hand_status:
            return
        if st.hand_status != "ok":
            self._hand_text(f"HAND  {st.hand_status}", "#8a9099")
            return
        text = f"HAND  {st.hand_bpm:.0f} BPM \u00b7 {st.hand_snr:.0f} dB\n"  # 2nd line: agreement
        d = st.face_hand_delta
        if not math.isfinite(d):
            self._hand_text(text.rstrip(), HAND_COLOR)
        elif d <= HAND_AGREE_SHOW:
            self._hand_text(text + "agrees with face", "#5ac878")
        else:
            self._hand_text(text + f"differs by {d:.0f} BPM", "#fabe28")

    def reset(self) -> None:
        self.hr.setText("--")
        self.hr.setStyleSheet("font-size:44pt;font-weight:600;color:#f0f0f0")
        self.conf.setValue(0)
        self.conf_lbl.setText("CONFIDENCE  --")
        self.aro.setValue(0)
        self.aro_lbl.setText("AROUSAL  --")
        self.calib.setValue(0)
        self.calib.show()
        self.calib_lbl.show()
        self.chart.reset()
        self.pulse_pic.clear()
        self.pulse_pic.setText("--")
        self._hand_text("HAND  --", "#8a9099")
        for v in self.vals.values():
            v.setText("--")

    def set_pulse_view(self, img: QImage) -> None:
        self.pulse_pic.setPixmap(QPixmap.fromImage(img))

    def update_state(self, st) -> None:
        if st is None:  # analysis restarted (video seek)
            self.reset()
            return
        reliable = st.confidence >= 40 and not st.low_fps
        self.hr.setText(f"{st.bpm:.0f}" if math.isfinite(st.bpm) else "--")
        self.hr.setStyleSheet("font-size:44pt;font-weight:600;color:"
                              + ("#f0f0f0" if reliable else "#6b7380"))
        c = st.confidence
        self.conf.setValue(int(c))
        _bar_color(self.conf, "#5ac878" if c >= 60 else "#fabe28" if c >= 40 else "#eb3c3c")
        self.conf_lbl.setText(f"CONFIDENCE  {c:.0f} %" + ("   (low frame rate)" if st.low_fps else ""))
        col = LABEL_COLORS.get(st.label, "#969696")
        if math.isfinite(st.arousal):
            self.aro.setValue(int(st.arousal))
            self.aro_lbl.setText(f"AROUSAL  {st.arousal:.0f}  -  {st.label}")
        else:
            self.aro.setValue(0)
            self.aro_lbl.setText(f"AROUSAL  --  {st.label}")
        _bar_color(self.aro, col)
        self.aro_lbl.setStyleSheet(f"color:{col};font-size:10pt;font-weight:600")
        self.calib.setValue(int(100 * st.calibration))
        self.calib_lbl.setText(f"Baseline calibration {100 * st.calibration:.0f} % "
                               "(needs 60 reliable seconds)")
        self.calib.setVisible(st.calibration < 1)
        self.calib_lbl.setVisible(st.calibration < 1)
        self.chart.add(st)
        self._update_hand(st)

        def fmt(x, f, unit=""):
            return f"{x:{f}}{unit}" if x is not None and math.isfinite(x) else "--"
        self.vals["rmssd"].setText(fmt(st.rmssd_ms, ".0f", " ms") if reliable else "--")
        self.vals["blink"].setText(fmt(st.blink_rate, ".0f", " /min"))
        self.vals["motion"].setText(fmt(st.motion, ".2f"))
        self.vals["face"].setText(fmt(100 * st.face_ratio, ".0f", " %"))
        resp_ok = st.resp_conf >= 40 and math.isfinite(st.resp_rate)
        self.vals["resp"].setText(fmt(st.resp_rate, ".0f", " /min") if resp_ok else "--")
        self.vals["resp"].setToolTip("Experimental, not validated. Shown only when chest and "
                                     "head motion give a clear, consistent rhythm "
                                     f"(confidence {st.resp_conf:.0f} %).")
        self.vals["voice"].setText(st.voice or "no audio")
        self.vals["expr"].setText(st.expression or "--")

    def update_stats(self, s: dict) -> None:
        self.vals["proc"].setText(f"{s['proc_fps']:.1f} fps")
        if s.get("file"):
            self.vals["cam"].setText(f"{s['video_fps']:.1f} fps")
            self.vals["lat"].setText(f"{s['speed']:.2f} x real time")
            self.vals["drop"].setText(f"{fmt_ts(s['position_s'])} / {fmt_ts(s['end_s'])}")
        else:
            self.vals["cam"].setText(f"{s['cam_fps']:.1f} fps")
            self.vals["lat"].setText(f"{s['latency_ms']:.0f} ms")
            self.vals["drop"].setText(str(s["dropped"]))
        self.vals["time"].setText(fmt_ts(s["session_s"]))


class SummaryDialog(QDialog):
    def __init__(self, parent, result: dict, on_analyse=None):
        """on_analyse(path): offered as "Analyse recording" when the session saved one."""
        super().__init__(parent)
        self.setWindowTitle("Recording saved" if result.get("record_only") else "Session summary")
        self.resize(*((640, 380) if result.get("record_only") else (920, 820)))
        lay = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setMarkdown(result["summary_md"])
        lay.addWidget(tb, 1)
        png = result["files"].get("png")
        if png and Path(png).exists():
            pic = QLabel()
            pic.setPixmap(QPixmap(str(png)).scaled(
                880, 380, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
            pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(pic)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        open_btn = bb.addButton("Open folder", QDialogButtonBox.ButtonRole.ActionRole)
        open_btn.clicked.connect(lambda: open_folder(result["out_dir"]))
        rec = result["files"].get("recording")
        if rec and Path(rec).exists() and on_analyse is not None:
            an_btn = bb.addButton("Analyse recording", QDialogButtonBox.ButtonRole.ActionRole)
            an_btn.setToolTip("Switch to video-file mode with this recording selected")

            def analyse():
                self.accept()
                on_analyse(Path(rec))
            an_btn.clicked.connect(analyse)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class HelpDialog(QDialog):
    def __init__(self, parent, title: str, markdown: str):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 680)
        lay = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        tb.setMarkdown(markdown)
        lay.addWidget(tb)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


def open_folder(path: Path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


# =========================================================================== main window
class MainWindow(QMainWindow):
    session_finished = Signal(object)  # after on_finished: the result dict or None

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1360, 820)
        self.setAcceptDrops(True)
        self.settings = QSettings("VideoHR", "VideoHR Live")
        self.worker: LiveWorker | None = None
        self.last_out: Path | None = None
        self.file_path: Path | None = None
        self._source_idx = 0  # dropdown entry to return to when the file dialog is cancelled
        self._paused = False

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- top bar: source, camera options, method, start
        bar = QFrame()
        bar.setStyleSheet("QFrame{background:#1d2125}")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 8, 12, 8)
        self.cam_box = QComboBox()
        self.cam_box.setMinimumWidth(200)
        self.cam_box.setToolTip("A webcam, or the last entry to analyse a saved video file "
                                "(you can also drop a video onto the window)")
        self.res_box = QComboBox()
        self.res_box.addItems(list(RESOLUTIONS))
        self.mic_box = QComboBox()
        self.mic_box.setMinimumWidth(150)
        self.mic_box.setToolTip("Microphone for the voice channel (pitch, loudness, who is "
                                "speaking), and the sound of recordings. Audio is analysed in "
                                "memory only; it is saved only with Record or 'Save recording'. "
                                "Video files use their own audio track.")
        self.method_box = QComboBox()
        for i, m in enumerate(METHODS):
            self.method_box.addItem(m.upper())
            self.method_box.setItemData(i, METHOD_TIPS[m.upper()], Qt.ItemDataRole.ToolTipRole)
        self.method_box.setToolTip("rPPG algorithm. POS is the best choice - click ? for details.")
        self.method_help_btn = QPushButton("?")
        self.method_help_btn.setFixedWidth(28)
        self.method_help_btn.setToolTip("Which method should I use?")
        self.method_help_btn.clicked.connect(lambda: HelpDialog(self, "rPPG methods", METHOD_HELP).exec())
        self.lock_chk = QCheckBox("Lock exposure && white balance")
        self.lock_chk.setToolTip(
            "Auto exposure and white balance change skin colour and can disturb the pulse "
            "signal. Locked 2 s after start. Many webcam drivers do not support this: if the "
            "image changes when locking, the app switches back to auto automatically.")
        self.mirror_chk = QCheckBox("Mirror")
        self.hands_chk = QCheckBox("Track hands")
        self.hands_chk.setToolTip(HANDS_HELP)
        self.pulse_chk = QCheckBox("Pulse map")
        self.pulse_chk.setToolTip(PULSE_MAP_HELP + " The overlay is drawn on the preview only, "
                                  "never into saved videos.")
        self.rec_chk = QCheckBox("Save recording")
        self.rec_chk.setToolTip("Also save the raw camera video (no overlay) with the microphone "
                                "sound, at the chosen quality. Off: frames are only processed in "
                                "memory; reports hold numbers only.")
        from vhr.config import DEFAULT_QUALITY, REC_QUALITY  # light: no cv2 before first paint
        self.quality_box = QComboBox()
        for i, q in enumerate(REC_QUALITY):
            self.quality_box.addItem(q)
            self.quality_box.setItemData(i, QUALITY_TIPS[q], Qt.ItemDataRole.ToolTipRole)
        self.quality_box.setCurrentText(DEFAULT_QUALITY)
        self.quality_box.setToolTip("Recording quality (Record, and Save recording). "
                                    "Near-lossless keeps the pulse signal for later analysis.")
        self.rec_btn = QPushButton("\u25cf Record")
        self.rec_btn.setToolTip("Record the camera and microphone without analysis, to analyse "
                                "the video later (Video file... source)")
        self.rec_btn.setStyleSheet(
            "QPushButton{background:#3a2224;color:#ff5a5a;font-weight:600;padding:6px 12px;"
            "border:1px solid #a8383b;border-radius:4px}"
            "QPushButton:disabled{background:#2a2d31;color:#6b7380;border-color:#3a3f45}")
        self.settings_btn = QPushButton("Camera settings...")
        self.settings_btn.setEnabled(False)
        self.start_btn = QPushButton("Start")
        self.start_btn.setMinimumWidth(110)
        self._style_start(True)
        labels = _labeled(bl, [("Source", self.cam_box), ("Resolution", self.res_box),
                               ("Mic", self.mic_box),
                               ("Method", self.method_box, self.method_help_btn)])
        self._res_label, self._mic_label = labels[1], labels[2]
        for w in (self.lock_chk, self.mirror_chk, self.rec_chk, self.pulse_chk, self.hands_chk):
            bl.addWidget(w)
        self._quality_label = _labeled(bl, [("Quality", self.quality_box)])[0]
        bl.addStretch()
        bl.addWidget(self.settings_btn)
        bl.addWidget(self.rec_btn)
        bl.addWidget(self.start_btn)
        root.addWidget(bar)

        # ---- file bar (video file mode): file, clip, speed, export
        self.file_bar = QFrame()
        self.file_bar.setStyleSheet("QFrame{background:#1a1e22}")
        fl = QHBoxLayout(self.file_bar)
        fl.setContentsMargins(12, 4, 12, 6)
        self.file_lbl = QLabel("No video chosen")
        self.file_lbl.setStyleSheet("color:#d8dce2;font-weight:600")
        self.file_btn = QPushButton("Choose...")
        self.file_btn.clicked.connect(self.choose_file)
        self.start_edit = QLineEdit()
        self.start_edit.setPlaceholderText("0:00")
        self.end_edit = QLineEdit()
        self.end_edit.setPlaceholderText("end")
        for e in (self.start_edit, self.end_edit):
            e.setFixedWidth(70)
            e.setToolTip("Time in the video: seconds, m:ss or h:mm:ss. Empty = from the "
                         "beginning / to the end.")
        self.speed_box = QComboBox()
        self.speed_box.addItems(list(SPEEDS))
        self.speed_box.setToolTip("Real time: plays like a video (slower if the computer cannot "
                                  "keep up; no frames are skipped). As fast as possible: for a "
                                  "quick report; the result is the same.")
        self.sound_chk = QCheckBox("Sound")
        self.sound_chk.setToolTip("Play the video's sound (real-time playback only; it follows "
                                  "the picture, so it stutters if the computer cannot keep up). "
                                  "The voice is analysed either way.")
        self.export_chk = QCheckBox("Save annotated video")
        self.export_chk.setToolTip("Also write annotated.mp4: every frame with the overlay, "
                                   "plus the original audio. Costs some speed.")
        fl.addWidget(self.file_lbl, 1)
        fl.addWidget(self.file_btn)
        fl.addSpacing(12)
        _labeled(fl, [("Start", self.start_edit), ("End", self.end_edit),
                      ("Speed", self.speed_box)])
        fl.addWidget(self.sound_chk)
        fl.addWidget(self.export_chk)
        root.addWidget(self.file_bar)

        # ---- body: video (+ playback bar) and side panel
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(0)
        self.view = VideoView()
        left.addWidget(self.view, 1)
        self.play_bar = QFrame()
        self.play_bar.setStyleSheet("QFrame{background:#1a1e22}")
        pl = QHBoxLayout(self.play_bar)
        pl.setContentsMargins(10, 4, 10, 4)
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setFixedWidth(80)
        self.pause_btn.setToolTip("Pause / resume playback (P)")
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.pos_lbl = QLabel("0:00")
        self.end_lbl = QLabel("0:00")
        for l_ in (self.pos_lbl, self.end_lbl):
            l_.setStyleSheet("color:#c8ccd2")
            l_.setMinimumWidth(48)
        self.end_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setToolTip("Drag to jump. The analysis restarts from the new position "
                               "(the heart rate needs 10 s of signal again).")
        self.slider.sliderReleased.connect(self._seek_to_slider)
        self.slider.actionTriggered.connect(self._slider_action)
        self.slider.sliderMoved.connect(lambda v: self.pos_lbl.setText(fmt_ts(v / 10)))
        pl.addWidget(self.pause_btn)
        pl.addWidget(self.pos_lbl)
        pl.addWidget(self.slider, 1)
        pl.addWidget(self.end_lbl)
        left.addWidget(self.play_bar)
        body.addLayout(left, 1)
        self.panel = SidePanel()
        body.addWidget(self.panel)
        root.addLayout(body, 1)

        self.statusBar().setStyleSheet("color:#8a9099")
        self.rec_lbl = QLabel()
        self.rec_lbl.setStyleSheet("color:#ff5a5a;font-weight:600;padding:0 8px")
        self.statusBar().addPermanentWidget(self.rec_lbl)
        self.start_btn.clicked.connect(self.toggle)
        self.rec_btn.clicked.connect(lambda: self.start(record_only=True))
        self.settings_btn.clicked.connect(lambda: self.worker and self.worker.open_camera_settings())
        self.mirror_chk.toggled.connect(lambda on: self.worker and self.worker.set_mirror(on))
        self.pulse_chk.toggled.connect(
            lambda on: self.worker and self.worker.set_pulse_overlay(on))
        self.sound_chk.toggled.connect(lambda on: self.worker and self.worker.set_sound(on))
        self.panel.open_btn.clicked.connect(lambda: self.last_out and open_folder(self.last_out))
        self.cam_box.activated.connect(self._source_chosen)
        quit_act = QAction("Quit", self, shortcut="Ctrl+Q", triggered=self.close)
        self.addAction(quit_act)
        space = QAction(self, shortcut="Space", triggered=self.toggle)
        self.addAction(space)
        pause = QAction(self, shortcut="P", triggered=self.toggle_pause)
        self.addAction(pause)

        self._load_settings()
        self._devices_loaded = False
        self._update_mode()
        # Device enumeration (cv2, pygrabber/COM, PortAudio) takes ~0.5 s warm and much longer
        # cold, so it runs off the GUI thread and the window paints at once. The same thread
        # then imports the heavy modules (MediaPipe, SciPy, Matplotlib) while the user picks a
        # camera; doing that only after the scan keeps it from slowing the scan down.
        self._startup = _DeviceScan()
        self._startup.devices_found.connect(self._devices_found)
        threading.Thread(target=self._startup.run, daemon=True).start()

    # ------------------------------------------------------------------ settings
    def _load_settings(self) -> None:
        s = self.settings
        # Window size, position, monitor and maximized state from the last session. Qt moves
        # the window back onto a visible screen if that monitor is no longer connected.
        geom = s.value("window_geometry")
        if geom is not None:
            self.restoreGeometry(geom)
        self.res_box.setCurrentText(s.value("resolution", "1280 x 720"))
        self.method_box.setCurrentText(s.value("method", "POS"))
        # Off by default: many webcam drivers report a placeholder exposure, so "locking" darkens
        # the image (verified and undone automatically, but it costs a dark second).
        self.lock_chk.setChecked(s.value("lock_exposure", False, type=bool))
        self.mirror_chk.setChecked(s.value("mirror", True, type=bool))
        self.pulse_chk.setChecked(s.value("pulse_map", False, type=bool))
        self.hands_chk.setChecked(s.value("track_hands", False, type=bool))  # CPU cost: off
        self.rec_chk.setChecked(False)  # privacy: never remembered as on
        q = s.value("rec_quality", "")
        if q and self.quality_box.findText(q) >= 0:
            self.quality_box.setCurrentText(q)
        self.speed_box.setCurrentText(s.value("file_speed", next(iter(SPEEDS))))
        self.export_chk.setChecked(s.value("file_export", False, type=bool))
        self.sound_chk.setChecked(s.value("file_sound", True, type=bool))

    def _save_settings(self) -> None:
        s = self.settings
        s.setValue("window_geometry", self.saveGeometry())
        if self._devices_loaded:  # before the scan the lists are empty: keep the saved choice
            if not self.file_mode:
                s.setValue("camera", self.cam_box.currentText())
            s.setValue("microphone", self.mic_box.currentText())
        s.setValue("resolution", self.res_box.currentText())
        s.setValue("method", self.method_box.currentText())
        s.setValue("lock_exposure", self.lock_chk.isChecked())
        s.setValue("mirror", self.mirror_chk.isChecked())
        s.setValue("pulse_map", self.pulse_chk.isChecked())
        s.setValue("track_hands", self.hands_chk.isChecked())
        s.setValue("file_speed", self.speed_box.currentText())
        s.setValue("file_export", self.export_chk.isChecked())
        s.setValue("file_sound", self.sound_chk.isChecked())
        s.setValue("rec_quality", self.quality_box.currentText())

    def _devices_found(self, cams: list, mics: list) -> None:
        self._devices_loaded = True
        self._fill_microphones(mics)
        self._fill_cameras(cams)

    def _fill_microphones(self, mics: list) -> None:
        self.mic_box.clear()
        self.mic_box.addItem("Off", -1)
        for idx, name in mics:
            self.mic_box.addItem(name, idx)
        prev = self.settings.value("microphone", "")
        if prev and self.mic_box.findText(prev) >= 0:
            self.mic_box.setCurrentText(prev)
        elif self.mic_box.count() > 1:
            self.mic_box.setCurrentIndex(1)

    def _fill_cameras(self, cams: list) -> None:
        self.cam_box.clear()
        for idx, name in cams:
            self.cam_box.addItem(f"{idx}: {name}", idx)
        self.cam_box.addItem(FILE_ENTRY, FILE_ITEM)
        if self.file_path is not None:  # a video was dropped before the list was ready
            self.cam_box.setCurrentIndex(self.cam_box.count() - 1)
        elif not cams:
            self.cam_box.setCurrentIndex(self.cam_box.count() - 1)
            self.view.clear("No camera found. Choose a video file, or connect a webcam "
                            "and restart the app.")
        else:
            prev = self.settings.value("camera", "")
            if prev and self.cam_box.findText(prev) >= 0:
                self.cam_box.setCurrentText(prev)
            self.statusBar().showMessage(f"{len(cams)} camera(s) found", 4000)
        self._source_idx = self.cam_box.currentIndex()
        self._update_mode()

    # ------------------------------------------------------------------ video files
    @property
    def file_mode(self) -> bool:
        return self.cam_box.currentData() == FILE_ITEM

    def _source_chosen(self, index: int) -> None:
        if self.cam_box.itemData(index) == FILE_ITEM:
            if not self.choose_file():  # cancelled: back to the previous source
                if self.file_path is None:
                    self.cam_box.setCurrentIndex(self._source_idx)
        self._source_idx = self.cam_box.currentIndex()
        self._update_mode()

    def choose_file(self) -> bool:
        folder = self.settings.value("last_folder", "")
        if self.file_path is not None:
            folder = str(self.file_path.parent)
        path, _ = QFileDialog.getOpenFileName(self, "Open a video", folder, VIDEO_FILTER)
        if not path:
            return False
        self.set_file(Path(path))
        return True

    def set_file(self, path: Path) -> None:
        self.file_path = path
        self.settings.setValue("last_folder", str(path.parent))
        i = self.cam_box.findData(FILE_ITEM)
        if i >= 0:
            self.cam_box.setCurrentIndex(i)
            self._source_idx = i
        self.file_lbl.setText(path.name)
        self.file_lbl.setToolTip(str(path))
        self.start_edit.clear()
        self.end_edit.clear()
        self._update_mode()
        self.statusBar().showMessage(f"Video chosen: {path}. Press Start.", 6000)

    def _update_mode(self) -> None:
        file = self.file_mode
        for w in (self.res_box, self._res_label, self.mic_box, self._mic_label, self.lock_chk,
                  self.mirror_chk, self.rec_chk, self.settings_btn, self.quality_box,
                  self._quality_label, self.rec_btn):
            w.setVisible(not file)
        self.file_bar.setVisible(file)
        self.play_bar.setVisible(file)
        self.panel.set_file_mode(file)
        if self.worker is None:
            self._set_playback(False)
            data = self.cam_box.currentData()
            self.start_btn.setEnabled(self.file_path is not None if file
                                      else data is not None and data >= 0)
            self.rec_btn.setEnabled(not file and data is not None and data >= 0)
            if file:
                self.view.clear("Press Start to analyse the video" if self.file_path else
                                "Choose a video file, or drop one onto the window")
            elif not self._devices_loaded:
                self.view.clear("Looking for cameras...")
            else:
                self.view.clear("Choose a camera and press Start")

    def _set_playback(self, on: bool) -> None:
        for w in (self.pause_btn, self.slider):
            w.setEnabled(on)
        self._paused = False
        self.pause_btn.setText("Pause")

    def dragEnterEvent(self, ev) -> None:
        if _dropped_video(ev.mimeData()) is not None:
            ev.acceptProposedAction()

    def dropEvent(self, ev) -> None:
        path = _dropped_video(ev.mimeData())
        if path is None:
            return
        if self.worker is not None:
            self.statusBar().showMessage("Stop the running session first, then drop the video "
                                         "again.", 6000)
            return
        ev.acceptProposedAction()
        self.set_file(path)

    # ------------------------------------------------------------------ playback (files)
    def toggle_pause(self) -> None:
        w = self.worker
        if w is None or not w.spec.is_file or not self.pause_btn.isEnabled():
            return
        self._paused = not self._paused
        w.set_paused(self._paused)
        self.pause_btn.setText("Resume" if self._paused else "Pause")
        self.statusBar().showMessage("Paused - press P or Resume to continue" if self._paused
                                     else "Playing", 4000)

    def _seek_to_slider(self) -> None:
        if self.worker is not None:
            self.worker.seek(self.slider.value() / 10)
            self.statusBar().showMessage(f"Jumped to {fmt_ts(self.slider.value() / 10)} - "
                                         "analysis restarts from here", 4000)

    def _slider_action(self, action: int) -> None:
        # Clicks on the groove (page steps) seek too; dragging seeks on release.
        if action in (QSlider.SliderAction.SliderPageStepAdd, QSlider.SliderAction.SliderPageStepSub):
            QTimer.singleShot(0, self._seek_to_slider)

    def _on_source_ready(self, start: float, end: float) -> None:
        self.slider.setRange(int(start * 10), int(end * 10))
        self.slider.setPageStep(100)  # 10 s
        self.slider.setSingleStep(10)
        self.slider.setValue(int(start * 10))
        self.pos_lbl.setText(fmt_ts(start))
        self.end_lbl.setText(fmt_ts(end))
        self._set_playback(True)

    def _on_stats(self, s: dict) -> None:
        self.panel.update_stats(s)
        r = s.get("rec")
        if r:
            self.rec_lbl.setText(f"\u25cf REC {fmt_ts(r['s'])} \u00b7 {r['mb']:.0f} MB \u00b7 "
                                 f"{r['dropped']} dropped")
            self.rec_lbl.setToolTip(f"Quality {r['quality']}; {r['dup']} frames repeated to "
                                    "keep real time (camera delivered fewer frames)")
        if s.get("file") and not self.slider.isSliderDown():
            self.slider.setValue(int(s["position_s"] * 10))
            self.pos_lbl.setText(fmt_ts(s["position_s"]))

    # ------------------------------------------------------------------ session control
    def _style_start(self, start: bool) -> None:
        col = "#2f7d4f" if start else "#a8383b"
        self.start_btn.setText("Start" if start else "Stop")
        self.start_btn.setStyleSheet(
            f"QPushButton{{background:{col};color:white;font-weight:600;padding:6px 14px;"
            "border-radius:4px}QPushButton:disabled{background:#3a3f45;color:#8a9099}")

    def _set_controls(self, running: bool) -> None:
        for w in (self.cam_box, self.res_box, self.mic_box, self.method_box, self.lock_chk,
                  self.rec_chk, self.file_btn, self.start_edit, self.end_edit, self.speed_box,
                  self.export_chk, self.quality_box, self.rec_btn, self.hands_chk):
            w.setEnabled(not running)
        self.settings_btn.setEnabled(running)
        self._style_start(not running)

    def toggle(self) -> None:
        if self.worker is None:
            self.start()
        elif not self.worker._stop.is_set():
            self.worker.stop()
            self.start_btn.setEnabled(False)
            self.start_btn.setText("Saving...")
            self.statusBar().showMessage("Stopping...")

    def _spec(self) -> SessionSpec | None:
        """The session to start, or None (with a message) if the input is not usable."""
        if not self.file_mode:
            idx = self.cam_box.currentData()
            if idx is None or idx < 0:
                return None
            mic = self.mic_box.currentData()
            mic = mic if mic is not None and mic >= 0 else None
            return SessionSpec(cam_index=idx, size=RESOLUTIONS[self.res_box.currentText()],
                               mic=mic, cam_name=self.cam_box.currentText(),
                               mic_name=self.mic_box.currentText() if mic is not None else "")
        if self.file_path is None:
            if not self.choose_file():
                return None
        from vhr.config import check_clip, parse_time
        start, end = self.start_edit.text().strip() or None, self.end_edit.text().strip() or None
        try:
            check_clip(parse_time(start), parse_time(end))
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return None
        return SessionSpec(file=self.file_path, start=start, end=end,
                           realtime=SPEEDS[self.speed_box.currentText()],
                           export=self.export_chk.isChecked(), sound=self.sound_chk.isChecked())

    def _disk_ok(self, spec: SessionSpec) -> bool:
        """Warn when less than ~10 minutes of recording at the chosen quality fit on the disk."""
        from vhr.config import rec_mb_per_min
        q = self.quality_box.currentText()
        mb_min = rec_mb_per_min(q, *spec.size)
        probe = Path(OUTPUT_DIR)
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free_mb = shutil.disk_usage(probe).free / 1e6
        except OSError:
            return True
        minutes = free_mb / mb_min
        if minutes >= 10:
            return True
        ans = QMessageBox.question(
            self, APP_NAME,
            f"Only about {minutes:.0f} min of {q} recording fit on the disk "
            f"({free_mb / 1000:.1f} GB free, about {mb_min:.0f} MB per minute at "
            f"{spec.size[0]}x{spec.size[1]}).\n\nRecord anyway?")
        return ans == QMessageBox.StandardButton.Yes

    def start(self, record_only: bool = False) -> None:
        if record_only and self.file_mode:
            return
        spec = self._spec()
        if spec is None:
            return
        spec.analyse = not record_only
        record = record_only or (self.rec_chk.isChecked() and not spec.is_file)
        if record and "--selftest" not in sys.argv and not self._disk_ok(spec):
            return
        self._save_settings()
        self.panel.reset()
        self.panel.set_file_mode(spec.is_file)
        hands = self.hands_chk.isChecked() and spec.analyse
        self.panel.set_hands(hands)
        self.rec_lbl.clear()
        self.view.clear("Opening video..." if spec.is_file else "Starting camera...")
        w = LiveWorker(spec, self.method_box.currentText().lower(), self.lock_chk.isChecked(),
                       record, self.mirror_chk.isChecked(), Path(OUTPUT_DIR),
                       quality=self.quality_box.currentText(), hands=hands)
        dpr = self.view.devicePixelRatioF()
        w.set_view_size(int(self.view.width() * dpr), int(self.view.height() * dpr))
        self.view.resized.connect(w.set_view_size)
        w.set_pulse_overlay(self.pulse_chk.isChecked())
        w.frame_ready.connect(self.view.set_image)
        w.pulse_view.connect(self.panel.set_pulse_view)
        self.view.consumed.connect(w.frame_consumed)
        w.state_ready.connect(self.panel.update_state)
        w.stats_ready.connect(self._on_stats)
        w.source_ready.connect(self._on_source_ready)
        w.message.connect(lambda m: self.statusBar().showMessage(m, 6000))
        w.failed.connect(self.on_failed)
        w.finished_session.connect(self.on_finished)
        self.worker = w
        self._set_controls(True)
        w.start()

    def on_failed(self, msg: str) -> None:
        import logging
        logging.warning(msg)
        self.statusBar().showMessage(msg)
        if "--selftest" not in sys.argv:
            QMessageBox.warning(self, APP_NAME, msg)

    def on_finished(self, result) -> None:
        w = self.worker
        if w is not None:
            w.wait(5000)
            for sig, slot in ((self.view.consumed, w.frame_consumed),
                              (self.view.resized, w.set_view_size)):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self.worker = None
        self.start_btn.setEnabled(True)
        self._set_controls(False)
        self._update_mode()
        self.rec_lbl.clear()
        self.view.clear("Finished. Press Start to analyse again." if self.file_mode
                        else "Stopped. Press Start for a new session, or Record.")
        if result:
            self.last_out = result["out_dir"]
            self.panel.open_btn.setEnabled(True)
            what = "Recording" if result.get("record_only") else "Report"
            self.statusBar().showMessage(f"{what} saved to {self.last_out}")
            SummaryDialog(self, result, on_analyse=self.analyse_recording).exec()
        self.session_finished.emit(result)

    def analyse_recording(self, path: Path) -> None:
        """Select a just-saved recording in video-file mode; the user presses Start."""
        if self.worker is not None:
            return
        self.set_file(path)
        self.statusBar().showMessage(f"Recording selected: {path.name}. Press Start to analyse it.",
                                     10000)

    def closeEvent(self, ev) -> None:
        self._save_settings()
        if self.worker is not None:
            self.statusBar().showMessage("Saving session...")
            self.worker.stop()
            self.worker.wait(30000)
        ev.accept()


def _labeled(layout, rows) -> list[QLabel]:
    """Add (caption, widget, *extra widgets) rows to a toolbar layout; returns the captions."""
    captions = []
    for caption, *widgets in rows:
        lab = QLabel(caption)
        lab.setStyleSheet("color:#8a9099")
        layout.addWidget(lab)
        for w in widgets:
            layout.addWidget(w)
        layout.addSpacing(8)
        captions.append(lab)
    return captions


def _dropped_video(mime) -> Path | None:
    """The first local video file in a drag-and-drop, or None."""
    if not mime.hasUrls():
        return None
    for url in mime.urls():
        if url.isLocalFile():
            p = Path(url.toLocalFile())
            if p.suffix.lower() in VIDEO_EXTS and p.is_file():
                return p
    return None


class _DeviceScan(QObject):
    """Startup work off the GUI thread: list cameras and microphones, then warm up imports.

    `devices_found` is emitted from the worker thread; the connection to the window is queued,
    so the slot runs on the GUI thread. pygrabber's comtypes initialises COM on the thread that
    imports it, which is this one (its only user)."""
    devices_found = Signal(list, list)

    def run(self) -> None:
        import logging
        cams: list = []
        mics: list = []
        try:
            from vhr.camera import list_cameras
            cams = list_cameras()
        except Exception:  # noqa: BLE001 - shown as "No camera found", details in the log
            logging.exception("Camera enumeration failed")
        try:
            from vhr.audio import list_microphones
            mics = list_microphones()
        except Exception:  # noqa: BLE001 - only "Off" is offered, details in the log
            logging.exception("Microphone enumeration failed")
        self.devices_found.emit(cams, mics)
        _warm_up()


def _warm_up() -> None:
    try:
        import matplotlib  # noqa: F401
        import vhr.face  # noqa: F401
        import vhr.live  # noqa: F401
        import vhr.pipeline  # noqa: F401
    except Exception:  # noqa: BLE001 - the worker reports real import errors
        pass


# =========================================================================== app setup
def app_icon() -> QIcon:
    pm = QPixmap(256, 256)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    path.moveTo(128, 220)
    path.cubicTo(20, 140, 10, 60, 72, 40)
    path.cubicTo(105, 30, 125, 55, 128, 72)
    path.cubicTo(131, 55, 151, 30, 184, 40)
    path.cubicTo(246, 60, 236, 140, 128, 220)
    p.fillPath(path, QColor("#e04848"))
    p.setPen(QPen(QColor("white"), 12, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                  Qt.PenJoinStyle.RoundJoin))
    pts = [(40, 120), (90, 120), (108, 85), (130, 160), (150, 105), (165, 120), (216, 120)]
    for a, b in zip(pts, pts[1:]):
        p.drawLine(QPointF(*a), QPointF(*b))
    p.end()
    return QIcon(pm)


def dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in ((QPalette.ColorRole.Window, "#1d2125"), (QPalette.ColorRole.WindowText, "#d8dce2"),
                      (QPalette.ColorRole.Base, "#15181b"), (QPalette.ColorRole.AlternateBase, "#1d2125"),
                      (QPalette.ColorRole.Text, "#d8dce2"), (QPalette.ColorRole.Button, "#2a2f35"),
                      (QPalette.ColorRole.ButtonText, "#d8dce2"), (QPalette.ColorRole.Highlight, "#3d6fb6"),
                      (QPalette.ColorRole.HighlightedText, "#ffffff"), (QPalette.ColorRole.ToolTipBase, "#2a2f35"),
                      (QPalette.ColorRole.ToolTipText, "#d8dce2")):
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#6b7380"))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#6b7380"))
    app.setPalette(pal)
    app.setFont(QFont("Segoe UI", 9))


def _setup_logging() -> Path:
    """Windowed apps have no console: uncaught errors and fatal crashes go to a log file."""
    import faulthandler
    import logging
    import traceback
    log_dir = Path(OUTPUT_DIR).parent if getattr(sys, "frozen", False) else Path(OUTPUT_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "videohr_live.log"
    logging.basicConfig(filename=path, level=logging.INFO, encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(message)s")
    global _fault_file
    _fault_file = open(path, "a", encoding="utf-8")  # noqa: SIM115 - kept open for faulthandler
    faulthandler.enable(_fault_file)
    if sys.stderr is None:  # pythonw / windowed exe
        sys.stderr = _fault_file
        sys.stdout = _fault_file

    def hook(exc_type, exc, tb):
        logging.error("Uncaught exception:\n%s", "".join(traceback.format_exception(exc_type, exc, tb)))
    sys.excepthook = hook
    threading.excepthook = lambda a: hook(a.exc_type, a.exc_value, a.exc_traceback)
    logging.info("VideoHR Live starting (frozen=%s)", getattr(sys, "frozen", False))
    return path


_fault_file = None


def main() -> int:
    _setup_logging()
    if sys.platform == "win32":  # own taskbar icon instead of python.exe's
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VideoHR.Live")
        except (AttributeError, OSError):
            pass
    os.environ.setdefault("GLOG_minloglevel", "2")  # quieter MediaPipe logging
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    dark_palette(app)
    app.setWindowIcon(app_icon())
    win = MainWindow()
    win.show()
    if "--selftest" in sys.argv:  # --selftest SECONDS RESULT.json: unattended session check
        _selftest(app, win, float(sys.argv[sys.argv.index("--selftest") + 1]),
                  Path(sys.argv[sys.argv.index("--selftest") + 2]))
    return app.exec()


def _selftest(app: QApplication, win: MainWindow, seconds: float, result_path: Path) -> None:
    import json
    info: dict = {"errors": [], "states": 0}

    def finished(r) -> None:
        info.update(out_dir=str(r["out_dir"]) if r else None,
                    files=sorted(r["files"]) if r else None)
        result_path.write_text(json.dumps(info, indent=1, default=str))
        QTimer.singleShot(200, app.quit)

    def begin():
        if "--save-recording" in sys.argv:
            win.rec_chk.setChecked(True)
        win.start(record_only="--record-only" in sys.argv)
        w = win.worker
        w.failed.connect(lambda m: info["errors"].append(m))
        w.state_ready.connect(lambda st: st and info.update(
            states=info["states"] + 1, last_bpm=st.bpm, last_conf=st.confidence))
        w.stats_ready.connect(lambda s_: info.update(stats=s_))
        # The window's signal, not the worker's: a lambda connected here to the worker's
        # finished_session was never called after on_finished, even with the worker kept
        # referenced (PySide6; cause not found).
        win.session_finished.connect(finished)
        QTimer.singleShot(int(seconds * 1000), win.toggle)

    SummaryDialog.exec = lambda self: 0  # no modal dialog
    QTimer.singleShot(1500, begin)


if __name__ == "__main__":
    sys.exit(main())
