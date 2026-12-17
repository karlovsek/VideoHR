"""VideoHR Live - native Windows desktop app for live webcam heart rate and arousal.

Run: python live_app.py   (packaged: "VideoHR Live.exe", see build_live.ps1)

Threads
-------
camera thread      cv2.VideoCapture (DirectShow) -> timestamped frame queue (+ optional recording)
processing thread  FaceTracker on every frame -> LiveAnalyzer.add; tick() once per second;
                   overlay drawn on the newest frame only
UI thread (Qt)     paints the newest frame and the side panel; never blocks on analysis

NOT a lie detector: arousal is physiological activation relative to this session's baseline.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QFont, QIcon, QImage, QPainter,
                           QPainterPath, QPalette, QPen, QPixmap)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QSizePolicy, QTextBrowser,
                               QVBoxLayout, QWidget)

from vhr.config import METHODS, OUTPUT_DIR

APP_NAME = "VideoHR Live"
RESOLUTIONS = {"640 x 480": (640, 480), "1280 x 720": (1280, 720), "1920 x 1080": (1920, 1080)}
TARGET_FACE_PX = 320  # landmarks + skin colour: scale frames so the face is ~this wide
MIN_ANALYSIS_W = 640
DISPLAY_MAX_W = 1280  # initial preview size before the view reports its size
FRAME_TIMEOUT_S = 0.5  # resend a frame if the UI has not painted the previous one by then
DARK_SKIN = 70.0  # mean skin brightness (0-255) below which the pulse signal drowns in noise
SMALL_FACE = 0.15  # face narrower than this share of the frame: ask to move closer
LOCK_AFTER_S = 2.0  # let auto exposure settle before locking it
TREND_S = 120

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
"""

LABEL_COLORS = {"Calm": "#5ac878", "Elevated": "#fabe28", "High": "#eb3c3c",
                "Unreliable": "#969696", "Calibrating": "#78aac8"}


# =========================================================================== processing
def capture_hint(m, st) -> str | None:
    """What the user can change to get a usable signal (None = nothing to say)."""
    if st is not None and st.low_fps:
        return f"Frame rate too low for pulse ({st.input_fps:.0f} fps < 15) - values unreliable"
    if m is None:
        return "No face found - face the camera"
    skin = np.nanmean(m.rgb) if np.isfinite(m.rgb).any() else np.nan
    if np.isfinite(skin) and skin < DARK_SKIN:
        return "Face too dark - add light in front of you (lamp or window facing you)"
    if np.isnan(m.rgb).any():
        return "Part of the face hidden or turned away - face the camera, keep hands off the face"
    if m.bbox[2] - m.bbox[0] < SMALL_FACE:
        return "Face small in the image - move closer to the camera"
    if st is not None and st.motion > 0.5:
        return "Head moving a lot - sit still for a steadier reading"
    return None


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



class LiveWorker(QThread):
    frame_ready = Signal(QImage)
    state_ready = Signal(object)  # LiveState
    stats_ready = Signal(dict)
    message = Signal(str)
    failed = Signal(str)
    finished_session = Signal(object)  # dict with out_dir, summary_md, files or None

    def __init__(self, cam_index: int, size: tuple[int, int], method: str, lock: bool,
                 record: bool, mirror: bool, out_root: Path):
        super().__init__()
        self.cam_index, self.size, self.method = cam_index, size, method
        self.lock, self.record, self.mirror, self.out_root = lock, record, mirror, out_root
        self._stop = threading.Event()
        self._frame_busy = threading.Event()  # UI has not painted the last frame yet
        self.camera = None
        self.view_size = (DISPLAY_MAX_W, 720)
        self._frame_sent = 0.0

    def stop(self) -> None:
        self._stop.set()

    def frame_consumed(self) -> None:
        self._frame_busy.clear()

    def open_camera_settings(self) -> None:
        if self.camera is not None:
            self.camera.request_settings_dialog()

    def set_mirror(self, on: bool) -> None:
        self.mirror = on

    def set_view_size(self, w: int, h: int) -> None:
        """Target size of the preview: frames are scaled here (OpenCV releases the GIL),
        so the UI thread only blits them."""
        self.view_size = (max(w, 16), max(h, 16))

    def run(self) -> None:  # noqa: C901 - linear session flow
        from vhr.camera import Camera
        from vhr.face import FaceTracker
        from vhr.live import LiveAnalyzer
        from vhr.render import Overlay
        from vhr.video import resize_to_width

        t_begin = time.perf_counter()
        self.message.emit("Opening camera and loading face model...")
        # The face model loads while the camera opens (each takes ~1-2 s).
        model: dict = {}

        def load_model():
            try:
                model["tracker"] = FaceTracker(blinks=True)
            except Exception as exc:  # noqa: BLE001 - model missing / download failed
                model["error"] = exc
        loader = threading.Thread(target=load_model, daemon=True)
        loader.start()
        cam = Camera(self.cam_index, *self.size)
        try:
            cam.open()
        except RuntimeError as exc:
            loader.join()
            if "tracker" in model:
                model["tracker"].close()
            self.failed.emit(str(exc))
            self.finished_session.emit(None)
            return
        loader.join()
        if "error" in model:
            cam.stop()
            self.failed.emit(f"Face model could not be loaded: {model['error']}")
            self.finished_session.emit(None)
            return
        tracker = model["tracker"]
        self.camera = cam
        out_dir = self.out_root / f"webcam_{datetime.now():%Y%m%d-%H%M%S}"
        analyzer = LiveAnalyzer(self.method)
        overlay = Overlay(analyzer.overlay_data(), fps=1.0, first=0)

        cam.start()
        if self.record:
            out_dir.mkdir(parents=True, exist_ok=True)
            cam.start_recording(out_dir / "recording.mp4")
        self.message.emit(f"Camera {cam.size[0]}x{cam.size[1]} running "
                          f"(ready in {time.perf_counter() - t_begin:.1f} s)")
        t0 = None
        locked = False
        last_tick = -1.0
        proc_times: deque[float] = deque(maxlen=60)
        last_stats = 0.0
        last_m = None
        frame_ms_max = tick_ms = 0.0
        aw = None
        max_batch = 0
        try:
            while not self._stop.is_set():
                frames = cam.get_all(0.5)
                if cam.error:
                    self.failed.emit(cam.error)
                    break
                if not frames:
                    continue
                if t0 is None:
                    t0 = frames[0].t
                for f in frames:  # every frame feeds the signal
                    a = time.perf_counter()
                    face_frac = None if last_m is None else float(last_m.bbox[2] - last_m.bbox[0])
                    aw, dw = analysis_widths(f.image.shape[1], face_frac, aw)
                    small, _ = resize_to_width(f.image, aw)
                    det, _ = resize_to_width(small, dw)
                    t = f.t - t0
                    last_m = tracker.process(small, det, int(t * 1000))
                    analyzer.add(t, last_m)
                    now = time.perf_counter()
                    proc_times.append(now)
                    frame_ms_max = max(frame_ms_max, 1000 * (now - a))
                newest = frames[-1]
                t_now = newest.t - t0

                if self.lock and not locked and t_now >= LOCK_AFTER_S:
                    cam.request_lock(True)
                    locked = True
                while not cam.messages.empty():
                    self.message.emit(cam.messages.get_nowait())

                if t_now - last_tick >= 1.0:
                    last_tick = t_now
                    a = time.perf_counter()
                    st = analyzer.tick()
                    tick_ms = 1000 * (time.perf_counter() - a)
                    if st is not None:
                        overlay.d = analyzer.overlay_data()
                        self.state_ready.emit(st)
                if len(analyzer.recent_boxes) < 15:
                    overlay._corner = None  # pick the panel corner once the face position is known

                # ---- display: newest frame only, skipped while the UI is still painting
                if (not self._frame_busy.is_set()
                        or time.perf_counter() - self._frame_sent > FRAME_TIMEOUT_S):
                    self._emit_frame(newest, t_now, last_m, analyzer, overlay, cam, proc_times)

                now = time.perf_counter()
                if now - last_stats >= 0.5:
                    last_stats = now
                    pt = list(proc_times)
                    self.stats_ready.emit({
                        "cam_fps": cam.fps,
                        "proc_fps": (len(pt) - 1) / (pt[-1] - pt[0]) if len(pt) > 2 else 0.0,
                        "latency_ms": 1000 * (now - newest.t),
                        "dropped": cam.dropped, "session_s": t_now,
                        "face": last_m is not None, "frame_ms_max": frame_ms_max,
                        "tick_ms": tick_ms, "batch": max_batch})
                    frame_ms_max, max_batch = 0.0, 0
                max_batch = max(max_batch, len(frames))
        except Exception as exc:  # noqa: BLE001 - keep the app alive, report the error
            self.failed.emit(f"Processing error: {exc}")
        finally:
            cam.stop()
            tracker.close()
            self.camera = None

        # ---- reports
        result = None
        if analyzer.ready:
            self.message.emit("Writing session report...")
            try:
                summary, md, files = analyzer.finalize(out_dir, {
                    "camera_index": self.cam_index, "resolution": f"{cam.size[0]}x{cam.size[1]}",
                    "frames_dropped": cam.dropped})
                if self.record and (out_dir / "recording.mp4").exists():
                    files["recording"] = out_dir / "recording.mp4"
                result = {"out_dir": out_dir, "summary_md": md, "files": files}
            except Exception as exc:  # noqa: BLE001
                self.failed.emit(f"Report could not be written: {exc}")
        else:
            if out_dir.exists() and not any(out_dir.iterdir()):
                out_dir.rmdir()
            self.message.emit("Session shorter than 10 s - no report written")
        self.finished_session.emit(result)

    def _emit_frame(self, fr, t_now, m, analyzer, overlay, cam, proc_times) -> None:
        import cv2
        img = fr.image
        vw, vh = self.view_size
        scale = min(vw / img.shape[1], vh / img.shape[0], 1.0)  # never upscale here: the view does
        if abs(scale - 1) > 0.02:
            img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        else:
            img = img.copy()  # the recorder may still be writing this frame
        bbox = polys = None
        if m is not None:
            bbox, polys = m.bbox, m.polys
        if self.mirror:
            img = cv2.flip(img, 1)
            if bbox is not None:
                bbox = np.array([1 - bbox[2], bbox[1], 1 - bbox[0], bbox[3]])
                polys = polys.copy()
                polys[:, 0] = 1 - polys[:, 0]
        st = analyzer.last
        label = st.label if st else ("Calibrating" if m is not None else "Unreliable")
        footer = capture_hint(m, st)
        if footer is None and st is None:
            footer = f"Collecting signal... {max(analyzer.window_s - analyzer.duration, 0):.0f} s"
        overlay.draw_at(img, t_now, bbox, polys, label, footer)
        h, w = img.shape[:2]
        qimg = QImage(img.data, w, h, img.strides[0], QImage.Format.Format_BGR888).copy()
        self._frame_busy.set()
        self._frame_sent = time.perf_counter()
        self.frame_ready.emit(qimg)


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

    def reset(self) -> None:
        for d in (self.t, self.bpm, self.rel, self.aro):
            d.clear()
        self.update()

    def add(self, st) -> None:
        self.t.append(st.t)
        self.bpm.append(st.bpm)
        self.rel.append(st.confidence >= 40)
        self.aro.append(st.arousal)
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
        p.drawText(QRectF(0, r.bottom() + 2, self.width(), 14), Qt.AlignmentFlag.AlignHCenter,
                   f"last {TREND_S // 60} min  -  HR (blue, bold = reliable)  -  arousal (grey)")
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

        lay.addWidget(small("HEART RATE"))
        row = QHBoxLayout()
        self.hr = QLabel("--")
        self.hr.setStyleSheet("font-size:44pt;font-weight:600;color:#f0f0f0")
        unit = QLabel("BPM")
        unit.setStyleSheet("font-size:12pt;color:#8a9099;padding-top:26px")
        row.addWidget(self.hr)
        row.addWidget(unit)
        row.addStretch()
        lay.addLayout(row)

        self.conf_lbl = small("CONFIDENCE  --")
        lay.addWidget(self.conf_lbl)
        self.conf = _bar()
        lay.addWidget(self.conf)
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
        items = [("rmssd", "HRV (RMSSD)"), ("blink", "Blink rate"), ("motion", "Head motion"),
                 ("face", "Face visible"), ("cam", "Camera"), ("proc", "Processing"),
                 ("lat", "Latency"), ("drop", "Dropped frames"), ("time", "Session")]
        for i, (k, name) in enumerate(items):
            grid.addWidget(small(name), i, 0)
            v = QLabel("--")
            v.setStyleSheet("color:#d8dce2;font-size:9pt")
            v.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(v, i, 1)
            self.vals[k] = v
        lay.addLayout(grid)
        lay.addStretch()

        note = QLabel("Physiological arousal relative to your own baseline in this session. "
                      "This is <b>not a lie detector</b>: arousal also rises with talking, "
                      "excitement, movement or poor lighting. Grey values are unreliable.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#8a9099;font-size:8pt")
        lay.addWidget(note)
        self.open_btn = QPushButton("Open last session folder")
        self.open_btn.setEnabled(False)
        lay.addWidget(self.open_btn)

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
        for v in self.vals.values():
            v.setText("--")

    def update_state(self, st) -> None:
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

        def fmt(x, f, unit=""):
            return f"{x:{f}}{unit}" if x is not None and math.isfinite(x) else "--"
        self.vals["rmssd"].setText(fmt(st.rmssd_ms, ".0f", " ms") if reliable else "--")
        self.vals["blink"].setText(fmt(st.blink_rate, ".0f", " /min"))
        self.vals["motion"].setText(fmt(st.motion, ".2f"))
        self.vals["face"].setText(fmt(100 * st.face_ratio, ".0f", " %"))

    def update_stats(self, s: dict) -> None:
        self.vals["cam"].setText(f"{s['cam_fps']:.1f} fps")
        self.vals["proc"].setText(f"{s['proc_fps']:.1f} fps")
        self.vals["lat"].setText(f"{s['latency_ms']:.0f} ms")
        self.vals["drop"].setText(str(s["dropped"]))
        m, sec = divmod(int(s["session_s"]), 60)
        self.vals["time"].setText(f"{m}:{sec:02d}")


class SummaryDialog(QDialog):
    def __init__(self, parent, result: dict):
        super().__init__(parent)
        self.setWindowTitle("Session summary")
        self.resize(920, 820)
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
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1360, 820)
        self.settings = QSettings("VideoHR", "VideoHR Live")
        self.worker: LiveWorker | None = None
        self.last_out: Path | None = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        bar = QFrame()
        bar.setStyleSheet("QFrame{background:#1d2125}")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 8, 12, 8)
        self.cam_box = QComboBox()
        self.cam_box.setMinimumWidth(200)
        self.res_box = QComboBox()
        self.res_box.addItems(list(RESOLUTIONS))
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
        self.rec_chk = QCheckBox("Save recording")
        self.rec_chk.setToolTip("Also save the raw camera video (no overlay). Off: frames are "
                                "only processed in memory; reports hold numbers only.")
        self.settings_btn = QPushButton("Camera settings...")
        self.settings_btn.setEnabled(False)
        self.start_btn = QPushButton("Start")
        self.start_btn.setMinimumWidth(110)
        self._style_start(True)
        for lbl, w in (("Camera", self.cam_box), ("Resolution", self.res_box),
                       ("Method", self.method_box)):
            l_ = QLabel(lbl)
            l_.setStyleSheet("color:#8a9099")
            bl.addWidget(l_)
            bl.addWidget(w)
            if w is self.method_box:
                bl.addWidget(self.method_help_btn)
            bl.addSpacing(8)
        for w in (self.lock_chk, self.mirror_chk, self.rec_chk):
            bl.addWidget(w)
        bl.addStretch()
        bl.addWidget(self.settings_btn)
        bl.addWidget(self.start_btn)
        root.addWidget(bar)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.view = VideoView()
        self.panel = SidePanel()
        body.addWidget(self.view, 1)
        body.addWidget(self.panel)
        root.addLayout(body, 1)

        self.statusBar().setStyleSheet("color:#8a9099")
        self.start_btn.clicked.connect(self.toggle)
        self.settings_btn.clicked.connect(lambda: self.worker and self.worker.open_camera_settings())
        self.mirror_chk.toggled.connect(lambda on: self.worker and self.worker.set_mirror(on))
        self.panel.open_btn.clicked.connect(lambda: self.last_out and open_folder(self.last_out))
        quit_act = QAction("Quit", self, shortcut="Ctrl+Q", triggered=self.close)
        self.addAction(quit_act)
        space = QAction(self, shortcut="Space", triggered=self.toggle)
        self.addAction(space)

        self._load_settings()
        QTimer.singleShot(0, self.refresh_cameras)
        # Import the heavy modules (MediaPipe, SciPy, Matplotlib) while the user picks a camera.
        threading.Thread(target=_warm_up, daemon=True).start()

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
        self.rec_chk.setChecked(False)  # privacy: never remembered as on

    def _save_settings(self) -> None:
        s = self.settings
        s.setValue("window_geometry", self.saveGeometry())
        s.setValue("camera", self.cam_box.currentText())
        s.setValue("resolution", self.res_box.currentText())
        s.setValue("method", self.method_box.currentText())
        s.setValue("lock_exposure", self.lock_chk.isChecked())
        s.setValue("mirror", self.mirror_chk.isChecked())

    def refresh_cameras(self) -> None:
        from vhr.camera import list_cameras
        self.cam_box.clear()
        cams = list_cameras()
        for idx, name in cams:
            self.cam_box.addItem(f"{idx}: {name}", idx)
        if not cams:
            self.cam_box.addItem("No camera found", -1)
            self.start_btn.setEnabled(False)
            self.view.clear("No camera found. Connect a webcam and restart the app.")
            return
        prev = self.settings.value("camera", "")
        if prev and self.cam_box.findText(prev) >= 0:
            self.cam_box.setCurrentText(prev)
        self.statusBar().showMessage(f"{len(cams)} camera(s) found", 4000)

    # ------------------------------------------------------------------ session control
    def _style_start(self, start: bool) -> None:
        col = "#2f7d4f" if start else "#a8383b"
        self.start_btn.setText("Start" if start else "Stop")
        self.start_btn.setStyleSheet(
            f"QPushButton{{background:{col};color:white;font-weight:600;padding:6px 14px;"
            "border-radius:4px}QPushButton:disabled{background:#3a3f45;color:#8a9099}")

    def _set_controls(self, running: bool) -> None:
        for w in (self.cam_box, self.res_box, self.method_box, self.lock_chk, self.rec_chk):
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

    def start(self) -> None:
        idx = self.cam_box.currentData()
        if idx is None or idx < 0:
            return
        self._save_settings()
        self.panel.reset()
        self.view.clear("Starting camera...")
        w = LiveWorker(idx, RESOLUTIONS[self.res_box.currentText()],
                       self.method_box.currentText().lower(), self.lock_chk.isChecked(),
                       self.rec_chk.isChecked(), self.mirror_chk.isChecked(), Path(OUTPUT_DIR))
        dpr = self.view.devicePixelRatioF()
        w.set_view_size(int(self.view.width() * dpr), int(self.view.height() * dpr))
        self.view.resized.connect(w.set_view_size)
        w.frame_ready.connect(self.view.set_image)
        self.view.consumed.connect(w.frame_consumed)
        w.state_ready.connect(self.panel.update_state)
        w.stats_ready.connect(self.panel.update_stats)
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
        self.view.clear("Stopped. Press Start for a new session.")
        if result:
            self.last_out = result["out_dir"]
            self.panel.open_btn.setEnabled(True)
            self.statusBar().showMessage(f"Report saved to {self.last_out}")
            SummaryDialog(self, result).exec()

    def closeEvent(self, ev) -> None:
        self._save_settings()
        if self.worker is not None:
            self.statusBar().showMessage("Saving session...")
            self.worker.stop()
            self.worker.wait(30000)
        ev.accept()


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

    def begin():
        win.start()
        w = win.worker
        w.failed.connect(lambda m: info["errors"].append(m))
        w.state_ready.connect(lambda st: info.update(states=info["states"] + 1, last_bpm=st.bpm,
                                                     last_conf=st.confidence))
        w.stats_ready.connect(lambda s_: info.update(stats=s_))
        w.finished_session.connect(lambda r: (info.update(
            out_dir=str(r["out_dir"]) if r else None,
            files=sorted(r["files"]) if r else None),
            result_path.write_text(json.dumps(info, indent=1, default=str)),
            QTimer.singleShot(200, app.quit)))
        QTimer.singleShot(int(seconds * 1000), win.toggle)

    SummaryDialog.exec = lambda self: 0  # no modal dialog
    QTimer.singleShot(1500, begin)


if __name__ == "__main__":
    sys.exit(main())
