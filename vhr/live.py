"""Live (webcam) analysis engine: incremental HR, confidence and arousal from timestamped frames.

The file pipeline assumes a constant frame rate. A camera does not deliver one: frames arrive
with jitter, and some are dropped when processing falls behind. `LiveAnalyzer` therefore stores
every measurement with its real capture time. Once per second it resamples the recent past onto
a uniform grid (LIVE_FS) and runs the same signal code as the file pipeline on it:
`rppg.extract_pulse`, `rppg.window_estimate`, `hrv`, `stress.confidence`, `stress.arousal`.

Arousal baseline: a file uses the whole clip. Live there is no whole clip, so the baseline
expands. Until CALIBRATION_S reliable seconds have been seen the label is "Calibrating" and no
score is shown. After that, each new second is scored against everything seen so far.

`finalize()` resamples the whole session and runs `pipeline.analyze_signals` on it, so the
saved reports are computed exactly like the reports of a video file.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import hrv as hrv_mod
from . import rppg, stress
from .face import ROI_NAMES, FrameMeasure

LIVE_FS = 30.0  # uniform analysis grid (Hz)
MAX_GAP_S = 0.25  # longer gaps between samples count as missing data
HISTORY_S = 34.0  # trailing span for HRV and blink rate (30 s window + filter margin)
CALIBRATION_S = 60  # reliable seconds before arousal is scored
MIN_FPS = 15.0  # below this the effective frame rate is too low for rPPG


@dataclass
class LiveState:
    """One per-second live estimate. Times are seconds since the session started."""
    t: float
    bpm: float
    bpm_raw: float
    snr_db: float
    confidence: float
    arousal: float  # NaN while calibrating
    label: str
    calibration: float  # 0..1 share of the reliable seconds needed for the baseline
    rmssd_ms: float
    blink_rate: float
    motion: float
    face_ratio: float
    input_fps: float  # measurements per second over the analysis window
    low_fps: bool


class _Samples:
    """Growable per-frame arrays (amortized O(1) append)."""

    def __init__(self, n_rois: int, cap: int = 4096):
        self.n = 0
        self.t = np.zeros(cap)
        self.rgb = np.full((cap, n_rois, 3), np.nan)
        self.face = np.zeros(cap, bool)
        self.blink = np.full(cap, np.nan)
        self.pose = np.full((cap, 5), np.nan)

    def _grow(self) -> None:
        cap = 2 * len(self.t)
        for name in ("t", "rgb", "face", "blink", "pose"):
            old = getattr(self, name)
            new = np.full((cap,) + old.shape[1:], np.nan if old.dtype != bool else False,
                          dtype=old.dtype)
            new[:self.n] = old[:self.n]
            setattr(self, name, new)

    def append(self, t: float, m: FrameMeasure | None) -> None:
        if self.n == len(self.t):
            self._grow()
        i = self.n
        self.t[i] = t
        if m is not None:
            self.rgb[i], self.face[i], self.blink[i], self.pose[i] = m.rgb, True, m.blink, m.pose
        else:
            self.rgb[i], self.face[i], self.blink[i], self.pose[i] = np.nan, False, np.nan, np.nan
        self.n += 1

    def since(self, t0: float) -> slice:
        return slice(int(np.searchsorted(self.t[:self.n], t0, side="left")), self.n)


def _valid_on_grid(ts: np.ndarray, grid: np.ndarray, max_gap: float) -> np.ndarray:
    """True where a grid time lies between two samples at most `max_gap` apart
    (or within half a grid step of the first/last sample)."""
    if len(ts) == 0:
        return np.zeros(len(grid), bool)
    j = np.searchsorted(ts, grid)
    inside = (j > 0) & (j < len(ts))
    jl, jr = np.clip(j - 1, 0, len(ts) - 1), np.clip(j, 0, len(ts) - 1)
    ok = inside & (ts[jr] - ts[jl] <= max_gap)
    tol = 0.5 / LIVE_FS + 1e-6
    ok |= np.abs(ts[jl] - grid) <= tol
    ok |= np.abs(ts[jr] - grid) <= tol
    return ok


def resample(ts: np.ndarray, x: np.ndarray, grid: np.ndarray, group: int | None = None,
             max_gap: float = MAX_GAP_S) -> np.ndarray:
    """Linear interpolation of (N, ...) samples taken at times `ts` onto `grid`.

    Samples are NaN where not measured. Columns are interpolated in independent groups of
    `group` columns (e.g. 3 = one RGB triple per ROI; default: all columns together). A group
    is NaN on the grid wherever its finite samples are more than `max_gap` apart."""
    shape = x.shape[1:]
    flat = x.reshape(len(x), -1)
    c_all = flat.shape[1]
    g = group or c_all
    out = np.full((len(grid), c_all), np.nan)
    for c0 in range(0, c_all, g):
        cols = slice(c0, c0 + g)
        ok = np.all(np.isfinite(flat[:, cols]), axis=1)
        if ok.sum() < 2:
            continue
        tsf = ts[ok]
        valid = _valid_on_grid(tsf, grid, max_gap)
        for c in range(c0, c0 + g):
            out[valid, c] = np.interp(grid[valid], tsf, flat[ok, c])
    return out.reshape((len(grid),) + shape)


def resample_face(ts: np.ndarray, face: np.ndarray, grid: np.ndarray,
                  max_gap: float = MAX_GAP_S) -> np.ndarray:
    """Face-present flag on the grid: nearest sample, False across gaps."""
    if len(ts) == 0:
        return np.zeros(len(grid), bool)
    j = np.clip(np.searchsorted(ts, grid), 1, max(len(ts) - 1, 1))
    jl = np.clip(j - 1, 0, len(ts) - 1)
    jr = np.clip(j, 0, len(ts) - 1)
    near = np.where(np.abs(ts[jr] - grid) < np.abs(ts[jl] - grid), jr, jl)
    return face[near] & _valid_on_grid(ts, grid, max_gap)


class LiveAnalyzer:
    """Feed `add(t, measure)` for every processed frame; call `tick()` about once per second."""

    def __init__(self, method: str = "pos", window_s: float = 10.0, blinks: bool = True,
                 min_hz: float = 0.7, max_hz: float = 3.5, calibration_s: int = CALIBRATION_S):
        self.method, self.window_s, self.blinks = method, window_s, blinks
        self.lo, self.hi = min_hz, max_hz
        self.calibration_s = calibration_s
        self.samples = _Samples(len(ROI_NAMES))
        self._nfft = rppg.hr_nfft(int(round(window_s * LIVE_FS)))
        self._prev_f: float | None = None
        self.hist: dict[str, list] = {k: [] for k in (
            "t", "bpm", "bpm_raw", "snr", "conf", "rmssd", "sdnn", "blink_rate", "motion",
            "face_ratio", "arousal", "label", "roi_bpm", "roi_snr")}
        self.recent_boxes: deque[np.ndarray] = deque(maxlen=300)
        self.last: LiveState | None = None

    # ------------------------------------------------------------------ input
    def add(self, t: float, m: FrameMeasure | None) -> None:
        """One processed frame at capture time `t` (s since session start, increasing)."""
        if self.samples.n and t <= self.samples.t[self.samples.n - 1]:
            return  # out of order or duplicate
        self.samples.append(t, m)
        if m is not None:
            self.recent_boxes.append(m.bbox)

    @property
    def duration(self) -> float:
        s = self.samples
        return float(s.t[s.n - 1] - s.t[0]) if s.n > 1 else 0.0

    @property
    def ready(self) -> bool:
        return self.duration >= self.window_s

    def _grid_arrays(self, t0: float, t1: float):
        """Resample samples in [t0, t1] onto a uniform grid that ends at t1."""
        s = self.samples
        n = max(int(np.floor((t1 - t0) * LIVE_FS)) + 1, 2)
        grid = t1 - (n - 1 - np.arange(n)) / LIVE_FS
        sl = s.since(t0 - 2 * MAX_GAP_S)
        ts = s.t[sl]
        rgb = resample(ts, s.rgb[sl], grid, group=3)
        face = resample_face(ts, s.face[sl], grid)
        blink = resample(ts, s.blink[sl][:, None], grid)[:, 0]
        pose = resample(ts, s.pose[sl], grid)
        return grid, rgb, face, blink, pose, len(ts)

    # ------------------------------------------------------------------ per-second update
    def tick(self) -> LiveState | None:
        """Estimate HR, confidence and arousal for the newest second. None until `ready`."""
        if not self.ready:
            return None
        from .pipeline import head_motion  # local import: pipeline pulls in rendering

        s = self.samples
        t1 = float(s.t[s.n - 1])
        span = min(HISTORY_S, t1 - float(s.t[0]))
        grid, rgb, face, blink, pose, n_raw = self._grid_arrays(t1 - span, t1)
        W = min(int(round(self.window_s * LIVE_FS)), len(grid))
        R = rgb.shape[1]

        valid = np.all(np.isfinite(rgb), axis=2)
        pulses = np.zeros((len(grid), R))
        for r in range(R):
            if valid[:, r].mean() > 0.05:
                pulses[:, r] = rppg.extract_pulse(rgb[:, r], LIVE_FS, self.method, self.lo, self.hi)
        roi_bpm, roi_snr, f0, snr = rppg.window_estimate(
            pulses[-W:], valid[-W:], LIVE_FS, self.lo, self.hi, self._nfft, self._prev_f)
        bpm_raw = np.nan if f0 is None else f0 * 60
        if f0 is not None:
            self._prev_f = f0

        h = self.hist
        h["bpm_raw"].append(bpm_raw)
        bpm = self._smooth(bpm_raw)

        face_ratio = float(face[-W:].mean())
        motion_f = head_motion(pose, LIVE_FS)
        mw = motion_f[-W:]
        m2 = motion_f[-int(2 * LIVE_FS):]
        motion_win = float(np.nanmean(mw)) if np.isfinite(mw).any() else np.nan
        motion_s = float(np.nanmean(m2)) if np.isfinite(m2).any() else np.nan

        conf = float(stress.confidence(np.array([snr]), np.array([face_ratio]),
                                       np.array([motion_win]), roi_bpm[None], np.array([bpm]))[0])

        # HRV over the trailing ~30 s: centre a 60 s window on the newest time.
        rmssd = sdnn = np.nan
        if span >= 20:
            recent_snr = np.array(h["roi_snr"][-30:] + [roi_snr])
            pulse = rppg.fuse_pulses(pulses, recent_snr)
            bpm_track = np.array(h["bpm"][-30:] + [bpm])
            peaks = hrv_mod.detect_peaks(pulse, LIVE_FS, bpm_track)
            ibi_t, ibi = hrv_mod.clean_ibis(peaks, LIVE_FS)
            r_, s_ = hrv_mod.rolling_hrv(ibi_t, ibi, np.array([span]), window_s=60.0)
            rmssd, sdnn = float(r_[0]), float(s_[0])

        brate = np.nan
        if self.blinks:
            onsets = hrv_mod.detect_blinks(blink, LIVE_FS)
            brate = float(hrv_mod.blink_rate(onsets, face, LIVE_FS, np.array([span]),
                                             window_s=60.0)[0])

        for k, v in (("t", t1), ("bpm", bpm), ("snr", snr), ("conf", conf), ("rmssd", rmssd),
                     ("sdnn", sdnn), ("blink_rate", brate), ("motion", motion_s),
                     ("face_ratio", face_ratio), ("roi_bpm", roi_bpm), ("roi_snr", roi_snr)):
            h[k].append(v)

        # Arousal against the expanding baseline (everything seen so far).
        conf_h = np.array(h["conf"])
        rel = conf_h >= stress.RELIABLE_CONF
        calib = min(int(rel.sum()) / max(self.calibration_s, 1), 1.0)
        rmssd_trusted = np.where(rel, np.array(h["rmssd"]), np.nan)
        aro = stress.arousal(np.array(h["bpm"]), conf_h, rmssd_trusted,
                             np.array(h["blink_rate"]) if self.blinks else None,
                             np.array(h["motion"]))
        if calib < 1.0:
            score, label = np.nan, ("Calibrating" if conf >= stress.RELIABLE_CONF else "Unreliable")
        else:
            score, label = float(aro.score[-1]), aro.labels[-1]
        h["arousal"].append(score)
        h["label"].append(label)

        win_raw = s.since(t1 - self.window_s)
        in_fps = (win_raw.stop - win_raw.start) / self.window_s
        self.last = LiveState(
            t=t1, bpm=bpm, bpm_raw=bpm_raw, snr_db=snr, confidence=conf, arousal=score,
            label=label, calibration=calib, rmssd_ms=rmssd, blink_rate=brate, motion=motion_s,
            face_ratio=face_ratio, input_fps=in_fps, low_fps=in_fps < MIN_FPS)
        return self.last

    def _smooth(self, bpm_raw: float, kernel: int = 5, max_jump: float = 12.0) -> float:
        """Causal version of `rppg.smooth_track`: median of the last `kernel` raw estimates,
        step limited to `max_jump` BPM per second."""
        if not np.isfinite(bpm_raw):
            return np.nan
        raw = np.array(self.hist["bpm_raw"][-kernel:])
        x = float(np.median(raw[np.isfinite(raw)]))
        prev = next((b for b in reversed(self.hist["bpm"]) if np.isfinite(b)), None)
        if prev is not None and abs(x - prev) > max_jump:
            x = prev + np.sign(x - prev) * max_jump
        return x

    # ------------------------------------------------------------------ overlay
    def overlay_data(self) -> dict:
        """Per-second arrays in the format `render.Overlay` expects (time axis = session s)."""
        h = self.hist
        boxes = np.array(self.recent_boxes) if self.recent_boxes else np.zeros((0, 4))
        return {"t": np.array(h["t"], float), "bpm": np.array(h["bpm"], float),
                "conf": np.array(h["conf"], float), "arousal": np.array(h["arousal"], float),
                "labels": list(h["label"]), "bbox": boxes, "face": np.ones(len(boxes), bool)}

    # ------------------------------------------------------------------ session end
    def finalize(self, out_dir: Path, meta: dict | None = None, title: str | None = None):
        """Resample the whole session, run the file pipeline's signal analysis on it and write
        the reports. `meta` entries override the summary's defaults (e.g. source, source_name).
        Returns (summary dict, markdown, {name: path}) or None if too short."""
        from . import report
        from .pipeline import analyze_signals, write_reports

        s = self.samples
        if not self.ready:
            return None
        t0, t1 = float(s.t[0]), float(s.t[s.n - 1])
        n = int(np.floor((t1 - t0) * LIVE_FS)) + 1
        grid = t0 + np.arange(n) / LIVE_FS
        ts = s.t[:s.n]
        rgb = resample(ts, s.rgb[:s.n], grid, group=3)
        face = resample_face(ts, s.face[:s.n], grid)
        blink = resample(ts, s.blink[:s.n, None], grid)[:, 0]
        pose = resample(ts, s.pose[:s.n], grid)
        sig = analyze_signals(rgb, face, blink, pose, LIVE_FS, self.method, self.lo, self.hi,
                              self.window_s, 1.0, self.blinks)

        # What the user saw live, on the report's time axis.
        h = self.hist
        t_rep = t0 + sig.series["time_s"]
        th = np.array(h["t"], float)
        for key, src in (("bpm_live", "bpm"), ("confidence_live", "conf"),
                         ("arousal_live", "arousal")):
            y = np.array(h[src], float)
            ok = np.isfinite(y)
            sig.series[key] = (np.interp(t_rep, th[ok], y[ok], left=np.nan, right=np.nan)
                               if ok.sum() >= 2 else np.full(len(t_rep), np.nan))

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dur = t1 - t0
        info = {
            "source": "webcam", "source_name": "webcam",
            "clip_start": report.fmt_ts(t0), "clip_end": report.fmt_ts(t1),
            "clip_start_s": round(t0, 2), "duration_s": round(dur, 1),
            "fps": LIVE_FS, "method": self.method,
            "frames_analyzed": int(s.n), "input_fps_mean": round(s.n / max(dur, 1e-6), 2),
            "face_detected_pct": round(100 * float(s.face[:s.n].mean()), 1),
            "blinks_detected": int(len(sig.blink_onsets)),
            "processing_s": None, "speed_x_realtime": None,
            "arousal_note": ("Report arousal uses the whole session as baseline; the live "
                             "column arousal_live used the expanding baseline shown on screen."),
            **(meta or {}),
        }
        return write_reports(out_dir, info, sig, t0,
                             title=f"{title or 'Webcam session'}  |  {self.method.upper()}")
