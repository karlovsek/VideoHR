"""Breathing rate (EXPERIMENTAL, unvalidated) from chest/shoulder motion and head bob.

Breathing lifts the shoulders and chest and slightly moves the head. Two sources are measured
per frame: the vertical optical flow in a region below the face (`chest_motion`) and the
vertical nose position from the face tracker. Over a 30 s window each is band-passed to
0.1-0.6 Hz (6-36 breaths/min) and its spectral peak is taken. Both are analysed as velocities
(flow as measured, nose position differentiated): drift and random-walk head motion then have a
flat spectrum instead of piling power at the low band edge; peaks are fused by how
dominant they are. Talking breaks the breathing rhythm, so speech lowers the confidence.

No contact reference was available, so the rate is shown as experimental (docs/RESEARCH.md).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import signal

LO_HZ, HI_HZ = 0.1, 0.6
MIN_WINDOW_S = 20.0
PEAK_HW_HZ = 0.025  # half-width of the band counted as "the peak"
# Confidence: peak share (velocity domain) mapped linearly from SHARE_LO (0) to SHARE_HI (1).
# Noise-only 30 s windows give a share of 0.27 (median) and 0.45 (97th percentile), because
# the band holds only ~15 frequency bins; a breathing sine at SNR 1 gives ~0.63.
SHARE_LO, SHARE_HI = 0.42, 0.70
AGREE_PER_MIN = 3.0
RELIABLE = 40.0
FLOW_W = 128  # chest region is resized to this width for the optical flow


def chest_region(bbox: np.ndarray, w: int, h: int) -> tuple[int, int, int, int] | None:
    """Pixel box below the face: x = face box +- 0.6 face widths, y = chin + 0.3 .. 1.3 widths."""
    x0, y0, x1, y1 = np.asarray(bbox, float) * (w, h, w, h)
    fw = x1 - x0
    if fw < 8:
        return None
    rx0, rx1 = int(max(x0 - 0.6 * fw, 0)), int(min(x1 + 0.6 * fw, w))
    ry0, ry1 = int(y1 + 0.3 * fw), int(min(y1 + 1.3 * fw, h))
    if ry1 - ry0 < 0.3 * fw or rx1 - rx0 < fw:
        return None
    return rx0, ry0, rx1, ry1


def chest_motion(prev_gray: np.ndarray, gray: np.ndarray, bbox: np.ndarray) -> float:
    """Median vertical optical flow (in face widths per frame) of the chest/shoulder region
    between two consecutive grey frames of the same size. NaN if the region is out of frame."""
    h, w = gray.shape[:2]
    r = chest_region(bbox, w, h)
    if r is None or prev_gray.shape != gray.shape:
        return float("nan")
    x0, y0, x1, y1 = r
    a, b = prev_gray[y0:y1, x0:x1], gray[y0:y1, x0:x1]
    # Breathing moves the whole chest/shoulder area: FLOW_W px wide is plenty and ~10x cheaper
    # than half resolution (the flow runs on every frame).
    scale = max((x1 - x0) / FLOW_W, 1.0)
    if scale > 1.0:
        size = (FLOW_W, max(int(round((y1 - y0) / scale)), 8))
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(np.ascontiguousarray(a), np.ascontiguousarray(b), None,
                                        0.5, 2, 9, 2, 5, 1.1, 0)
    fw = (bbox[2] - bbox[0]) * w
    return float(np.median(flow[..., 1]) * scale / max(fw, 1.0))


def _fill(x: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros_like(x), 0.0
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok]), float(ok.mean())


def _peak(x: np.ndarray, fs: float) -> tuple[float, float]:
    """(peak frequency Hz, share of band power around the peak) of a band-passed series."""
    x = x - x.mean()
    if len(x) < 3 * fs or x.std() < 1e-12:
        return float("nan"), 0.0
    b, a = signal.butter(2, [LO_HZ, HI_HZ], btype="band", fs=fs)
    y = signal.filtfilt(b, a, x)
    nfft = int(2 ** np.ceil(np.log2(len(y) * 8)))
    f, p = signal.periodogram(y, fs, window="hann", nfft=nfft, detrend="linear")
    band = (f >= LO_HZ) & (f <= HI_HZ)
    if not band.any() or p[band].sum() <= 0:
        return float("nan"), 0.0
    fb, pb = f[band], p[band]
    i = int(np.argmax(pb))
    if fb[i] - LO_HZ < PEAK_HW_HZ or HI_HZ - fb[i] < PEAK_HW_HZ:
        return float("nan"), 0.0  # maximum on a band edge: spectral slope/leakage, not a peak
    share = pb[np.abs(fb - fb[i]) <= PEAK_HW_HZ].sum() / pb.sum()
    return float(fb[i]), float(share)


def estimate_resp(chest: np.ndarray | None, nose_y: np.ndarray | None, fs: float,
                  speech_frac: float = 0.0) -> tuple[float, float]:
    """Breathing rate (per min) and confidence (0-100) for one window of per-frame samples
    on a uniform grid at `fs`. chest = per-frame vertical flow (integrated here), nose_y =
    vertical nose position; either may be None. NaN rate if neither source is usable."""
    est = []
    for x, differentiate in ((chest, False), (nose_y, True)):
        if x is None or len(x) < MIN_WINDOW_S * fs:
            continue
        xf, valid = _fill(x)
        if valid < 0.6:
            continue
        if differentiate:
            xf = np.diff(xf, prepend=xf[0])
        f, share = _peak(xf, fs)
        if np.isfinite(f):
            est.append((60.0 * f, share))
    if not est:
        return float("nan"), 0.0
    shares = np.array([s for _, s in est])
    rates = np.array([r for r, _ in est])
    qs = np.clip((shares - SHARE_LO) / (SHARE_HI - SHARE_LO), 0, 1)
    best = int(np.argmax(shares))
    rate = float(rates[best])
    if len(est) == 2:
        if abs(rates[0] - rates[1]) <= AGREE_PER_MIN:  # independent sources agree
            rate = float(np.average(rates, weights=shares))
            q = min(1.0, 0.6 * qs.max() + 0.4 * qs.min() + 0.2)
        else:
            q = 0.6 * qs.max()
    else:
        q = 0.7 * qs[0]
    sp = 0.0 if not np.isfinite(speech_frac) else float(np.clip(speech_frac, 0, 1))
    conf = 100.0 * q * (1.0 - 0.6 * sp)
    return rate, float(conf)


def resp_track(chest: np.ndarray | None, nose_y: np.ndarray | None, fs: float, t: np.ndarray,
               speech_frac: np.ndarray | None = None, window_s: float = 30.0
               ) -> tuple[np.ndarray, np.ndarray]:
    """Centred `window_s` estimates at each time in `t` (s from the start of the arrays)."""
    n = len(chest) if chest is not None else len(nose_y)
    half = int(window_s * fs / 2)
    rate, conf = np.full(len(t), np.nan), np.zeros(len(t))
    for i, tc in enumerate(t):
        c = int(round(tc * fs))
        a, b = max(c - half, 0), min(c + half, n)
        if b - a < MIN_WINDOW_S * fs:  # near the ends: shift the window inside
            a, b = max(min(a, n - 2 * half), 0), min(max(b, 2 * half), n)
        sp = float(speech_frac[i]) if speech_frac is not None else 0.0
        rate[i], conf[i] = estimate_resp(None if chest is None else chest[a:b],
                                         None if nose_y is None else nose_y[a:b], fs, sp)
    return rate, conf
