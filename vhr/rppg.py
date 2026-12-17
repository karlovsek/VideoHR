"""Classical rPPG methods (POS, CHROM, GREEN) and windowed heart-rate estimation.

References
----------
POS:   Wang, den Brinker, Stuijk, de Haan, "Algorithmic Principles of Remote PPG",
       IEEE TBME 64(7), 2017.
CHROM: de Haan & Jeanne, "Robust Pulse Rate From Chrominance-Based rPPG",
       IEEE TBME 60(10), 2013  (also defines the SNR metric used here).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal

EPS = 1e-9


# --------------------------------------------------------------------------- helpers
def fill_gaps(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate NaN rows of an (N, C) or (N,) array.

    Returns (filled, valid_mask). Leading/trailing gaps take the nearest valid value.
    If nothing is valid the result is all zeros.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    valid = np.all(np.isfinite(x), axis=1)
    out = np.zeros_like(x)
    if valid.sum() == 0:
        return (out[:, 0] if squeeze else out), valid
    idx = np.arange(len(x))
    for c in range(x.shape[1]):
        out[:, c] = np.interp(idx, idx[valid], x[valid, c])
    return (out[:, 0] if squeeze else out), valid


@lru_cache(maxsize=32)
def _butter_sos(order: int, lo: float, hi: float, fps: float) -> np.ndarray:
    return signal.butter(order, [lo, hi], btype="bandpass", fs=fps, output="sos")


def bandpass(x: np.ndarray, fps: float, lo: float, hi: float, order: int = 3) -> np.ndarray:
    hi = min(hi, 0.45 * fps)
    sos = _butter_sos(order, float(lo), float(hi), float(fps))
    if len(x) <= 3 * (2 * order + 1):
        return x - np.mean(x)
    return signal.sosfiltfilt(sos, x, axis=0)


def _overlap_add(rgb: np.ndarray, fps: float, win_s: float, fn) -> np.ndarray:
    """Apply `fn(normalized_window) -> 1D pulse` over sliding windows (step 1 frame)."""
    n = len(rgb)
    l = max(int(round(win_s * fps)), 2)
    h = np.zeros(n)
    if n < l:
        l = n
    for start in range(0, n - l + 1):
        c = rgb[start:start + l]
        mu = c.mean(axis=0)
        if np.any(mu <= EPS):
            continue
        cn = c / mu
        p = fn(cn)
        sd = p.std()
        if sd > EPS:
            h[start:start + l] += (p - p.mean()) / sd
    return h


# --------------------------------------------------------------------------- methods
def pos(rgb: np.ndarray, fps: float, win_s: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin pulse extraction. rgb: (N, 3) mean skin colour."""
    # Vectorized implementation of the overlap-add loop for speed on long clips.
    rgb = np.asarray(rgb, dtype=np.float64)
    n = len(rgb)
    l = min(max(int(round(win_s * fps)), 2), n)
    if n < 2:
        return np.zeros(n)
    win = np.lib.stride_tricks.sliding_window_view(rgb, l, axis=0)  # (n-l+1, 3, l)
    mu = win.mean(axis=2, keepdims=True)
    cn = win / np.maximum(mu, EPS)
    s1 = cn[:, 1] - cn[:, 2]  # G - B
    s2 = -2 * cn[:, 0] + cn[:, 1] + cn[:, 2]  # -2R + G + B
    alpha = s1.std(axis=1, keepdims=True) / np.maximum(s2.std(axis=1, keepdims=True), EPS)
    p = s1 + alpha * s2
    p = p - p.mean(axis=1, keepdims=True)
    sd = p.std(axis=1, keepdims=True)
    p = np.where(sd > EPS, p / np.maximum(sd, EPS), 0.0)
    h = np.zeros(n)
    # overlap-add: sum diagonals
    for k in range(l):
        h[k:k + p.shape[0]] += p[:, k]
    return h


def chrom(rgb: np.ndarray, fps: float, win_s: float = 1.6) -> np.ndarray:
    """Chrominance-based pulse extraction (windowed alpha tuning)."""
    # Vectorized equivalent of _overlap_add(rgb, fps, max(win_s, 1.6), fn) with
    # fn(cn) = x - std(x)/std(y) * y (see chrom_reference). Larger window than POS so the
    # in-window chrominance statistics are stable.
    rgb = np.asarray(rgb, dtype=np.float64)
    n = len(rgb)
    l = min(max(int(round(max(win_s, 1.6) * fps)), 2), n)
    if n < 2:
        return np.zeros(n)
    win = np.lib.stride_tricks.sliding_window_view(rgb, l, axis=0)  # (n-l+1, 3, l)
    mu = win.mean(axis=2, keepdims=True)
    ok = np.all(mu[:, :, 0] > EPS, axis=1)
    cn = win / np.where(mu > EPS, mu, 1.0)
    x = 3 * cn[:, 0] - 2 * cn[:, 1]
    y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
    alpha = x.std(axis=1, keepdims=True) / np.maximum(y.std(axis=1, keepdims=True), EPS)
    p = x - alpha * y
    p = p - p.mean(axis=1, keepdims=True)
    sd = p.std(axis=1, keepdims=True)
    p = np.where((sd > EPS) & ok[:, None], p / np.maximum(sd, EPS), 0.0)
    h = np.zeros(n)
    for k in range(l):
        h[k:k + p.shape[0]] += p[:, k]
    return h


def chrom_reference(rgb: np.ndarray, fps: float, win_s: float = 1.6) -> np.ndarray:
    """Straightforward overlap-add CHROM (kept to test the vectorized version)."""
    rgb = np.asarray(rgb, dtype=np.float64)

    def fn(cn: np.ndarray) -> np.ndarray:
        x = 3 * cn[:, 0] - 2 * cn[:, 1]
        y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        alpha = x.std() / max(y.std(), EPS)
        return x - alpha * y

    return _overlap_add(rgb, fps, max(win_s, 1.6), fn)


def green(rgb: np.ndarray, fps: float, win_s: float = 1.6) -> np.ndarray:
    """Baseline: normalized, inverted green channel (blood absorbs green)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    g = rgb[:, 1]
    mu = np.convolve(g, np.ones(int(fps)) / int(fps), mode="same") if len(g) > fps else g.mean()
    return -(g / np.maximum(mu, EPS) - 1.0)


METHOD_FNS = {"pos": pos, "chrom": chrom, "green": green}


def extract_pulse(rgb: np.ndarray, fps: float, method: str, lo: float, hi: float) -> np.ndarray:
    """Gap-filled RGB -> band-passed pulse waveform."""
    filled, _ = fill_gaps(rgb)
    raw = METHOD_FNS[method](filled, fps)
    return bandpass(raw, fps, lo, hi)


# --------------------------------------------------------------------------- spectra
def spectrum(x: np.ndarray, fps: float, nfft: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed, zero-padded periodogram."""
    n = len(x)
    if nfft is None:
        nfft = max(4096, 1 << int(np.ceil(np.log2(max(n, 2)))))
    f, p = signal.periodogram(x - x.mean(), fs=fps, window="hann", nfft=nfft, detrend=False)
    return f, p


def snr_db(f: np.ndarray, p: np.ndarray, f0: float, lo: float, hi: float,
           tol: float = 0.1) -> float:
    """de Haan SNR: power near f0 and its 1st harmonic vs. remaining in-band power."""
    band = (f >= lo) & (f <= max(hi, 2 * f0 + 2 * tol))
    sig = band & ((np.abs(f - f0) <= tol) | (np.abs(f - 2 * f0) <= 2 * tol))
    noise = band & ~sig
    ps, pn = p[sig].sum(), p[noise].sum()
    if ps <= 0 or pn <= 0:
        return -20.0
    return float(10 * np.log10(ps / pn))


@dataclass
class HRTrack:
    """Per-second heart-rate estimates."""
    t: np.ndarray  # seconds relative to clip start (window centres)
    bpm: np.ndarray  # fused + tracked + smoothed BPM
    bpm_raw: np.ndarray  # fused spectrum peak before smoothing
    snr: np.ndarray  # SNR (dB) of fused spectrum at the chosen peak
    roi_bpm: np.ndarray  # (T, n_rois) per-ROI peak BPM
    roi_snr: np.ndarray  # (T, n_rois) per-ROI SNR (dB)
    pulse: np.ndarray  # fused band-passed pulse waveform (per frame)


def hr_nfft(win: int) -> int:
    return max(8192, 1 << int(np.ceil(np.log2(max(win, 2)))))


def window_estimate(pulses: np.ndarray, valid: np.ndarray, fps: float, lo: float, hi: float,
                    nfft: int, prev_f: float | None = None
                    ) -> tuple[np.ndarray, np.ndarray, float | None, float]:
    """Spectral HR estimate for one window with SNR-weighted ROI fusion.

    pulses / valid: (W, R) samples of the window. prev_f: previous fused peak (Hz) for the
    continuity prior. Returns (roi_bpm (R,), roi_snr (R,), f0 Hz or None, fused SNR dB).
    """
    r = pulses.shape[1]
    roi_bpm = np.full(r, np.nan)
    roi_snr = np.full(r, np.nan)
    fused = None
    weights = 0.0
    f_axis = None
    for k in range(r):
        if valid[:, k].mean() < 0.5:
            continue
        f, p = spectrum(pulses[:, k], fps, nfft)
        f_axis = f
        band = (f >= lo) & (f <= hi)
        if not band.any() or p[band].sum() <= 0:
            continue
        fk = f[band][np.argmax(p[band])]
        s = snr_db(f, p, fk, lo, hi)
        roi_bpm[k] = fk * 60
        roi_snr[k] = s
        w = 10 ** (s / 10)  # linear SNR weight
        pn = p / p[band].sum()
        fused = pn * w if fused is None else fused + pn * w
        weights += w
    if fused is None:
        return roi_bpm, roi_snr, None, np.nan
    fused /= max(weights, EPS)
    band = (f_axis >= lo) & (f_axis <= hi)
    score = fused.copy()
    if prev_f is not None:
        # soft continuity prior (sigma 0.25 Hz = 15 BPM): heart rate cannot teleport
        prior = 0.4 + 0.6 * np.exp(-0.5 * ((f_axis - prev_f) / 0.25) ** 2)
        score = score * prior
    f0 = float(f_axis[band][np.argmax(score[band])])
    return roi_bpm, roi_snr, f0, snr_db(f_axis, fused, f0, lo, hi)


def fuse_pulses(pulses: np.ndarray, roi_snr: np.ndarray) -> np.ndarray:
    """Fused waveform for HRV: ROIs weighted by their mean linear SNR."""
    r = pulses.shape[1]
    w_roi = np.nan_to_num(np.nanmean(10 ** (roi_snr / 10), axis=0)) if len(roi_snr) else np.ones(r)
    if w_roi.sum() <= 0:
        w_roi = np.ones(r)
    norm = pulses / np.maximum(pulses.std(axis=0), EPS)
    return (norm * w_roi).sum(axis=1) / w_roi.sum()


def time_grid(n: int, fps: float, step_s: float = 1.0) -> np.ndarray:
    """Per-step times (s, centres) used by `estimate_hr` for `n` frames at `fps`."""
    return (np.arange(max(int(np.floor(n / fps / step_s)), 1)) + 0.5) * step_s


def estimate_hr(pulses: np.ndarray, valid: np.ndarray, fps: float, lo: float, hi: float,
                window_s: float = 10.0, step_s: float = 1.0) -> HRTrack:
    """Sliding-window spectral HR estimation with SNR-weighted ROI fusion.

    pulses: (N, R) band-passed pulse per ROI.  valid: (N, R) bool, ROI measured in frame.
    """
    n, r = pulses.shape
    win = int(round(window_s * fps))
    win = min(win, n)
    t = time_grid(n, fps, step_s)
    n_steps = len(t)
    nfft = hr_nfft(win)

    roi_bpm = np.full((n_steps, r), np.nan)
    roi_snr = np.full((n_steps, r), np.nan)
    bpm_raw = np.full(n_steps, np.nan)
    snr = np.full(n_steps, np.nan)
    prev_f: float | None = None

    for i, tc in enumerate(t):
        c = int(round(tc * fps))
        a = min(max(c - win // 2, 0), max(n - win, 0))
        b = a + win
        roi_bpm[i], roi_snr[i], f0, s = window_estimate(pulses[a:b], valid[a:b], fps, lo, hi,
                                                        nfft, prev_f)
        if f0 is None:
            continue
        prev_f = f0
        bpm_raw[i] = f0 * 60
        snr[i] = s

    bpm = smooth_track(bpm_raw)

    pulse = fuse_pulses(pulses, roi_snr)
    return HRTrack(t=t, bpm=bpm, bpm_raw=bpm_raw, snr=snr, roi_bpm=roi_bpm,
                   roi_snr=roi_snr, pulse=pulse)


def smooth_track(bpm_raw: np.ndarray, kernel: int = 5, max_jump: float = 12.0) -> np.ndarray:
    """Median-filter the BPM track and limit physiologically implausible step changes.

    max_jump: largest allowed change between consecutive 1-s estimates (BPM).
    """
    x, valid = fill_gaps(bpm_raw)
    if not valid.any():
        return np.full_like(bpm_raw, np.nan)
    if len(x) >= kernel:
        x = signal.medfilt(x, kernel)
    out = x.copy()
    for i in range(1, len(out)):
        d = out[i] - out[i - 1]
        if abs(d) > max_jump:
            out[i] = out[i - 1] + np.sign(d) * max_jump
    out[~valid] = np.nan
    return out
