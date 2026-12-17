"""Heart-rate variability from the rPPG waveform, and blink-rate helpers.

rPPG-derived HRV on compressed video is fragile: values are only meaningful when
signal confidence is high. Downstream code must treat them as soft evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass
class HRVTrack:
    peaks: np.ndarray  # frame indices of detected pulse peaks
    ibi_t: np.ndarray  # time (s) of each accepted IBI (at its ending peak)
    ibi: np.ndarray  # accepted inter-beat intervals (s)
    rmssd: np.ndarray  # per-second rolling RMSSD (ms), NaN if insufficient beats
    sdnn: np.ndarray  # per-second rolling SDNN (ms)


def detect_peaks(pulse: np.ndarray, fps: float, bpm_track: np.ndarray) -> np.ndarray:
    """Systolic peaks with a refractory distance derived from the HR track."""
    hr = np.nanmedian(bpm_track) if np.isfinite(bpm_track).any() else 75.0
    hr_max = np.nanpercentile(bpm_track, 95) if np.isfinite(bpm_track).any() else 120.0
    distance = max(int(fps * 60.0 / (max(hr_max, hr) * 1.25)), 1)
    prominence = 0.3 * np.std(pulse) if np.std(pulse) > 0 else None
    peaks, _ = signal.find_peaks(pulse, distance=distance, prominence=prominence)
    return peaks


def clean_ibis(peaks: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """IBIs from peaks, rejecting implausible ones (outside 0.33-1.5 s or >25 % off local median)."""
    if len(peaks) < 3:
        return np.array([]), np.array([])
    t = peaks / fps
    ibi = np.diff(t)
    ibi_t = t[1:]
    ok = (ibi > 0.33) & (ibi < 1.5)
    if ok.sum() >= 5:
        med = signal.medfilt(np.where(ok, ibi, np.median(ibi[ok])), 5)
        ok &= np.abs(ibi - med) <= 0.25 * med
    return ibi_t[ok], ibi[ok]


def rolling_hrv(ibi_t: np.ndarray, ibi: np.ndarray, t: np.ndarray,
                window_s: float = 30.0, min_beats: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Rolling RMSSD / SDNN (ms) centred at each time in `t`.

    Successive differences only use IBIs that were consecutive (no rejected beat between).
    """
    rmssd = np.full(len(t), np.nan)
    sdnn = np.full(len(t), np.nan)
    if len(ibi) < min_beats:
        return rmssd, sdnn
    # consecutive if the second IBI starts where the first ends (within 10 %)
    starts = ibi_t - ibi
    consec = np.abs(starts[1:] - ibi_t[:-1]) < 0.1 * ibi[1:]
    sd = np.diff(ibi)
    sd_t = ibi_t[1:]
    for i, tc in enumerate(t):
        m = np.abs(ibi_t - tc) <= window_s / 2
        if m.sum() < min_beats:
            continue
        sdnn[i] = 1000 * np.std(ibi[m])
        ms = (np.abs(sd_t - tc) <= window_s / 2) & consec
        if ms.sum() >= min_beats - 1:
            rmssd[i] = 1000 * np.sqrt(np.mean(sd[ms] ** 2))
    return rmssd, sdnn


def compute_hrv(pulse: np.ndarray, fps: float, bpm_track: np.ndarray, t: np.ndarray) -> HRVTrack:
    peaks = detect_peaks(pulse, fps, bpm_track)
    ibi_t, ibi = clean_ibis(peaks, fps)
    rmssd, sdnn = rolling_hrv(ibi_t, ibi, t)
    return HRVTrack(peaks=peaks, ibi_t=ibi_t, ibi=ibi, rmssd=rmssd, sdnn=sdnn)


# --------------------------------------------------------------------------- blinks
def detect_blinks(blink_score: np.ndarray, fps: float, on: float = 0.5, off: float = 0.3,
                  min_gap_s: float = 0.3) -> np.ndarray:
    """Blink onsets (frame indices) from the eyeBlink blendshape using hysteresis.

    Thresholds adapt to the subject's resting score (people who squint, or look down,
    sit at 0.3-0.4 permanently): on = max(on, median + 0.25), off = max(off, median + 0.1).
    Re-closures within `min_gap_s` are merged (a blink often reads close-open-close).
    """
    finite = blink_score[np.isfinite(blink_score)]
    if len(finite) == 0:
        return np.zeros(0, dtype=int)
    base = float(np.median(finite))
    on, off = max(on, base + 0.25), max(off, base + 0.1)
    onsets = []
    closed = False
    last = -10**9
    for i, s in enumerate(blink_score):
        if not np.isfinite(s):
            continue
        if not closed and s >= on:
            closed = True
            if i - last >= min_gap_s * fps:
                onsets.append(i)
            last = i
        elif closed and s <= off:
            closed = False
            last = i
    return np.asarray(onsets, dtype=int)


def blink_rate(onsets: np.ndarray, face_present: np.ndarray, fps: float, t: np.ndarray,
               window_s: float = 30.0) -> np.ndarray:
    """Blinks per minute in a rolling window, normalized by the time a face was visible."""
    n = len(face_present)
    counts = np.zeros(n)
    counts[onsets[onsets < n]] = 1
    cum_b = np.concatenate([[0], np.cumsum(counts)])
    cum_f = np.concatenate([[0], np.cumsum(face_present.astype(float))])
    half = int(window_s * fps / 2)
    out = np.full(len(t), np.nan)
    for i, tc in enumerate(t):
        c = int(tc * fps)
        a, b = max(c - half, 0), min(c + half, n)
        visible_s = (cum_f[b] - cum_f[a]) / fps
        if visible_s >= 5:
            out[i] = 60 * (cum_b[b] - cum_b[a]) / visible_s
    return out
