"""Signal-quality confidence and physiological arousal score (per second).

The arousal score is RELATIVE to the subject's own baseline within the clip.
It is not, and cannot be, a lie detector - see docs/RESEARCH.md.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

# Confidence below this is considered unreliable (BPM/arousal shown greyed out).
RELIABLE_CONF = 40.0

# Arousal component weights (sum to 1).
WEIGHTS = {"hr": 0.35, "rmssd": 0.20, "jump": 0.20, "blink": 0.15, "motion": 0.10}

# Label thresholds on the 0-100 arousal scale (50 = subject's clip baseline).
LABELS = ((70.0, "High"), (55.0, "Elevated"), (-np.inf, "Calm"))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _robust_z(x: np.ndarray, min_scale: float, mask: np.ndarray | None = None) -> np.ndarray:
    """(x - median) / max(1.4826*MAD, min_scale), baseline taken over `mask`; NaN -> 0."""
    x = np.asarray(x, dtype=np.float64)
    ref = x if mask is None else x[mask]
    ref = ref[np.isfinite(ref)]
    if len(ref) < 5:
        return np.zeros_like(x)
    med = np.median(ref)
    scale = max(1.4826 * np.median(np.abs(ref - med)), min_scale)
    z = (x - med) / scale
    return np.clip(np.nan_to_num(z, nan=0.0), -3, 3)


def _rolling_mean(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x
    pad = k // 2
    xp = np.pad(x, (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def confidence(snr_db: np.ndarray, face_ratio: np.ndarray, motion: np.ndarray,
               roi_bpm: np.ndarray, bpm: np.ndarray) -> np.ndarray:
    """Confidence 0-100 = 100 * q_face * q_snr^0.5 * q_motion^0.25 * q_agree.

    Calibrated against a no-pulse null: noise-only RGB traces through the same pipeline give
    a fused SNR of about -7.5 dB (median) and ROIs that agree only ~3 % of the time; with
    these constants ~2 % of noise seconds reach the 40 % "reliable" threshold. Real faces in
    the YouTube test videos give about -3 .. +1 dB. See docs/RESEARCH.md.
    """
    q_snr = _sigmoid(np.nan_to_num(snr_db, nan=-20.0) + 3.0)
    q_face = np.clip(np.nan_to_num(face_ratio), 0, 1)
    # motion: head motion energy (see pipeline); 1.0 ~ strong movement
    q_motion = 1.0 / (1.0 + np.nan_to_num(motion, nan=1.0) ** 2)
    # forehead/cheek agreement: median ROI deviation from the fused estimate
    with warnings.catch_warnings():  # seconds without any ROI estimate -> NaN (handled below)
        warnings.simplefilter("ignore", RuntimeWarning)
        spread = (np.nanmedian(np.abs(roi_bpm - bpm[:, None]), axis=1) if roi_bpm.size
                  else np.zeros(len(bpm)))
    spread = np.nan_to_num(spread, nan=30.0)
    q_agree = np.exp(-((spread / 6.0) ** 2))
    conf = 100 * q_face * np.sqrt(q_snr) * q_motion ** 0.25 * q_agree
    conf[~np.isfinite(bpm)] = 0.0
    return np.clip(conf, 0, 100)


@dataclass
class ArousalResult:
    score: np.ndarray  # 0-100, 50 = baseline
    raw: np.ndarray  # before confidence shrinkage
    labels: list[str]
    components: dict[str, np.ndarray]  # z-scores per component


def arousal(bpm: np.ndarray, conf: np.ndarray, rmssd: np.ndarray | None = None,
            blink_rate: np.ndarray | None = None, motion: np.ndarray | None = None,
            jump_lag_s: int = 5, smooth_s: int = 5) -> ArousalResult:
    n = len(bpm)
    zeros = np.zeros(n)
    reliable = conf >= RELIABLE_CONF
    base_mask = reliable if reliable.sum() >= 10 else None

    jump = np.full(n, np.nan)
    if n > jump_lag_s:
        jump[jump_lag_s:] = np.abs(bpm[jump_lag_s:] - bpm[:-jump_lag_s])

    comps = {
        "hr": _robust_z(bpm, 5.0, base_mask),
        # lower RMSSD = more sympathetic activation -> positive contribution
        "rmssd": -_robust_z(np.log(np.where(rmssd > 0, rmssd, np.nan)), 0.2, base_mask)
        if rmssd is not None else zeros,
        "jump": np.clip(_robust_z(jump, 3.0, base_mask), 0, 3),
        "blink": _robust_z(blink_rate, 3.0, base_mask) if blink_rate is not None else zeros,
        "motion": np.clip(_robust_z(motion, 0.1, base_mask), 0, 3) if motion is not None else zeros,
    }
    z = sum(WEIGHTS[k] * comps[k] for k in WEIGHTS)
    raw = 100 * _sigmoid(1.2 * z)
    raw = _rolling_mean(raw, smooth_s)
    c = np.clip(conf / 100.0, 0, 1)
    score = 50 + (raw - 50) * c  # shrink toward neutral when unreliable
    labels = [label_for(s, cf) for s, cf in zip(score, conf)]
    return ArousalResult(score=score, raw=raw, labels=labels, components=comps)


def label_for(score: float, conf: float) -> str:
    if conf < RELIABLE_CONF or not np.isfinite(score):
        return "Unreliable"
    for thr, name in LABELS:
        if score >= thr:
            return name
    return "Calm"
