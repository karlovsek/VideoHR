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

# q_agree = exp(-(spread / AGREE_BPM)^2), spread = median |BPM_roi - BPM|.
AGREE_BPM = 6.0

# Arousal component weights (sum to 1).
WEIGHTS = {"hr": 0.35, "rmssd": 0.20, "jump": 0.20, "blink": 0.15, "motion": 0.10}
# Desktop app with audio: voice (pitch + loudness while the tracked face speaks) is added.
WEIGHTS_VOICE = {"hr": 0.30, "rmssd": 0.15, "jump": 0.15, "blink": 0.15, "motion": 0.10,
                 "voice": 0.15}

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


# Centred rolling mean (s) applied to the per-second confidence (removes 80 -> 0 -> 80 flicker).
CONF_SMOOTH_S = 5

# Above this share of bit-identical face pixels between frames the scene counts as static
# (H.264 skip blocks, see video.identical_fraction).
STATIC_FRAC = 0.70

# Desktop app, hand tracking on: face-hand agreement factor (docs/RESEARCH.md)
# q_hand = HAND_Q_MIN + HAND_Q_GAIN * exp(-(|BPM_face - BPM_hand| / HAND_AGREE_BPM)^2)
# -> x1.2 at 0 BPM apart, x1.03 at 5, x0.75 at 10, x0.6 at 20+; 1 where either is invalid.
HAND_AGREE_BPM = 8.6
HAND_Q_MIN = 0.6
HAND_Q_GAIN = 0.6

REASONS = {"q_face": "No face", "q_motion": "Head motion", "q_snr": "Weak pulse signal",
           "q_agree": "Regions disagree", "q_hand": "Face and hand disagree"}
STATIC_REASON = "Static scene (video compression)"

# One-line hint per dominant reason (used in the summary).
REASON_HINTS = {
    "No face": "the face was missing or too small in much of the clip; pick a segment where "
               "the face is visible and frontal",
    "Head motion": "the head moved a lot; pick a calmer segment or a steadier camera",
    "Weak pulse signal": "the pulse peak barely rose above noise; better light, a larger face, "
                         "a less compressed source or less make-up help",
    "Regions disagree": "forehead and cheeks gave different heart rates (speech, shadows, hair "
                        "or occlusion); pick a segment with an unobstructed, evenly lit face",
    STATIC_REASON: "the video encoder removed the subtle colour changes; use a less compressed "
                   "source or a segment where the person moves or talks",
    "Face and hand disagree": "the pulse measured on the hand gave a clearly different heart "
                              "rate than the face; one of them is disturbed (movement, light, "
                              "shadow), so neither reading is trustworthy there",
}


def hand_agreement(bpm: np.ndarray, hand_bpm: np.ndarray, hand_valid: np.ndarray) -> np.ndarray:
    """q_hand per second: > 1 when face and hand agree, < 1 when they clearly differ, 1 where
    the hand is invalid or either estimate is missing."""
    bpm = np.asarray(bpm, float)
    hb = np.asarray(hand_bpm, float)
    ok = np.asarray(hand_valid, bool) & np.isfinite(bpm) & np.isfinite(hb)
    delta = np.where(ok, np.abs(bpm - hb), 0.0)
    q = HAND_Q_MIN + HAND_Q_GAIN * np.exp(-((delta / HAND_AGREE_BPM) ** 2))
    return np.where(ok, q, 1.0)


def confidence_components(snr_db: np.ndarray, face_ratio: np.ndarray, motion: np.ndarray,
                          roi_bpm: np.ndarray, bpm: np.ndarray,
                          hand_bpm: np.ndarray | None = None,
                          hand_valid: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The four confidence terms per second, each in 0..1 (1 = good). With a hand channel
    (desktop app: hand_bpm and hand_valid per second) a fifth term q_hand (0.6..1.2) is added;
    without it the result has exactly the four original keys."""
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
    q_agree = np.exp(-((spread / AGREE_BPM) ** 2))
    c = {"q_face": q_face, "q_snr": q_snr, "q_motion": q_motion, "q_agree": q_agree}
    if hand_bpm is not None and hand_valid is not None:
        c["q_hand"] = hand_agreement(bpm, hand_bpm, hand_valid)
    return c


def confidence(snr_db: np.ndarray, face_ratio: np.ndarray, motion: np.ndarray,
               roi_bpm: np.ndarray, bpm: np.ndarray,
               components: dict[str, np.ndarray] | None = None,
               hand_bpm: np.ndarray | None = None,
               hand_valid: np.ndarray | None = None) -> np.ndarray:
    """Confidence 0-100 = 100 * q_face * q_snr^0.5 * q_motion^0.25 * q_agree [* q_hand], then
    a centred CONF_SMOOTH_S rolling mean (0 where there is no BPM estimate), clipped to 100.
    q_hand only exists with a hand channel (desktop app); without it the result is unchanged.

    Calibrated against a no-pulse null: noise-only RGB traces through the same pipeline give
    a fused SNR of about -7.5 dB (median) and ROIs that agree only ~3 % of the time; with
    these constants only a few % of noise seconds reach the 40 % "reliable" threshold. Real
    faces in the YouTube test videos give about -3 .. +1 dB. See docs/RESEARCH.md.
    """
    c = components or confidence_components(snr_db, face_ratio, motion, roi_bpm, bpm,
                                            hand_bpm, hand_valid)
    conf = 100 * c["q_face"] * np.sqrt(c["q_snr"]) * c["q_motion"] ** 0.25 * c["q_agree"]
    if "q_hand" in c:
        conf = conf * c["q_hand"]
    has_bpm = np.isfinite(bpm)
    conf[~has_bpm] = 0.0
    conf = _rolling_mean(conf, CONF_SMOOTH_S)
    conf[~has_bpm] = 0.0
    return np.clip(conf, 0, 100)


def _norm_terms(c: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each term in its "confidence exponent" form, so they compare on the same scale."""
    t = {"q_face": c["q_face"], "q_snr": np.sqrt(c["q_snr"]),
         "q_motion": c["q_motion"] ** 0.25, "q_agree": c["q_agree"]}
    if "q_hand" in c:  # desktop app with hand tracking (> 1 when agreeing: never the weakest)
        t["q_hand"] = c["q_hand"]
    return t


def limiting_factor(components: dict[str, np.ndarray], conf: np.ndarray,
                    static_frac: np.ndarray | None = None) -> list[str]:
    """Per-second label: "OK" if reliable, otherwise the term that limits confidence most
    (lowest after the confidence exponents are applied). A weak or disagreeing pulse in a
    static scene (static_frac > STATIC_FRAC) is attributed to video compression."""
    t = _norm_terms(components)
    keys = [k for k in REASONS if k in t]
    stack = np.stack([t[k] for k in keys], 1)
    weakest = np.argmin(stack, axis=1)
    out = []
    for i, cf in enumerate(conf):
        if cf >= RELIABLE_CONF:
            out.append("OK")
            continue
        k = keys[weakest[i]]
        if (static_frac is not None and k in ("q_snr", "q_agree")
                and np.isfinite(static_frac[i]) and static_frac[i] > STATIC_FRAC):
            out.append(STATIC_REASON)
        else:
            out.append(REASONS[k])
    return out


@dataclass
class ArousalResult:
    score: np.ndarray  # 0-100, 50 = baseline
    raw: np.ndarray  # before confidence shrinkage
    labels: list[str]
    components: dict[str, np.ndarray]  # z-scores per component


def arousal(bpm: np.ndarray, conf: np.ndarray, rmssd: np.ndarray | None = None,
            blink_rate: np.ndarray | None = None, motion: np.ndarray | None = None,
            jump_lag_s: int = 5, smooth_s: int = 5,
            voice: np.ndarray | None = None) -> ArousalResult:
    """voice (n, 2): F0 in semitones and loudness (dB) per second while the tracked face
    speaks, NaN otherwise (desktop app only). None keeps the original weights exactly."""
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
    weights = WEIGHTS
    if voice is not None:
        voice = np.asarray(voice, float).reshape(n, 2)
        # baseline = all of the subject's own speech (not only pulse-reliable seconds)
        comps["voice"] = 0.5 * (_robust_z(voice[:, 0], 1.0) + _robust_z(voice[:, 1], 3.0))
        weights = WEIGHTS_VOICE
    z = sum(weights[k] * comps[k] for k in weights)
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
