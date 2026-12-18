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

Desktop-only channels (not in the file pipeline / web app): facial expression (blendshapes),
voice (from `audio`, an `vhr.audio.AudioBuffer` on the analysis time axis: the microphone for a
webcam, the file's own track for a saved video), breathing (EXPERIMENTAL, `vhr.resp`) and, with
`hands=True`, a second pulse measurement from the hand's skin (`vhr.hands`). The hand is an
independent measurement of the same heart: agreement raises confidence, clear disagreement lowers
it (stress q_hand); the reported heart rate stays the face estimate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio as audio_mod
from . import hrv as hrv_mod
from . import resp as resp_mod
from . import pulsemap, rppg, stress
from .face import EXPR_NAMES, ROI_NAMES, FrameMeasure
from .hands import HAND_ROIS, HandMeasure

LIVE_FS = 30.0  # uniform analysis grid (Hz)
MAX_GAP_S = 0.25  # longer gaps between samples count as missing data
HISTORY_S = 34.0  # trailing span for HRV and blink rate (30 s window + filter margin)
CALIBRATION_S = 60  # reliable seconds before arousal is scored
MIN_FPS = 15.0  # below this the effective frame rate is too low for rPPG
VOICE_WINDOW_S = 5.0  # voice statistics and speaker attribution window
EXPR_WINDOW_S = 2.0  # expression averaging window
# An expression is named when its blendshape mean exceeds the threshold (squint and jaw_open
# are not named: squint has a high resting level, jaw_open is speech).
EXPR_SHOW = {"smile": 0.3, "frown": 0.3, "brow_raise": 0.3, "lip_press": 0.4, "gaze_away": 0.5}
EYES_CLOSED = 0.6  # mean blink score above which gaze is not interpretable
# Hand pulse channel (desktop app): a second is valid only with all of
HAND_MIN_SHARE = 0.7  # share of window samples with a usable hand ROI
# mean hand motion over the HR window below this (hand sizes / s). On the reference recording a
# hand held still gave 0.15-0.3, a moving one 0.7-1.2 (docs/RESEARCH.md).
HAND_MOTION_MAX = 0.5
HAND_MIN_SNR = -4.0  # fused hand SNR (dB); the no-pulse noise floor is about -7.5 dB
PALM_S = 3.0  # trailing span (s) for the palm / back majority shown live
HAND_AGREE_SHOW = 5.0  # |face - hand| BPM shown as "agrees" (summary agree_pct, UI wording)
_J = EXPR_NAMES.index("jaw_open")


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
    # desktop-only channels (NaN / "" when unavailable)
    resp_rate: float = float("nan")  # breaths/min, EXPERIMENTAL
    resp_conf: float = 0.0
    speech_frac: float = float("nan")
    subject_speaking: bool = False
    f0_hz: float = float("nan")
    loudness_db: float = float("nan")
    voice: str = ""  # "speaking 180 Hz" | "other speaker" | "silent" | "" (no audio)
    expression: str = ""  # strongest named expression, "neutral", "eyes closed" or ""
    # hand pulse channel (LiveAnalyzer(hands=True)); NaN / "" when off
    hand_bpm: float = float("nan")
    hand_snr: float = float("nan")
    hand_valid: bool = False
    face_hand_delta: float = float("nan")  # |bpm - hand_bpm| when both are valid
    hand_motion: float = float("nan")  # mean hand motion over the HR window (hand sizes/s)
    hand_status: str = ""  # "ok", "no hand", "hand moving", "hand covers face", "weak hand signal"
    palm_facing: bool | None = None  # mostly palm (True) / back (False) to the camera


class _Samples:
    """Growable per-frame arrays (amortized O(1) append)."""

    def __init__(self, n_rois: int, cap: int = 4096):
        self.n = 0
        self.t = np.zeros(cap)
        self.rgb = np.full((cap, n_rois, 3), np.nan)
        self.face = np.zeros(cap, bool)
        self.blink = np.full(cap, np.nan)
        self.pose = np.full((cap, 5), np.nan)
        self.expr = np.full((cap, len(EXPR_NAMES)), np.nan)
        self.chest = np.full(cap, np.nan)

    def _grow(self) -> None:
        cap = 2 * len(self.t)
        for name in ("t", "rgb", "face", "blink", "pose", "expr", "chest"):
            old = getattr(self, name)
            new = np.full((cap,) + old.shape[1:], np.nan if old.dtype != bool else False,
                          dtype=old.dtype)
            new[:self.n] = old[:self.n]
            setattr(self, name, new)

    def append(self, t: float, m: FrameMeasure | None, chest: float = np.nan) -> None:
        if self.n == len(self.t):
            self._grow()
        i = self.n
        self.t[i] = t
        if m is not None:
            self.rgb[i], self.face[i], self.blink[i], self.pose[i] = m.rgb, True, m.blink, m.pose
            self.expr[i] = m.expr if m.expr is not None else np.nan
        else:
            self.rgb[i], self.face[i], self.blink[i], self.pose[i] = np.nan, False, np.nan, np.nan
            self.expr[i] = np.nan
        self.chest[i] = chest
        self.n += 1

    def since(self, t0: float) -> slice:
        return slice(int(np.searchsorted(self.t[:self.n], t0, side="left")), self.n)


class _HandSamples:
    """Growable per-frame hand arrays, only for frames with a hand (session-long, ~20 floats
    per frame)."""

    def __init__(self, cap: int = 4096):
        self.n = 0
        self.t = np.zeros(cap)
        self.rgb = np.full((cap, len(HAND_ROIS), 3), np.nan)
        self.motion = np.full(cap, np.nan)
        self.palm = np.full(cap, np.nan)  # 1 palm, 0 back, NaN edge-on
        self.covers = np.zeros(cap, bool)

    def append(self, t: float, h: HandMeasure) -> None:
        if self.n == len(self.t):
            cap = 2 * len(self.t)
            for name in ("t", "rgb", "motion", "palm", "covers"):
                old = getattr(self, name)
                new = np.full((cap,) + old.shape[1:], np.nan if old.dtype != bool else False,
                              dtype=old.dtype)
                new[:self.n] = old[:self.n]
                setattr(self, name, new)
        i = self.n
        self.t[i], self.rgb[i], self.motion[i] = t, h.rgb, h.motion
        self.palm[i] = np.nan if h.palm_facing is None else float(h.palm_facing)
        self.covers[i] = h.covers_face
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
    if len(x) == 0:
        return np.full((len(grid),) + shape, np.nan)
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
                 min_hz: float = 0.7, max_hz: float = 3.5, calibration_s: int = CALIBRATION_S,
                 hands: bool = False):
        self.method, self.window_s, self.blinks = method, window_s, blinks
        self.hands = hands  # hand pulse channel: add(..., hand=HandMeasure) is used
        self.hand_samples = _HandSamples() if hands else None
        self._hand_prev_f: float | None = None
        self.lo, self.hi = min_hz, max_hz
        self.calibration_s = calibration_s
        self.samples = _Samples(len(ROI_NAMES))
        self._nfft = rppg.hr_nfft(int(round(window_s * LIVE_FS)))
        self._prev_f: float | None = None
        self.hist: dict[str, list] = {k: [] for k in (
            "t", "bpm", "bpm_raw", "snr", "conf", "rmssd", "sdnn", "blink_rate", "motion",
            "face_ratio", "arousal", "label", "roi_bpm", "roi_snr",
            "resp_rate", "resp_conf", "speech_frac", "speaking", "f0_hz", "loudness_db",
            "voice", "expression",
            "hand_bpm_raw", "hand_bpm", "hand_snr", "hand_valid")}
        self.audio: audio_mod.AudioBuffer | None = None  # set by the app when audio exists
        self.recent_boxes: deque[np.ndarray] = deque(maxlen=300)
        self.last: LiveState | None = None
        # pulse map (desktop app): only when the tracker measures patches
        self.patches: pulsemap.PatchHistory | None = None
        self.pulse_map: np.ndarray | None = None  # (P,) SNR dB per patch at the fused HR

    # ------------------------------------------------------------------ input
    def add(self, t: float, m: FrameMeasure | None, chest: float = np.nan,
            hand: HandMeasure | None = None) -> None:
        """One processed frame at capture time `t` (s since session start, increasing).
        `chest`: vertical chest/shoulder flow for breathing (`resp.chest_motion`), optional.
        `hand`: the subject hand (hands=True), measured independently of the face."""
        if self.samples.n and t <= self.samples.t[self.samples.n - 1]:
            return  # out of order or duplicate
        self.samples.append(t, m, chest)
        if hand is not None and self.hand_samples is not None:
            self.hand_samples.append(t, hand)
        if m is not None:
            self.recent_boxes.append(m.bbox)
            if m.patch_rgb is not None:
                if self.patches is None:
                    self.patches = pulsemap.PatchHistory(self.window_s + 3.0)
                self.patches.add(t, m.patch_rgb)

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
        expr = resample(ts, s.expr[sl], grid)
        chest = resample(ts, s.chest[sl][:, None], grid)[:, 0]
        return grid, rgb, face, blink, pose, expr, chest, len(ts)

    # ------------------------------------------------------------------ per-second update
    def tick(self) -> LiveState | None:
        """Estimate HR, confidence and arousal for the newest second. None until `ready`."""
        if not self.ready:
            return None
        from .pipeline import head_motion  # local import: pipeline pulls in rendering

        s = self.samples
        t1 = float(s.t[s.n - 1])
        span = min(HISTORY_S, t1 - float(s.t[0]))
        grid, rgb, face, blink, pose, expr, chest, n_raw = self._grid_arrays(t1 - span, t1)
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
        self.pulse_map = None
        if self.patches is not None and f0 is not None:
            pts, prgb = self.patches.arrays()
            self.pulse_map = pulsemap.patch_snr(pts, prgb, f0, self.method, self.lo, self.hi,
                                                self.window_s)

        h = self.hist
        h["bpm_raw"].append(bpm_raw)
        bpm = self._smooth(bpm_raw)

        face_ratio = float(face[-W:].mean())
        motion_f = head_motion(pose, LIVE_FS)
        mw = motion_f[-W:]
        m2 = motion_f[-int(2 * LIVE_FS):]
        motion_win = float(np.nanmean(mw)) if np.isfinite(mw).any() else np.nan
        motion_s = float(np.nanmean(m2)) if np.isfinite(m2).any() else np.nan

        hk: dict = {}
        hand_kw: dict = {}
        if self.hands:
            hk = self._hand_tick(grid, W, bpm)
            hand_kw = {"hand_bpm": np.array([hk["hand_bpm"]]),
                       "hand_valid": np.array([hk["hand_valid"]])}
        conf = float(stress.confidence(np.array([snr]), np.array([face_ratio]),
                                       np.array([motion_win]), roi_bpm[None], np.array([bpm]),
                                       **hand_kw)[0])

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

        ex = self._extras(grid, expr, blink, chest, pose)

        for k, v in (("t", t1), ("bpm", bpm), ("snr", snr), ("conf", conf), ("rmssd", rmssd),
                     ("sdnn", sdnn), ("blink_rate", brate), ("motion", motion_s),
                     ("face_ratio", face_ratio), ("roi_bpm", roi_bpm), ("roi_snr", roi_snr),
                     *ex.items()):
            h[k].append(v)

        # Arousal against the expanding baseline (everything seen so far).
        conf_h = np.array(h["conf"])
        rel = conf_h >= stress.RELIABLE_CONF
        calib = min(int(rel.sum()) / max(self.calibration_s, 1), 1.0)
        rmssd_trusted = np.where(rel, np.array(h["rmssd"]), np.nan)
        aro = stress.arousal(np.array(h["bpm"]), conf_h, rmssd_trusted,
                             np.array(h["blink_rate"]) if self.blinks else None,
                             np.array(h["motion"]), voice=self._voice_matrix())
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
            face_ratio=face_ratio, input_fps=in_fps, low_fps=in_fps < MIN_FPS,
            resp_rate=ex["resp_rate"], resp_conf=ex["resp_conf"], speech_frac=ex["speech_frac"],
            subject_speaking=ex["speaking"], f0_hz=ex["f0_hz"], loudness_db=ex["loudness_db"],
            voice=ex["voice"], expression=ex["expression"],
            **{k: v for k, v in hk.items() if k != "hand_bpm_raw"})
        return self.last

    # ------------------------------------------------------------------ hand pulse channel
    def _hand_tick(self, grid: np.ndarray, W: int, bpm: float) -> dict:
        """Hand HR for the newest second over the same trailing window as the face, appended
        to the history. Returns the LiveState hand fields."""
        hs = self.hand_samples
        t1 = float(grid[-1])
        sl = hs.since(float(grid[0]) - 2 * MAX_GAP_S)
        rgb = resample(hs.t[sl], hs.rgb[sl], grid, group=3)
        valid = np.all(np.isfinite(rgb), axis=2)
        R = rgb.shape[1]
        pulses = np.zeros((len(grid), R))
        for r in range(R):
            if valid[:, r].mean() > 0.05:
                pulses[:, r] = rppg.extract_pulse(rgb[:, r], LIVE_FS, self.method, self.lo, self.hi)
        _, _, f0, snr = rppg.window_estimate(pulses[-W:], valid[-W:], LIVE_FS, self.lo, self.hi,
                                             self._nfft, self._hand_prev_f)
        raw = np.nan if f0 is None else f0 * 60
        if f0 is not None:
            self._hand_prev_f = f0
        h = self.hist
        h["hand_bpm_raw"].append(raw)
        hb = self._smooth(raw, raw_key="hand_bpm_raw", out_key="hand_bpm")

        share = float(valid[-W:].any(axis=1).mean())
        # movement anywhere in the spectral window disturbs the estimate (as q_motion for the face)
        mot = hs.motion[hs.since(t1 - self.window_s)]
        motion = float(np.nanmean(mot)) if np.isfinite(mot).any() else np.nan
        rec = hs.since(t1 - PALM_S)
        recent = hs.since(t1 - 1.0)
        # present = a usable hand in at least half of the last second (a hand leaving the frame
        # is still caught now and then, which must not keep the channel alive)
        present = recent.stop > recent.start and (
            valid[-int(LIVE_FS):].any(axis=1).mean() >= 0.5 or hs.covers[recent].mean() > 0.5)
        covers = present and hs.covers[recent].mean() > 0.5
        palm = hs.palm[rec]
        palm = palm[np.isfinite(palm)]
        facing = None if not len(palm) else bool(palm.mean() >= 0.5)
        if not present:
            status = "no hand"
        elif covers:
            status = "hand covers face"
        elif not (np.isfinite(motion) and motion < HAND_MOTION_MAX):
            status = "hand moving"
        elif share < HAND_MIN_SHARE or not (np.isfinite(snr) and snr >= HAND_MIN_SNR):
            status = "weak hand signal"
        else:
            status = "ok"
        ok = status == "ok" and np.isfinite(hb)
        delta = abs(bpm - hb) if ok and np.isfinite(bpm) else np.nan
        for k, v in (("hand_bpm", hb), ("hand_snr", snr), ("hand_valid", ok)):
            h[k].append(v)
        return {"hand_bpm": hb, "hand_snr": snr, "hand_valid": ok, "face_hand_delta": delta,
                "hand_status": status, "palm_facing": facing, "hand_motion": motion}

    # ------------------------------------------------------------------ desktop-only channels
    def _extras(self, grid, expr, blink, chest, pose) -> dict:
        """Expression, voice and breathing for the newest second (trailing windows)."""
        t1 = float(grid[-1])
        k_ex = int(EXPR_WINDOW_S * LIVE_FS)
        expr_label = expression_label(expr[-k_ex:], blink[-k_ex:])

        nan = float("nan")
        v = {"speech_frac": nan, "f0_hz": nan, "loudness_db": nan, "speaking": False, "voice": ""}
        span_speech = 0.0
        if self.audio is not None:
            x, xt = self.audio.window(float(grid[0]), t1)
            if len(x) >= audio_mod.SR:
                db = audio_mod.loudness_db(x)
                floor = audio_mod.noise_floor(db)
                a = max(int((t1 - VOICE_WINDOW_S - xt) * audio_mod.SR), 0)
                vf = audio_mod.voice_frames(x[a:], xt + a / audio_mod.SR, floor)
                st = audio_mod.summarize(vf, t1 - VOICE_WINDOW_S, t1 + 1e-6)
                k_v = int(VOICE_WINDOW_S * LIVE_FS)
                r = audio_mod.speaking_correlation(expr[-k_v:, _J], audio_mod.loudness_on_grid(
                    vf, grid[-k_v:]), LIVE_FS)
                v.update(st)
                v["speaking"] = speaking = bool(
                    np.isfinite(st["speech_frac"]) and st["speech_frac"] > audio_mod.SPEAK_FRAC
                    and np.isfinite(r) and r > audio_mod.R_SPEAK)
                v["voice"] = voice_label(st, speaking)
                span_speech = float(np.mean((db > floor + audio_mod.SPEECH_DB)
                                            & (db > audio_mod.MIN_SPEECH_DBFS)))
                v.pop("syllable_rate", None)
        rate, rconf = resp_mod.estimate_resp(chest, pose[:, 1], LIVE_FS, span_speech)
        return {"resp_rate": rate, "resp_conf": rconf, "speech_frac": v["speech_frac"],
                "speaking": v["speaking"], "f0_hz": v["f0_hz"], "loudness_db": v["loudness_db"],
                "voice": v["voice"], "expression": expr_label}

    def _voice_matrix(self) -> np.ndarray | None:
        """(n, 2) F0 semitones and loudness while the subject speaks (NaN otherwise), for
        the arousal voice component. None without audio (original arousal weights)."""
        if self.audio is None:
            return None
        h = self.hist
        sp = np.array(h["speaking"], bool)
        f0 = np.where(sp, audio_mod.f0_semitones(np.array(h["f0_hz"], float)), np.nan)
        ld = np.where(sp, np.array(h["loudness_db"], float), np.nan)
        return np.stack([f0, ld], 1)

    def _smooth(self, bpm_raw: float, kernel: int = 5, max_jump: float = 12.0,
                raw_key: str = "bpm_raw", out_key: str = "bpm") -> float:
        """Causal version of `rppg.smooth_track`: median of the last `kernel` raw estimates
        (hist[raw_key]), step limited to `max_jump` BPM per second vs hist[out_key]."""
        if not np.isfinite(bpm_raw):
            return np.nan
        raw = np.array(self.hist[raw_key][-kernel:])
        x = float(np.median(raw[np.isfinite(raw)]))
        prev = next((b for b in reversed(self.hist[out_key]) if np.isfinite(b)), None)
        if prev is not None and abs(x - prev) > max_jump:
            x = prev + np.sign(x - prev) * max_jump
        return x

    # ------------------------------------------------------------------ overlay
    def overlay_data(self) -> dict:
        """Per-second arrays in the format `render.Overlay` expects (time axis = session s)."""
        h = self.hist
        boxes = np.array(self.recent_boxes) if self.recent_boxes else np.zeros((0, 4))
        hand = {}
        if self.hands:  # hand BPM on valid seconds only (NaN otherwise)
            hand["hand_bpm"] = np.where(np.array(h["hand_valid"], bool),
                                        np.array(h["hand_bpm"], float), np.nan)
        return {**hand, "t": np.array(h["t"], float), "bpm": np.array(h["bpm"], float),
                "conf": np.array(h["conf"], float), "arousal": np.array(h["arousal"], float),
                "labels": list(h["label"]), "bbox": boxes, "face": np.ones(len(boxes), bool),
                "resp": np.array(h["resp_rate"], float),
                "resp_conf": np.array(h["resp_conf"], float),
                "voice": list(h["voice"]), "expr_top": list(h["expression"])}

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
        expr = resample(ts, s.expr[:s.n], grid)
        chest = resample(ts, s.chest[:s.n, None], grid)[:, 0]
        t_sec = rppg.time_grid(n, LIVE_FS, 1.0)  # analyze_signals' per-second grid
        extra, voice, extra_summary = session_extras(grid, t_sec, expr, blink, chest, pose,
                                                     self.audio)
        ht = None
        if self.hands:
            ht = hand_track(grid, t_sec, self.hand_samples, self.method, self.lo, self.hi,
                            self.window_s)
        sig = analyze_signals(rgb, face, blink, pose, LIVE_FS, self.method, self.lo, self.hi,
                              self.window_s, 1.0, self.blinks, voice=voice,
                              hand=None if ht is None else (ht["bpm"], ht["valid"]))
        sig.series.update(extra)
        if ht is not None:
            hand_cols, extra_summary["hand"] = hand_report(sig.hr.bpm, ht)
            sig.series.update(hand_cols)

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
            **extra_summary,
            **(meta or {}),
        }
        return write_reports(out_dir, info, sig, t0,
                             title=f"{title or 'Webcam session'}  |  {self.method.upper()}")


# ---------------------------------------------------------------------------- hand channel
def hand_track(grid: np.ndarray, t_sec: np.ndarray, hs: _HandSamples, method: str,
               lo: float, hi: float, window_s: float) -> dict:
    """Per-second hand HR for the report, on analyze_signals' grid (t_sec relative to grid[0]).

    The whole session's hand samples are resampled onto `grid`, pulses extracted per hand ROI
    and `rppg.estimate_hr` run exactly like the face. A second is valid when at least
    HAND_MIN_SHARE of its window has a usable ROI, the mean hand motion over the window is
    below HAND_MOTION_MAX, the fused SNR reaches HAND_MIN_SNR and the hand is not over the
    face. Returns bpm, snr, valid (per second) and palm_facing_pct."""
    from .pipeline import _window_mean
    n_s = len(t_sec)
    ts = hs.t[:hs.n]
    rgb = resample(ts, hs.rgb[:hs.n], grid, group=3)
    valid = np.all(np.isfinite(rgb), axis=2)
    R = rgb.shape[1]
    pulses = np.zeros((len(grid), R))
    for r in range(R):
        if valid[:, r].mean() > 0.05:
            pulses[:, r] = rppg.extract_pulse(rgb[:, r], LIVE_FS, method, lo, hi)
    hr = rppg.estimate_hr(pulses, valid, LIVE_FS, lo, hi, window_s, 1.0)
    share = _window_mean(valid.any(axis=1).astype(float), LIVE_FS, t_sec, window_s)
    motion = resample(ts, hs.motion[:hs.n, None], grid)[:, 0]
    mot_s = _window_mean(motion, LIVE_FS, t_sec, window_s)
    covers = resample(ts, hs.covers[:hs.n, None].astype(float), grid)[:, 0]
    cov_s = _window_mean(covers, LIVE_FS, t_sec, 1.0)
    ok = ((np.nan_to_num(share) >= HAND_MIN_SHARE)
          & (np.nan_to_num(mot_s, nan=np.inf) < HAND_MOTION_MAX)
          & (np.nan_to_num(hr.snr, nan=-np.inf) >= HAND_MIN_SNR)
          & ~(np.nan_to_num(cov_s) > 0.5) & np.isfinite(hr.bpm))
    palm = hs.palm[:hs.n]
    palm = palm[np.isfinite(palm)]
    return {"bpm": hr.bpm[:n_s], "snr": hr.snr[:n_s], "valid": ok[:n_s], "motion": mot_s[:n_s],
            "palm_facing_pct": round(100 * float(palm.mean()), 1) if len(palm) else None}


def hand_report(bpm: np.ndarray, ht: dict) -> tuple[dict, dict]:
    """CSV columns and the summary "hand" entry from the final face bpm and `hand_track`."""
    ok = ht["valid"]
    both = ok & np.isfinite(bpm)
    delta = np.where(both, np.abs(bpm - ht["bpm"]), np.nan)
    cols = {"hand_bpm": ht["bpm"], "hand_snr": ht["snr"], "hand_valid": ok.astype(int),
            "face_hand_delta": delta, "hand_motion": ht["motion"]}
    d = delta[both]
    summary = {
        "valid_seconds_pct": round(100 * float(ok.mean()), 1) if len(ok) else 0.0,
        "median_delta_bpm": round(float(np.median(d)), 1) if len(d) else None,
        "agree_pct": round(100 * float((d <= HAND_AGREE_SHOW).mean()), 1) if len(d) else None,
        "palm_facing_pct": ht["palm_facing_pct"],
    }
    return cols, summary


# ---------------------------------------------------------------------------- helpers
def expression_label(expr: np.ndarray, blink: np.ndarray | None = None) -> str:
    """Strongest named expression in a window of per-frame EXPR_NAMES rows: "eyes closed",
    one of EXPR_SHOW, "neutral", or "" without data."""
    if not len(expr) or not np.isfinite(expr).any():
        return ""
    if blink is not None and np.isfinite(blink).any() and np.nanmean(blink) > EYES_CLOSED:
        return "eyes closed"
    m = np.nanmean(expr, axis=0)
    best, ratio = "neutral", 1.0
    for name, thr in EXPR_SHOW.items():
        r = m[EXPR_NAMES.index(name)] / thr
        if r >= ratio:
            best, ratio = name.replace("_", " "), r
    return best


def voice_label(st: dict, speaking: bool) -> str:
    sf = st.get("speech_frac", float("nan"))
    if not np.isfinite(sf):
        return ""
    if sf <= audio_mod.SPEAK_FRAC:
        return "silent"
    if speaking:
        f0 = st.get("f0_hz", float("nan"))
        return f"speaking {f0:.0f} Hz" if np.isfinite(f0) else "speaking"
    return "other speaker"


def session_voice_frames(audio: audio_mod.AudioBuffer, t0: float, t1: float,
                         block_s: float = 30.0) -> audio_mod.VoiceFrames | None:
    """Voice frames over [t0, t1] in blocks (bounded memory); the noise floor is taken per
    block with 2 s context, close to the live trailing-window floor."""
    parts = []
    t = t0
    while t < t1:
        b = min(t + block_s, t1)
        ctx, ct = audio.window(t - 2.0, b + 2.0)
        if len(ctx) >= audio_mod.WIN:
            floor = audio_mod.noise_floor(audio_mod.loudness_db(ctx))
            x, xt = audio.window(t, b + audio_mod.WIN / audio_mod.SR)
            if len(x) >= audio_mod.WIN:
                vf = audio_mod.voice_frames(x, xt, floor)
                keep = vf.t < b
                parts.append(audio_mod.VoiceFrames(vf.t[keep], vf.db[keep], vf.speech[keep],
                                                   vf.f0[keep]))
        t = b
    if not parts:
        return None
    return audio_mod.VoiceFrames(*(np.concatenate([getattr(p, k) for p in parts])
                                   for k in ("t", "db", "speech", "f0")))


def session_extras(grid: np.ndarray, t_sec: np.ndarray, expr: np.ndarray, blink: np.ndarray,
                   chest: np.ndarray, pose: np.ndarray,
                   audio: audio_mod.AudioBuffer | None) -> tuple[dict, np.ndarray | None, dict]:
    """Per-second expression, voice and breathing series for the report (centred windows).

    grid: per-frame analysis times (uniform at LIVE_FS); t_sec: per-second times relative to
    grid[0]. Returns (CSV columns, voice matrix for arousal or None, summary entries)."""
    from .pipeline import _window_mean
    n_s = len(t_sec)
    nan = np.full(n_s, np.nan)
    series: dict = {}
    for k, name in enumerate(EXPR_NAMES):
        series[f"expr_{name}"] = _window_mean(expr[:, k], LIVE_FS, t_sec, EXPR_WINDOW_S)
    half = int(EXPR_WINDOW_S * LIVE_FS / 2)
    labels = []
    for tc in t_sec:
        c = int(tc * LIVE_FS)
        sl = slice(max(c - half, 0), c + half)
        labels.append(expression_label(expr[sl], blink[sl]))
    series["expression"] = labels

    voice = None
    speech = nan.copy()
    summary: dict = {}
    vf = session_voice_frames(audio, float(grid[0]), float(grid[-1])) if audio is not None else None
    if vf is not None and len(vf):
        loud_grid = audio_mod.loudness_on_grid(vf, grid)
        cols = {k: nan.copy() for k in ("speech_frac", "f0_hz", "loudness_db", "syllable_rate",
                                        "speak_r")}
        speaking = np.zeros(n_s, bool)
        vlabels = []
        hv = int(VOICE_WINDOW_S * LIVE_FS / 2)
        for i, tc in enumerate(t_sec):
            ta = float(grid[0]) + tc
            st = audio_mod.summarize(vf, ta - VOICE_WINDOW_S / 2, ta + VOICE_WINDOW_S / 2)
            c = int(tc * LIVE_FS)
            sl = slice(max(c - hv, 0), c + hv)
            r = audio_mod.speaking_correlation(expr[sl, _J], loud_grid[sl], LIVE_FS)
            for k in ("speech_frac", "f0_hz", "loudness_db", "syllable_rate"):
                cols[k][i] = st[k]
            cols["speak_r"][i] = r
            speaking[i] = bool(np.isfinite(st["speech_frac"])
                               and st["speech_frac"] > audio_mod.SPEAK_FRAC
                               and np.isfinite(r) and r > audio_mod.R_SPEAK)
            vlabels.append(voice_label(st, speaking[i]))
        series.update(cols)
        series["subject_speaking"] = speaking.astype(int)
        series["voice"] = vlabels
        speech = cols["speech_frac"]
        f0_st = np.where(speaking, audio_mod.f0_semitones(cols["f0_hz"]), np.nan)
        voice = np.stack([f0_st, np.where(speaking, cols["loudness_db"], np.nan)], 1)
        sub_f0 = cols["f0_hz"][speaking]
        summary["voice"] = {
            "speech_pct": round(100 * float(np.nanmean(vf.speech)), 1),
            "subject_speaking_pct": round(100 * float(speaking.mean()), 1),
            "f0_median_hz": round(float(np.nanmedian(sub_f0)), 1)
            if np.isfinite(sub_f0).any() else None,
            "syllable_rate_median": round(float(np.nanmedian(cols["syllable_rate"][speaking])), 2)
            if np.isfinite(cols["syllable_rate"][speaking]).any() else None,
        }

    rate, rconf = resp_mod.resp_track(chest, pose[:, 1], LIVE_FS, t_sec,
                                      None if vf is None else np.nan_to_num(speech))
    series["resp_rate"], series["resp_conf"] = rate, rconf
    rel = rconf >= resp_mod.RELIABLE
    summary["breathing_experimental"] = {
        "rate_median_per_min": round(float(np.nanmedian(rate[rel])), 1) if rel.any() else None,
        "reliable_seconds_pct": round(100 * float(rel.mean()), 1) if len(rel) else 0.0,
    }
    named = [l for l in labels if l]
    if named:
        summary["expression_pct"] = {k: round(100 * named.count(k) / len(named), 1)
                                     for k in dict.fromkeys(sorted(set(named), key=named.count,
                                                                   reverse=True))}
    return series, voice, summary
