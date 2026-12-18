"""End-to-end analysis: input -> landmarks/RGB -> rPPG -> scores -> video + reports."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import face as face_mod
from . import hrv as hrv_mod
from . import report, rppg, stress
from .config import AnalysisConfig, run_dir
from .render import render_video
from .video import frame_range, identical_fraction, iter_frames, probe, resize_to_width

ProgressCB = Callable[[float, str], None]

# Progress budget per stage (fractions of 0..1)
P_DOWNLOAD = (0.0, 1.0)  # download uses its own full bar; analysis restarts from 0
P_ANALYZE, P_SIGNAL, P_RENDER = (0.0, 0.65), (0.65, 0.70), (0.70, 0.98)


@dataclass
class RunResult:
    out_dir: Path
    summary: dict
    summary_md: str
    files: dict[str, Path] = field(default_factory=dict)


def _window_mean(per_frame: np.ndarray, fps: float, t: np.ndarray, window_s: float) -> np.ndarray:
    """Mean of a per-frame series over a centred window at each time in t (NaN-aware)."""
    n = len(per_frame)
    x = np.nan_to_num(per_frame.astype(float))
    ok = np.isfinite(per_frame).astype(float)
    cx = np.concatenate([[0], np.cumsum(x)])
    co = np.concatenate([[0], np.cumsum(ok)])
    half = max(int(window_s * fps / 2), 1)
    out = np.full(len(t), np.nan)
    for i, tc in enumerate(t):
        c = int(tc * fps)
        a, b = max(c - half, 0), min(c + half, n)
        if co[b] - co[a] > 0:
            out[i] = (cx[b] - cx[a]) / (co[b] - co[a])
    return out


def head_motion(pose: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame head-motion energy. 1.0 ~ moving half a face width per second
    or rotating 40 deg/s. Landmark jitter is suppressed with a 0.5 s moving average."""
    filled, valid = rppg.fill_gaps(pose)
    k = max(int(fps / 2), 1)  # ~0.5 s moving average
    if len(filled) > k:
        kern = np.ones(k) / k
        filled = np.stack([np.convolve(np.pad(filled[:, c], (k // 2, k - 1 - k // 2), mode="edge"),
                                       kern, mode="valid") for c in range(filled.shape[1])], 1)
    d = np.diff(filled, axis=0, prepend=filled[:1]) * fps
    trans = np.hypot(d[:, 0], d[:, 1])
    ang = np.linalg.norm(d[:, 2:5], axis=1)
    m = np.minimum(trans / 0.5 + ang / 40.0, 5.0)  # cap: camera cuts / re-acquisitions
    m[~valid] = np.nan
    return m


@dataclass
class SignalResult:
    """Per-second series (keys = CSV columns, times relative to the clip start) plus the
    intermediate tracks the renderer and the summary need."""
    series: dict
    hr: rppg.HRTrack
    conf: np.ndarray
    arousal: stress.ArousalResult
    rmssd_trusted: np.ndarray
    blink_rate: np.ndarray
    blink_onsets: np.ndarray
    reasons: list[str] = field(default_factory=list)  # per-second limiting factor ("OK" if reliable)


def analyze_signals(rgb: np.ndarray, face_on: np.ndarray, blink: np.ndarray, pose: np.ndarray,
                    fps: float, method: str = "pos", min_hz: float = 0.7, max_hz: float = 3.5,
                    window_s: float = 10.0, step_s: float = 1.0,
                    blinks: bool = True, static: np.ndarray | None = None,
                    voice: np.ndarray | None = None,
                    hand: tuple[np.ndarray, np.ndarray] | None = None) -> SignalResult:
    """Per-frame measurements on a uniform time grid -> HR, HRV, blinks, confidence, arousal.

    rgb (N, R, 3) mean skin colour per ROI (NaN = not measured), face_on (N,) bool,
    blink (N,) blendshape score, pose (N, 5). static (N,) optional share of bit-identical skin-ROI
    pixels vs the previous frame (video.identical_fraction; None for camera input, which is not
    inter-frame compressed). voice (n_seconds, 2) optional per-second F0 (semitones) and
    loudness while the subject speaks, for the arousal voice component (desktop app only; must
    be on this function's per-second grid). hand: optional (hand_bpm, hand_valid) per second on
    the same grid (desktop app, hand tracking on) for the q_hand confidence term. Shared by
    file analysis and live sessions.
    """
    n, R = rgb.shape[:2]
    valid = np.all(np.isfinite(rgb), axis=2)  # (n, R)
    pulses = np.zeros((n, R))
    for r in range(R):
        if valid[:, r].mean() > 0.05:
            pulses[:, r] = rppg.extract_pulse(rgb[:, r], fps, method, min_hz, max_hz)
    hr = rppg.estimate_hr(pulses, valid, fps, min_hz, max_hz, window_s, step_s)
    t = hr.t
    hv = hrv_mod.compute_hrv(hr.pulse, fps, hr.bpm, t)

    if blinks:
        onsets = hrv_mod.detect_blinks(blink, fps)
        brate = hrv_mod.blink_rate(onsets, face_on, fps, t)
    else:
        onsets, brate = np.array([], int), np.full(len(t), np.nan)

    motion_f = head_motion(pose, fps)
    motion_win = _window_mean(motion_f, fps, t, window_s)
    motion_s = _window_mean(motion_f, fps, t, 2.0)
    face_ratio = _window_mean(face_on.astype(float), fps, t, window_s)

    if hand is not None and any(len(h) != len(t) for h in hand):
        raise ValueError("hand series must have one value per second of the analysis grid")
    comps = stress.confidence_components(hr.snr, face_ratio, motion_win, hr.roi_bpm, hr.bpm,
                                         *(hand if hand is not None else (None, None)))
    conf = stress.confidence(hr.snr, face_ratio, motion_win, hr.roi_bpm, hr.bpm, comps)
    static_s = (_window_mean(static, fps, t, window_s) if static is not None
                else np.full(len(t), np.nan))
    reasons = stress.limiting_factor(comps, conf, static_s if static is not None else None)
    rmssd_trusted = np.where(conf >= stress.RELIABLE_CONF, hv.rmssd, np.nan)
    if voice is not None and len(voice) != len(t):
        raise ValueError("voice must have one row per second of the analysis grid")
    aro = stress.arousal(hr.bpm, conf, rmssd_trusted, brate if blinks else None, motion_s,
                         voice=voice)

    series = {
        "time_s": t,
        "bpm": hr.bpm, "bpm_raw": hr.bpm_raw, "snr_db": hr.snr,
        "confidence": conf, "arousal": aro.score, "label": aro.labels,
        "rmssd_ms": hv.rmssd, "sdnn_ms": hv.sdnn, "blink_rate": brate,
        "motion": motion_s, "face_ratio": face_ratio,
        **comps, "static_frac": static_s, "limiting_factor": reasons,
    }
    for r, name in enumerate(face_mod.ROI_NAMES):
        series[f"bpm_{name}"] = hr.roi_bpm[:, r]
        series[f"snr_{name}"] = hr.roi_snr[:, r]
    for k_, z in aro.components.items():
        series[f"z_{k_}"] = z
    return SignalResult(series=series, hr=hr, conf=conf, arousal=aro, rmssd_trusted=rmssd_trusted,
                        blink_rate=brate, blink_onsets=onsets, reasons=reasons)


def write_reports(out_dir: Path, meta: dict, sig: SignalResult, time_offset_s: float,
                  title: str) -> tuple[dict, str, dict[str, Path]]:
    """summary.json/md, timeseries.csv and timeline.png. `meta` gets the summary statistics
    added. Series times are shifted by `time_offset_s` (clip start in the source video)."""
    series = dict(sig.series)
    series["time_s"] = time_offset_s + series["time_s"]
    summary = report.build_summary(meta, {
        "time_s": series["time_s"], "bpm": sig.hr.bpm, "confidence": sig.conf,
        "arousal": sig.arousal.score, "label": sig.arousal.labels, "rmssd": sig.rmssd_trusted,
        "blink_rate": sig.blink_rate, "reasons": sig.reasons})
    files = {"json": out_dir / "summary.json", "csv": out_dir / "timeseries.csv",
             "png": out_dir / "timeline.png", "md": out_dir / "summary.md"}
    report.write_json(files["json"], summary)
    report.write_csv(files["csv"], series)
    report.plot_timeline(files["png"], series, summary["largest_jumps"], title=title)
    md = report.summary_markdown(summary)
    files["md"].write_text(md, encoding="utf-8")
    return summary, md, files


def run(cfg: AnalysisConfig, progress: ProgressCB | None = None) -> RunResult:
    cfg.validate()

    def report_p(stage: tuple[float, float], frac: float, msg: str) -> None:
        if progress:
            progress(stage[0] + (stage[1] - stage[0]) * min(max(frac, 0.0), 1.0), msg)

    # ---------------------------------------------------------------- input
    if cfg.url:
        from .downloader import download
        report_p(P_DOWNLOAD, 0, "Downloading video")
        src = download(cfg.url, progress_cb=lambda f, m: report_p(P_DOWNLOAD, f, m))
        source_name = src.stem
    else:
        src = Path(cfg.file).expanduser()
        if not src.exists():
            raise FileNotFoundError(f"File not found: {src}")
        source_name = src.stem
    meta = probe(src)
    t0 = time.perf_counter()  # processing time excludes the download
    first, last = frame_range(meta, cfg.start, cfg.end)
    n = last - first
    if n < int(cfg.window_s * meta.fps):
        raise ValueError(f"Clip too short: need at least {cfg.window_s:.0f} s of video.")
    fps = meta.fps

    out_dir = run_dir(cfg.out_dir, source_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- analysis pass
    R = len(face_mod.ROI_NAMES)
    P = sum(len(v) for v in face_mod.ROIS.values())
    rgb = np.full((n, R, 3), np.nan)
    bbox = np.zeros((n, 4))
    polys = np.zeros((n, P, 2))
    face_on = np.zeros(n, bool)
    blink = np.full(n, np.nan)
    pose = np.full((n, 5), np.nan)
    static = np.full(n, np.nan)  # share of skin-ROI pixels identical to the previous frame
    roi_split = np.cumsum([len(v) for v in face_mod.ROIS.values()])[:-1]

    report_p(P_ANALYZE, 0, "Loading face model")
    read = 0
    prev_g = None
    with face_mod.FaceTracker(blinks=cfg.blinks) as tracker:
        for idx, frame in iter_frames(meta, first, last):
            k = idx - first
            small, _ = resize_to_width(frame, cfg.analysis_width)
            m = tracker.process(frame, small, int(round(idx * 1000.0 / fps)))
            if m is not None:
                rgb[k], bbox[k], polys[k], blink[k], pose[k] = m.rgb, m.bbox, m.polys, m.blink, m.pose
                face_on[k] = True
            g = frame[:, :, 1]  # one channel suffices: skip blocks repeat all of them exactly
            if m is not None and prev_g is not None and prev_g.shape == g.shape:
                static[k] = identical_fraction(prev_g, g, np.split(m.polys, roi_split))
            prev_g = g.copy()
            read = k + 1
            if k % 15 == 0:
                el = time.perf_counter() - t0
                report_p(P_ANALYZE, k / n, f"Analyzing frames {k}/{n} "
                         f"({k / fps / max(el, 1e-6):.1f}x real-time)")
    if read < n:  # container shorter than reported
        n = read
        rgb, bbox, polys, face_on, blink, pose, static = (
            a[:n] for a in (rgb, bbox, polys, face_on, blink, pose, static))
        last = first + n
    if face_on.mean() < 0.05:
        raise RuntimeError("No face found in the selected clip (detected in "
                           f"{100 * face_on.mean():.1f} % of frames).")
    analysis_s = time.perf_counter() - t0

    # ---------------------------------------------------------------- signal processing
    report_p(P_SIGNAL, 0, "Extracting pulse signal, HRV, blinks, scores")
    sig = analyze_signals(rgb, face_on, blink, pose, fps, cfg.method, cfg.min_hz, cfg.max_hz,
                          cfg.window_s, cfg.step_s, cfg.blinks, static)
    hr, conf, aro = sig.hr, sig.conf, sig.arousal
    start_s = first / fps

    # ---------------------------------------------------------------- render
    files: dict[str, Path] = {}
    if cfg.render_video:
        report_p(P_RENDER, 0, "Rendering annotated video")
        data = {"t": hr.t, "bpm": hr.bpm, "conf": conf, "arousal": aro.score, "labels": aro.labels,
                "reasons": sig.reasons, "bbox": bbox, "polys": polys, "face": face_on}
        files["video"] = render_video(
            meta, first, last, data, out_dir / "annotated.mp4", cfg.output_width,
            progress_cb=lambda f: report_p(P_RENDER, f, f"Rendering annotated video {f * 100:.0f}%"))

    # ---------------------------------------------------------------- reports
    report_p((0.98, 1.0), 0, "Writing reports")
    total_s = time.perf_counter() - t0
    clip_dur = n / fps
    summary, md, rep_files = write_reports(out_dir, {
        "source": str(cfg.url or src), "source_name": source_name,
        "clip_start": report.fmt_ts(start_s), "clip_end": report.fmt_ts(start_s + clip_dur),
        "clip_start_s": round(start_s, 2), "duration_s": round(clip_dur, 1),
        "fps": round(fps, 3), "resolution": f"{meta.width}x{meta.height}",
        "method": cfg.method, "analysis_width": cfg.analysis_width,
        "frames_analyzed": int(n), "face_detected_pct": round(100 * face_on.mean(), 1),
        "blinks_detected": int(len(sig.blink_onsets)),
        "processing_s": round(total_s, 1), "analysis_pass_s": round(analysis_s, 1),
        "speed_x_realtime": round(clip_dur / max(total_s, 1e-6), 2),
    }, sig, start_s, title=f"{source_name[:80]}  |  {cfg.method.upper()}")
    files.update(rep_files)
    report_p((0.98, 1.0), 1, "Done")
    return RunResult(out_dir=out_dir, summary=summary, summary_md=md, files=files)
