"""Summary statistics, JSON/CSV/Markdown export and the timeline plot."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .stress import REASON_HINTS, RELIABLE_CONF


def fmt_ts(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    h, rem = divmod(int(round(seconds)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _f(x, nd=1):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def find_jumps(t_abs: np.ndarray, bpm: np.ndarray, conf: np.ndarray, lag_s: int = 5,
               top_n: int = 5, min_sep_s: float = 10.0, min_delta: float = 3.0) -> list[dict]:
    """Largest |BPM(t) - BPM(t - lag)| (>= min_delta) among reliable seconds, separated by min_sep_s."""
    n = len(bpm)
    if n <= lag_s:
        return []
    d = np.full(n, np.nan)
    d[lag_s:] = bpm[lag_s:] - bpm[:-lag_s]
    ok = (conf >= RELIABLE_CONF)
    ok[lag_s:] &= conf[:-lag_s] >= RELIABLE_CONF
    ok[:lag_s] = False
    cand = np.where(ok & np.isfinite(d) & (np.abs(np.nan_to_num(d)) >= min_delta))[0]
    order = cand[np.argsort(-np.abs(d[cand]))]
    picked: list[int] = []
    for i in order:
        if all(abs(t_abs[i] - t_abs[j]) >= min_sep_s for j in picked):
            picked.append(i)
        if len(picked) >= top_n:
            break
    out = []
    for i in sorted(picked, key=lambda j: -abs(d[j])):
        out.append({
            "time_s": _f(t_abs[i]), "timestamp": fmt_ts(t_abs[i]),
            "from_time": fmt_ts(t_abs[i - lag_s]),
            "bpm_from": _f(bpm[i - lag_s]), "bpm_to": _f(bpm[i]),
            "delta_bpm": _f(d[i]), "confidence": _f(conf[i], 0),
        })
    return out


def build_summary(meta: dict, series: dict) -> dict:
    t_abs = series["time_s"]
    bpm, conf, aro = series["bpm"], series["confidence"], series["arousal"]
    rel = (conf >= RELIABLE_CONF) & np.isfinite(bpm)
    b = bpm[rel] if rel.any() else bpm[np.isfinite(bpm)]

    def stat(fn, x):
        return _f(fn(x)) if len(x) else None

    labels = series["label"]
    n = max(len(labels), 1)
    shares = {k: round(100 * sum(1 for l in labels if l == k) / n, 1)
              for k in ("Calm", "Elevated", "High", "Unreliable")}
    reasons_pct, dominant = unreliable_reasons(series.get("reasons"))
    peak_i = int(np.nanargmax(np.where(rel, aro, np.nan))) if rel.any() else None

    return {
        **meta,
        "reliable_seconds_pct": round(100 * rel.mean(), 1) if len(rel) else 0.0,
        "bpm_based_on": "reliable seconds only" if rel.any() else "all seconds (none reliable)",
        "bpm_mean": stat(np.mean, b), "bpm_min": stat(np.min, b), "bpm_max": stat(np.max, b),
        "bpm_std": stat(np.std, b),
        "confidence_mean": stat(np.nanmean, conf),
        "arousal_mean": stat(np.nanmean, aro),
        "arousal_peak": None if peak_i is None else {
            "time_s": _f(t_abs[peak_i]), "timestamp": fmt_ts(t_abs[peak_i]),
            "score": _f(aro[peak_i]), "bpm": _f(bpm[peak_i])},
        "label_share_pct": shares,
        "unreliable_reasons_pct": reasons_pct,
        "unreliable_main_reason": dominant,
        "unreliable_hint": REASON_HINTS.get(dominant) if dominant else None,
        "rmssd_median_ms": _f(np.nanmedian(series["rmssd"][rel]))
        if rel.any() and np.isfinite(series["rmssd"][rel]).any() else None,
        "blink_rate_median_per_min": _f(np.nanmedian(series["blink_rate"]))
        if np.isfinite(series["blink_rate"]).any() else None,
        "largest_jumps": find_jumps(t_abs, bpm, conf),
        "disclaimer": ("Arousal is a relative physiological activation estimate from camera-based "
                       "pulse. It does not detect lies or specific emotions."),
    }


def unreliable_reasons(reasons: list[str] | None) -> tuple[dict[str, float], str | None]:
    """Share (% of unreliable seconds) per limiting factor, largest first, and the dominant one."""
    bad = [r for r in (reasons or []) if r != "OK"]
    if not bad:
        return {}, None
    names, counts = np.unique(bad, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    pct = {str(names[i]): round(100.0 * int(counts[i]) / len(bad), 1) for i in order}
    return pct, str(names[order[0]])


def write_csv(path: Path, series: dict) -> None:
    keys = list(series)
    n = len(series[keys[0]])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for i in range(n):
            row = []
            for k in keys:
                v = series[k][i]
                if isinstance(v, (float, np.floating)):
                    row.append("" if not np.isfinite(v) else f"{v:.3f}")
                else:
                    row.append(v)
            w.writerow(row)


def write_json(path: Path, summary: dict) -> None:
    path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


def summary_markdown(s: dict) -> str:
    def v(x, unit=""):
        return "n/a" if x is None else f"{x:g}{unit}"

    lines = [
        f"## VideoHR summary - {s.get('source_name', '')}",
        "",
        f"- **Clip:** {s['clip_start']} - {s['clip_end']} ({v(s['duration_s'], ' s')}), "
        f"method **{s['method'].upper()}**",
        f"- **Face detected:** {v(s['face_detected_pct'], ' %')} of frames; "
        f"**reliable seconds:** {v(s['reliable_seconds_pct'], ' %')}",
        f"- **Heart rate** ({s['bpm_based_on']}): mean **{v(s['bpm_mean'])} BPM**, "
        f"min {v(s['bpm_min'])}, max {v(s['bpm_max'])}, SD {v(s['bpm_std'])}",
        f"- **Mean confidence:** {v(s['confidence_mean'], ' %')}",
        f"- **Arousal:** mean {v(s['arousal_mean'])} / 100 (50 = own baseline); "
        + ", ".join(f"{k} {p:g} %" for k, p in s["label_share_pct"].items()),
    ]
    if s.get("arousal_peak"):
        p = s["arousal_peak"]
        lines.append(f"- **Peak arousal:** {p['score']:g} at {p['timestamp']} (HR {v(p['bpm'])})")
    lines.append(f"- **HRV (RMSSD, median):** {v(s['rmssd_median_ms'], ' ms')} - "
                 f"**blink rate:** {v(s['blink_rate_median_per_min'], ' /min')}")
    if s.get("unreliable_reasons_pct"):
        lines.append("- **Why confidence was low** (share of unreliable seconds): "
                     + ", ".join(f"{k} {p:g} %" for k, p in s["unreliable_reasons_pct"].items()))
        if s.get("unreliable_hint"):
            lines.append(f"  - Mostly *{s['unreliable_main_reason']}*: {s['unreliable_hint']}.")
    # desktop-app channels (present only in live-app reports)
    if s.get("voice"):
        vo = s["voice"]
        lines.append(f"- **Voice:** speech {v(vo['speech_pct'], ' %')} of the time, the tracked "
                     f"face speaking {v(vo['subject_speaking_pct'], ' %')} of seconds; median "
                     f"pitch {v(vo['f0_median_hz'], ' Hz')}, "
                     f"{v(vo['syllable_rate_median'], ' syllables/s')}")
    if s.get("expression_pct"):
        lines.append("- **Facial expression** (share of seconds; descriptive, not emotions): "
                     + ", ".join(f"{k} {p:g} %" for k, p in s["expression_pct"].items()))
    if s.get("breathing_experimental"):
        br = s["breathing_experimental"]
        lines.append(f"- **Breathing (experimental, unvalidated):** median "
                     f"{v(br['rate_median_per_min'], ' /min')} over reliable seconds "
                     f"({v(br['reliable_seconds_pct'], ' %')} of seconds)")
    if s.get("hand"):
        hd = s["hand"]
        lines.append(f"- **Hand** (second pulse measurement, same heart): valid in "
                     f"{v(hd['valid_seconds_pct'], ' %')} of seconds; median |face - hand| "
                     f"{v(hd['median_delta_bpm'], ' BPM')}, within 5 BPM in "
                     f"{v(hd['agree_pct'], ' %')} of the seconds both were valid; palm towards "
                     f"the camera {v(hd['palm_facing_pct'], ' %')} of the time")
    lines += ["", "### Largest pulse changes (5 s span, reliable segments)", ""]
    if s["largest_jumps"]:
        lines += ["| Time | From -> To (BPM) | Delta | Confidence |", "|---|---|---|---|"]
        for j in s["largest_jumps"]:
            lines.append(f"| {j['from_time']} -> {j['timestamp']} | {j['bpm_from']:g} -> "
                         f"{j['bpm_to']:g} | {j['delta_bpm']:+g} | {j['confidence']:g} % |")
    else:
        lines.append("_No reliable segments long enough to report jumps._")
    lines += ["", f"_{s['disclaimer']}_", "",
              f"Processing: {v(s['processing_s'], ' s')} "
              f"({v(s['speed_x_realtime'], 'x')} real-time)"]
    return "\n".join(lines)


def plot_timeline(path: Path, series: dict, jumps: list[dict], title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = series["time_s"]
    bpm, conf, aro = series["bpm"], series["confidence"], series["arousal"]
    rel = conf >= RELIABLE_CONF

    extra = "resp_rate" in series  # desktop-app reports: breathing / voice / expression panel
    ratios = [2.2, 1, 1.4] + ([1.3] if extra else [])
    fig, axes = plt.subplots(len(ratios), 1, figsize=(12, 7.5 + (2.2 if extra else 0)),
                             sharex=True, gridspec_kw={"height_ratios": ratios})
    ink, muted, accent = "#222222", "#9a9a9a", "#2a6fdb"
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.tick_params(colors=ink, labelsize=9)

    ax = axes[0]
    ax.plot(t, bpm, color=muted, lw=1, label="all estimates")
    ax.plot(t, np.where(rel, bpm, np.nan), color=accent, lw=1.8, label="reliable (conf >= 40 %)")
    if "hand_bpm" in series:  # desktop app with hand tracking: valid hand seconds only
        hv = np.asarray(series["hand_valid"], float) > 0
        ax.plot(t, np.where(hv, np.asarray(series["hand_bpm"], float), np.nan),
                color="#17a2b8", lw=1.2, label="hand (valid)")
    if np.isfinite(series["bpm_raw"]).any():
        ax.scatter(t, series["bpm_raw"], s=3, color="#c9c9c9", zorder=0, label="raw spectral peak")
    for j in jumps:
        ax.axvline(j["time_s"], color="#d9534f", lw=0.8, ls="--")
        ax.annotate(f"{j['delta_bpm']:+.0f}", (j["time_s"], np.nanmax(bpm) if np.isfinite(bpm).any() else 0),
                    color="#d9534f", fontsize=8, ha="center", va="bottom")
    ax.set_ylabel("Heart rate (BPM)", color=ink)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=4 if "hand_bpm" in series else 3, fontsize=8, frameon=False)

    ax = axes[1]
    ax.fill_between(t, 0, conf, color=accent, alpha=0.25, lw=0)
    ax.plot(t, conf, color=accent, lw=1)
    ax.axhline(RELIABLE_CONF, color=muted, lw=0.8, ls=":")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Confidence (%)", color=ink)

    if extra:
        ax = axes[3]
        rr, rc = np.asarray(series["resp_rate"], float), np.asarray(series["resp_conf"], float)
        if "subject_speaking" in series:
            sp = np.asarray(series["subject_speaking"], float) > 0
            ax.fill_between(t, 0, 40, where=sp, color="#e3ecf9", lw=0, step="mid",
                            label="tracked face speaking")
        ax.plot(t, rr, color=muted, lw=1, label="breathing (all)")
        ax.plot(t, np.where(rc >= 40, rr, np.nan), color="#2f9e6e", lw=1.8,
                label="breathing (reliable)")
        for name, col in (("expr_smile", "#e0a020"), ("expr_frown", "#c0392b")):
            if name in series:
                ax.plot(t, 40 * np.asarray(series[name], float), color=col, lw=0.9, alpha=0.8,
                        label=f"{name[5:]} (x40)")
        ax.set_ylim(0, 40)
        ax.set_ylabel("Breaths/min\n(experimental)", color=ink)
        ax.legend(loc="upper left", ncol=5, fontsize=7, frameon=False)

    ax = axes[2]
    ax.axhspan(70, 100, color="#f2d0d0", lw=0)
    ax.axhspan(55, 70, color="#fbe8c8", lw=0)
    ax.plot(t, aro, color=ink, lw=1.4)
    ax.axhline(50, color=muted, lw=0.8, ls=":")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Arousal (0-100)", color=ink)
    ax = axes[-1]
    ax.set_xlabel("Time in source video", color=ink)
    ticks = ax.get_xticks()
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt_ts(x) for x in ticks])
    ax.set_xlim(t[0] if len(t) else 0, t[-1] if len(t) else 1)

    if title:
        fig.suptitle(title, fontsize=11, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
