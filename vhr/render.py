"""Annotated video rendering: overlay drawn with OpenCV, encoded by ffmpeg (H.264 + source audio)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .face import ROIS
from .stress import RELIABLE_CONF
from .video import FFmpegWriter, VideoMeta, iter_frames

COL = {  # BGR
    "Calm": (120, 200, 90),
    "Elevated": (40, 190, 250),
    "High": (60, 60, 235),
    "Unreliable": (150, 150, 150),
    "Calibrating": (200, 170, 120),
    "text": (245, 245, 245),
    "dim": (160, 160, 160),
    "spark": (90, 200, 255),
    "hand": (230, 210, 40),  # cyan: hand ROIs and hand BPM (desktop app)
}
HAND_AGREE_BPM = 5.0  # |face - hand| shown as "agrees" (= live.HAND_AGREE_SHOW)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Short overlay wording for stress.limiting_factor labels.
SHORT_REASON = {"Static scene (video compression)": "static scene (compression)"}


def _interp(series: np.ndarray, t_axis: np.ndarray, t: float) -> float:
    m = np.isfinite(series)
    if not m.any():
        return float("nan")
    return float(np.interp(t, t_axis[m], series[m]))


def _text(img, txt, org, scale, color, thick=1):
    cv2.putText(img, txt, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


class Overlay:
    def __init__(self, data: dict, fps: float, first: int):
        """`data` holds per-second arrays (t, bpm, conf, arousal, labels, optional reasons =
        stress.limiting_factor per second) and per-frame arrays (bbox, polys, face) indexed
        from `first`. Optional desktop-app series (resp, resp_conf, voice, expr_top) add two
        lines to the panel, and "hand_bpm" (hand tracking, valid seconds, NaN otherwise) one
        more; without them the overlay is unchanged."""
        self.d = data
        self.fps = fps
        self.first = first
        self._bbox_s = None
        self._corner: str | None = None

    def _pick_corner(self, w: int, h: int, pw: int, ph: int, margin: int) -> str:
        """Corner whose panel area overlaps the tracked face the least over the clip
        (chosen once per video so the panel never jumps around). Top corners preferred."""
        face = np.asarray(self.d["face"], bool)
        bb = np.asarray(self.d["bbox"])[face][::5] * (w, h, w, h)
        best, best_cost = "tl", np.inf
        for name, penalty in (("tl", 0.0), ("tr", 0.0), ("bl", 0.15), ("br", 0.15)):
            x0 = margin if name[1] == "l" else w - margin - pw
            y0 = margin if name[0] == "t" else h - margin - ph
            if len(bb):
                ix = np.clip(np.minimum(bb[:, 2], x0 + pw) - np.maximum(bb[:, 0], x0), 0, None)
                iy = np.clip(np.minimum(bb[:, 3], y0 + ph) - np.maximum(bb[:, 1], y0), 0, None)
                cost = (ix * iy).mean() / (pw * ph)
            else:
                cost = 0.0
            if cost + penalty < best_cost:
                best, best_cost = name, cost + penalty
        return best

    def draw(self, frame: np.ndarray, idx: int) -> np.ndarray:
        d = self.d
        k = idx - self.first
        t = k / self.fps
        sec = min(int(t), len(d["t"]) - 1)
        label = d["labels"][sec] if sec >= 0 else "Unreliable"
        face = k < len(d["face"]) and d["face"][k]
        return self.draw_at(frame, t, d["bbox"][k] if face else None,
                            d["polys"][k] if face else None, label)

    def draw_at(self, frame: np.ndarray, t: float, bbox: np.ndarray | None,
                polys: np.ndarray | None, label: str, footer: str | None = None,
                hand=None) -> np.ndarray:
        """Draw the overlay for time `t` (s, on the `d["t"]` axis) with the given face box and
        ROI polygons (normalized, None = no face). Used by file rendering and the live app.
        `hand`: a vhr.hands.HandMeasure (desktop app) whose ROIs are drawn in cyan."""
        d = self.d
        h, w = frame.shape[:2]
        u = max(h / 720.0, 0.5)  # UI scale

        bpm = _interp(d["bpm"], d["t"], t)
        conf = _interp(d["conf"], d["t"], t)
        aro = _interp(d["arousal"], d["t"], t)
        reliable = np.isfinite(conf) and conf >= RELIABLE_CONF
        color = COL.get(label, COL["Unreliable"])

        # ---- face box (exponentially smoothed to avoid jitter)
        if bbox is not None:
            bb = bbox * (w, h, w, h)
            self._bbox_s = bb if self._bbox_s is None else 0.6 * self._bbox_s + 0.4 * bb
            x0, y0, x1, y1 = self._bbox_s.astype(int)
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, max(int(2 * u), 1), cv2.LINE_AA)
            off = 0
            for idxs in ROIS.values():
                pts = (polys[off:off + len(idxs)] * (w, h)).astype(np.int32)
                off += len(idxs)
                cv2.polylines(frame, [pts], True, (200, 200, 200), 1, cv2.LINE_AA)
            tag = f"{bpm:.0f} BPM" if np.isfinite(bpm) else "-- BPM"
            _text(frame, tag, (x0, max(y0 - int(8 * u), int(20 * u))), 0.7 * u,
                  color if reliable else COL["dim"], max(int(2 * u), 1))
        else:
            self._bbox_s = None
        hand_bpm = self._hand_bpm(t)
        if hand is not None:
            self._draw_hand(frame, hand, hand_bpm, u)

        # ---- info panel (top-left)
        extra = "resp" in d  # desktop app: breathing / voice / expression lines
        has_hand = "hand_bpm" in d  # desktop app with hand tracking: one more line
        pw, ph = int(330 * u), int((208 + (36 if extra else 0) + (18 if has_hand else 0)) * u)
        margin = int(12 * u)
        if self._corner is None:
            self._corner = self._pick_corner(w, h, pw, ph, margin)
        x = margin if self._corner[1] == "l" else w - margin - pw
        y = margin if self._corner[0] == "t" else h - margin - ph
        roi = frame[y:y + ph, x:x + pw]
        frame[y:y + ph, x:x + pw] = (roi * 0.25).astype(np.uint8)
        lh = int(30 * u)
        cy = y + int(30 * u)
        val_col = COL["text"] if reliable else COL["dim"]
        _text(frame, f"HR   {bpm:5.0f} BPM" if np.isfinite(bpm) else "HR     -- BPM",
              (x + int(10 * u), cy), 0.75 * u, val_col, max(int(2 * u), 1))
        cy += lh
        _text(frame, f"Conf {conf:5.0f} %" if np.isfinite(conf) else "Conf   -- %",
              (x + int(10 * u), cy), 0.6 * u, COL["text"])
        # confidence mini-bar
        bx = x + int(190 * u)
        bw = int(120 * u)
        cv2.rectangle(frame, (bx, cy - int(12 * u)), (bx + bw, cy - int(2 * u)), (80, 80, 80), -1)
        if np.isfinite(conf):
            cc = COL["Calm"] if conf >= 60 else COL["Elevated"] if conf >= RELIABLE_CONF else COL["High"]
            cv2.rectangle(frame, (bx, cy - int(12 * u)),
                          (bx + int(bw * conf / 100), cy - int(2 * u)), cc, -1)
        cy += lh
        _text(frame, f"Arousal {aro:3.0f}  {label}" if np.isfinite(aro) else f"Arousal --  {label}",
              (x + int(10 * u), cy), 0.6 * u, color)
        cy += int(8 * u)
        # arousal bar 0..100 with baseline tick at 50
        ax0, ax1 = x + int(10 * u), x + pw - int(10 * u)
        cv2.rectangle(frame, (ax0, cy), (ax1, cy + int(8 * u)), (80, 80, 80), -1)
        if np.isfinite(aro):
            cv2.rectangle(frame, (ax0, cy), (ax0 + int((ax1 - ax0) * aro / 100), cy + int(8 * u)),
                          color, -1)
        mid = (ax0 + ax1) // 2
        cv2.line(frame, (mid, cy - int(3 * u)), (mid, cy + int(11 * u)), COL["text"], 1)
        cy += int(18 * u)
        if not reliable:
            _text(frame, self._reason_text(t), (x + int(10 * u), cy + int(8 * u)), 0.42 * u,
                  COL["dim"])
        cy += int(18 * u)
        if extra:
            i = self._sec(t)
            rr = _interp(d["resp"], d["t"], t) if len(d["resp"]) else float("nan")
            rc = d["resp_conf"][i] if i is not None and i < len(d["resp_conf"]) else 0.0
            ok = np.isfinite(rr) and rc >= RELIABLE_CONF
            _text(frame, f"Breath {rr:4.0f} /min (exp.)" if ok else "Breath  -- /min (exp.)",
                  (x + int(10 * u), cy + int(8 * u)), 0.42 * u, COL["text"] if ok else COL["dim"])
            cy += int(18 * u)
            parts = []
            vo = d["voice"][i] if i is not None and i < len(d.get("voice", [])) else ""
            ex = d["expr_top"][i] if i is not None and i < len(d.get("expr_top", [])) else ""
            if vo:
                parts.append(f"Voice: {vo}")
            if ex:
                parts.append(f"Face: {ex}")
            _text(frame, "   ".join(parts), (x + int(10 * u), cy + int(8 * u)), 0.42 * u,
                  COL["text"])
            cy += int(18 * u)
        if has_hand:
            if np.isfinite(hand_bpm):
                delta = abs(bpm - hand_bpm) if np.isfinite(bpm) else float("nan")
                rel = ("" if not np.isfinite(delta) else "  (agrees)" if delta <= HAND_AGREE_BPM
                       else f"  (differs by {delta:.0f})")
                txt, col = f"Hand {hand_bpm:4.0f} BPM{rel}", COL["hand"]
            else:
                txt, col = "Hand   -- BPM", COL["dim"]
            _text(frame, txt, (x + int(10 * u), cy + int(8 * u)), 0.42 * u, col)
            cy += int(18 * u)

        # sparkline: last 30 s of BPM
        sx0, sx1 = x + int(10 * u), x + pw - int(10 * u)
        sy0, sy1 = cy, y + ph - int(22 * u)
        m = (d["t"] <= t) & (d["t"] >= t - 30) & np.isfinite(d["bpm"])
        if m.sum() >= 2:
            tt, bb_ = d["t"][m], d["bpm"][m]
            lo, hi = min(bb_.min(), 60) - 5, max(bb_.max(), 100) + 5
            xs = sx0 + (tt - (t - 30)) / 30 * (sx1 - sx0)
            ys = sy1 - (bb_ - lo) / (hi - lo) * (sy1 - sy0)
            cv2.polylines(frame, [np.stack([xs, ys], 1).astype(np.int32)], False, COL["spark"],
                          max(int(1.5 * u), 1), cv2.LINE_AA)
            _text(frame, f"{hi:.0f}", (sx1 - int(28 * u), sy0 + int(10 * u)), 0.35 * u, COL["dim"])
            _text(frame, f"{lo:.0f}", (sx1 - int(28 * u), sy1), 0.35 * u, COL["dim"])
        _text(frame, "30 s", (sx0, sy1), 0.35 * u, COL["dim"])
        _text(frame, "Physiological arousal estimate - NOT a lie detector",
              (x + int(10 * u), y + ph - int(6 * u)), 0.38 * u, COL["dim"])
        if footer:
            _text(frame, footer, (int(10 * u), h - int(10 * u)), 0.45 * u, COL["dim"])
        return frame


    def _hand_bpm(self, t: float) -> float:
        """Hand BPM of the second in effect at t (NaN when invalid or without hand data)."""
        hb = self.d.get("hand_bpm")
        i = self._sec(t)
        if hb is None or i is None or i >= len(hb):
            return float("nan")
        return float(hb[i])

    @staticmethod
    def _draw_hand(frame: np.ndarray, hand, hand_bpm: float, u: float) -> None:
        h, w = frame.shape[:2]
        for poly in hand.polygons():
            cv2.polylines(frame, [(poly * (w, h)).astype(np.int32)], True, COL["hand"], 1,
                          cv2.LINE_AA)
        x0, y0 = int(hand.bbox[0] * w), int(hand.bbox[1] * h)
        tag = f"Hand {hand_bpm:.0f}" if np.isfinite(hand_bpm) else "Hand --"
        _text(frame, tag, (x0, max(y0 - int(8 * u), int(20 * u))), 0.6 * u,
              COL["hand"] if np.isfinite(hand_bpm) else COL["dim"], max(int(2 * u), 1))

    def _sec(self, t: float) -> int | None:
        """Index of the per-second entry in effect at time t (None before the first)."""
        tt = self.d["t"]
        if not len(tt):
            return None
        i = int(np.searchsorted(tt, t, side="right") - 1)
        return min(max(i, 0), len(tt) - 1)

    def _reason_text(self, t: float) -> str:
        reasons = self.d.get("reasons")
        if reasons is not None and len(reasons):
            i = int(np.clip(np.searchsorted(self.d["t"], t, side="right") - 1, 0, len(reasons) - 1))
            r = reasons[i]
            if r and r != "OK":
                return "Low confidence: " + SHORT_REASON.get(r, r[0].lower() + r[1:])
        return "Low confidence - do not interpret"


def render_video(meta: VideoMeta, first: int, last: int, data: dict, out_path: Path,
                 output_width: int | None = None,
                 progress_cb: Callable[[float], None] | None = None) -> Path:
    """Re-read the clip at full resolution, draw the overlay, encode H.264 with source audio."""
    overlay = Overlay(data, meta.fps, first)
    ow, oh = meta.width, meta.height
    if output_width and output_width < meta.width:
        ow = int(output_width) // 2 * 2
        oh = int(round(meta.height * ow / meta.width)) // 2 * 2
    oh, ow = oh // 2 * 2, ow // 2 * 2
    total = max(last - first, 1)
    audio = (meta.path, first / meta.fps, (last - first) / meta.fps)
    with FFmpegWriter(out_path, ow, oh, meta.fps, "bgr24", audio=audio) as writer:
        for idx, frame in iter_frames(meta, first, last):
            writer.write(overlay.draw(_fit(frame, ow, oh), idx))
            if progress_cb and (idx - first) % 30 == 0:
                progress_cb((idx - first) / total)
    return out_path


def _fit(frame: np.ndarray, ow: int, oh: int) -> np.ndarray:
    if frame.shape[1] != ow or frame.shape[0] != oh:
        frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
    return frame


