"""Hand tracking and hand skin ROIs for a second, independent pulse measurement (desktop app).

When a hand is visible, its skin pulses with the same heart as the face. The live app measures
that pulse separately: if face and hand give the same heart rate, the face estimate is more
believable (stress.confidence_components, q_hand). The hand never replaces the face estimate,
and this is not a lie detector (docs/RESEARCH.md).

MediaPipe HandLandmarker (21 landmarks + handedness) runs on a downscaled frame; skin colour is
averaged on the full-resolution analysis frame, on every frame. The hand is tracked
independently of the face: it is measured also in frames where no face is found.

Landmarks: 0 wrist; 1-4 thumb (CMC, MCP, IP, tip); 5-8 index, 9-12 middle, 13-16 ring,
17-20 pinky (MCP, PIP, DIP, tip).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import MODELS_DIR
from .face import _iou, ensure_file

HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")
HAND_PATH = MODELS_DIR / "hand_landmarker.task"

HAND_ROIS = ("palm", "thumb", "index", "middle", "ring", "pinky")
PALM_IDX = (0, 1, 5, 9, 13, 17)
PALM_SHRINK = 0.25  # palm polygon pulled this far towards its centroid (stay off the edges)
# Distal finger segments (tip, joint below): fingertips are rich in capillaries.
FINGER_SEGS = ((4, 3), (8, 7), (12, 11), (16, 15), (20, 19))
FINGER_HALF_W = 0.07  # half-width of a fingertip quad, in hand sizes (|lm0 - lm9|)
EDGE_ON = 0.15  # |cross| / size^2 below this: hand seen edge-on, facing unknown
FACE_OVERLAP = 0.30  # a hand overlapping the face bbox by more than this share of its area
MIN_PX = 12  # fewest usable pixels in an ROI
MIN_FRAC = 0.30  # least share of the ROI polygon that must survive the pixel mask


def ensure_model() -> str:
    """Download hand_landmarker.task on first use (~7.5 MB)."""
    return str(ensure_file(HAND_URL, HAND_PATH, 5_000_000))


# ---------------------------------------------------------------------------- geometry
def hand_size(px: np.ndarray) -> float:
    """Hand size in pixels: wrist to middle-finger MCP."""
    return max(float(np.linalg.norm(px[9] - px[0])), 1.0)


def palm_polygon(px: np.ndarray) -> np.ndarray:
    """Palm polygon (landmarks 0, 1, 5, 9, 13, 17) shrunk towards its centroid."""
    p = px[list(PALM_IDX)]
    c = p.mean(axis=0)
    return c + (1.0 - PALM_SHRINK) * (p - c)


def finger_polygon(px: np.ndarray, tip: int, dip: int, width: float) -> np.ndarray:
    """Quad around the distal finger segment dip -> tip; `width` is the half-width (px)."""
    a, b = px[dip], px[tip]
    d = b - a
    n = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-6) * width
    return np.stack([a + n, b + n, b - n, a - n])


def hand_polygons(px: np.ndarray) -> list[np.ndarray]:
    """ROI polygons in HAND_ROIS order (pixel coordinates, like `px`)."""
    w = FINGER_HALF_W * hand_size(px)
    return [palm_polygon(px)] + [finger_polygon(px, t, d, w) for t, d in FINGER_SEGS]


def _roi_skin(frame_bgr: np.ndarray, poly_px: np.ndarray) -> tuple[np.ndarray, int]:
    """(mean RGB, usable pixel count) inside a polygon; NaN RGB if unusable."""
    nan = np.full(3, np.nan)
    h, w = frame_bgr.shape[:2]
    x0, y0 = np.floor(poly_px.min(axis=0)).astype(int)
    x1, y1 = np.ceil(poly_px.max(axis=0)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return nan, 0
    crop = frame_bgr[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(poly_px - (x0, y0)).astype(np.int32)], 255)
    inside = mask > 0
    n_in = int(inside.sum())
    if n_in < MIN_PX:
        return nan, 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ok = inside & (hsv[..., 2] >= 40) & (hsv[..., 1] <= 200) & (crop.max(axis=2) < 250)
    n_ok = int(ok.sum())
    if n_ok < MIN_PX or n_ok < MIN_FRAC * n_in:
        return nan, 0
    return crop[ok].astype(np.float64).mean(axis=0)[::-1], n_ok


def roi_skin_mean(frame_bgr: np.ndarray, poly_px: np.ndarray) -> np.ndarray:
    """Mean RGB of the usable skin pixels inside a polygon: dark (V < 40), saturated
    (S > 200) and blown-out (any channel >= 250) pixels are dropped. NaN if fewer than
    MIN_PX pixels, or under MIN_FRAC of the polygon, are left."""
    return _roi_skin(frame_bgr, poly_px)[0]


def palm_facing(px: np.ndarray, true_handedness: str) -> bool | None:
    """True if the palm faces the camera, False for the back of the hand, None when the hand
    is seen edge-on. `true_handedness` is the subject's real hand ("Left"/"Right").

    In image coordinates (y down) a right palm facing the camera has the index MCP (5) on the
    image left of the pinky MCP (17), so (lm5 - lm0) x (lm17 - lm0) > 0. The back of the hand,
    or the left hand, flips the sign."""
    v1, v2 = px[5] - px[0], px[17] - px[0]
    cross = float(v1[0] * v2[1] - v1[1] * v2[0])
    if abs(cross) / hand_size(px) ** 2 < EDGE_ON:
        return None
    right = true_handedness.lower().startswith("r")
    return (cross > 0) if right else (cross < 0)


def hand_motion(prev_px: np.ndarray, px: np.ndarray, dt: float, size: float) -> float:
    """Median landmark speed in hand sizes per second."""
    if dt <= 0:
        return float("nan")
    return float(np.median(np.linalg.norm(px - prev_px, axis=1)) / max(size, 1.0) / dt)


def _bbox(px: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.clip([px[:, 0].min() / w, px[:, 1].min() / h,
                    px[:, 0].max() / w, px[:, 1].max() / h], 0, 1)


def face_overlap(hand_bbox: np.ndarray, face_bbox: np.ndarray | None) -> float:
    """Share of the hand bbox area that lies inside the face bbox."""
    if face_bbox is None:
        return 0.0
    ix = max(0.0, min(hand_bbox[2], face_bbox[2]) - max(hand_bbox[0], face_bbox[0]))
    iy = max(0.0, min(hand_bbox[3], face_bbox[3]) - max(hand_bbox[1], face_bbox[1]))
    area = (hand_bbox[2] - hand_bbox[0]) * (hand_bbox[3] - hand_bbox[1])
    return ix * iy / area if area > 0 else 0.0


@dataclass
class HandMeasure:
    """One frame's measurement of the subject hand. Coordinates are normalized to [0, 1]."""
    rgb: np.ndarray  # (len(HAND_ROIS), 3) mean skin RGB, NaN where unusable
    bbox: np.ndarray  # (4,) x0, y0, x1, y1
    polys: np.ndarray  # (sum of poly_sizes, 2) ROI polygon vertices
    poly_sizes: tuple[int, ...]  # vertices per ROI polygon
    palm_facing: bool | None  # palm (True) or back (False) towards the camera, None edge-on
    motion: float  # median landmark speed, hand sizes per second (NaN if unknown)
    covers_face: bool = False  # the only hand overlaps the face: rgb is all NaN

    def polygons(self) -> list[np.ndarray]:
        return np.split(self.polys, np.cumsum(self.poly_sizes)[:-1])


@dataclass
class _Cand:
    px: np.ndarray  # (21, 2) full-frame pixels
    label: str  # the subject's real hand ("Left"/"Right")
    motion: float = float("nan")


class HandTracker:
    """Per-frame subject-hand tracking and skin measurement. Use as a context manager."""

    SWITCH_RATIO = 1.5  # another hand must score this much higher ...
    SWITCH_FRAMES = 6  # ... for this many consecutive frames before the subject changes

    def __init__(self, model_width: int = 480, every: int = 1, num_hands: int = 2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (HandLandmarker, HandLandmarkerOptions,
                                                   RunningMode)
        self._mp = mp
        self.model_width = model_width
        self.every = max(int(every), 1)
        opts = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model()),
            running_mode=RunningMode.VIDEO, num_hands=num_hands,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self._lm = HandLandmarker.create_from_options(opts)
        self._cands: list[_Cand] = []
        self._cand_t: float | None = None  # time of the last model run (s)
        self._subject: _Cand | None = None  # previous frame's chosen hand (raw landmarks)
        self._challenge = 0
        self._px_s: np.ndarray | None = None
        self._frame_i = 0
        self._last_ts = -1
        self._ts_offset = 0
        self._rebase = False

    def reset(self) -> None:
        """Forget the tracked hand and smoothing (e.g. after a seek). Timestamps may start
        over: they are re-based to stay strictly increasing, as in FaceTracker."""
        self._cands, self._cand_t, self._subject, self._px_s = [], None, None, None
        self._challenge = self._frame_i = 0
        self._rebase = True

    def close(self) -> None:
        self._lm.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ model
    def _detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[_Cand]:
        if self._rebase:
            self._ts_offset = self._last_ts + 1000 - int(timestamp_ms)  # a 1 s gap
            self._rebase = False
        ts = max(int(timestamp_ms) + self._ts_offset, self._last_ts + 1)
        self._last_ts = ts
        H, W = frame_bgr.shape[:2]
        small = frame_bgr
        if W > self.model_width:
            sh = max(int(round(H * self.model_width / W)), 16)
            small = cv2.resize(frame_bgr, (self.model_width, sh), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        res = self._lm.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        out = []
        for i, lms in enumerate(res.hand_landmarks or []):
            px = np.array([(p.x, p.y) for p in lms], dtype=np.float64) * (W, H)
            label = res.handedness[i][0].category_name if res.handedness else "Right"
            # MediaPipe labels hands as if the image were mirrored (selfie view); our frames
            # are not mirrored, so the subject's real hand is the opposite label.
            out.append(_Cand(px, "Left" if label == "Right" else "Right"))
        return out

    @staticmethod
    def _match(c: _Cand, prev: list[_Cand]) -> _Cand | None:
        """The previous hand nearest to `c` (wrist within half a hand size), if any."""
        best, best_d = None, 0.5 * hand_size(c.px)
        for p in prev:
            d = float(np.linalg.norm(p.px[0] - c.px[0]))
            if d < best_d:
                best, best_d = p, d
        return best

    def _smooth(self, px: np.ndarray, new_subject: bool) -> np.ndarray:
        """Adaptive exponential smoothing as in FaceTracker._smooth_landmarks."""
        prev = self._px_s
        if new_subject or prev is None:
            self._px_s = px
            return px
        disp = np.median(np.linalg.norm(px - prev, axis=1)) / hand_size(px)
        if disp > 0.25:
            self._px_s = px
            return px
        alpha = float(np.clip(disp / 0.03, 0.25, 1.0))
        self._px_s = alpha * px + (1 - alpha) * prev
        return self._px_s

    # ------------------------------------------------------------------ main entry
    def process(self, frame_bgr: np.ndarray, face_bbox: np.ndarray | None,
                timestamp_ms: int) -> HandMeasure | None:
        """Measure the subject hand in one frame (`frame_bgr` = the analysis frame; the
        model sees it downscaled to `model_width`). `face_bbox`: normalized face box or None.
        None if no hand is visible."""
        H, W = frame_bgr.shape[:2]
        t = timestamp_ms / 1000.0
        if self._frame_i % self.every == 0:
            prev = self._cands
            cands = self._detect(frame_bgr, timestamp_ms)
            dt = t - self._cand_t if self._cand_t is not None else 0.0
            for c in cands:
                p = self._match(c, prev)
                if p is not None and dt > 0:
                    c.motion = hand_motion(p.px, c.px, dt, hand_size(c.px))
            self._cands, self._cand_t = cands, t
        self._frame_i += 1
        if not self._cands:
            self._subject, self._px_s, self._challenge = None, None, 0
            return None

        free, covering = [], []
        for c in self._cands:
            bb = _bbox(c.px, W, H)
            (covering if face_overlap(bb, face_bbox) > FACE_OVERLAP else free).append((c, bb))
        if not free:
            c, bb = covering[0]
            self._subject, self._px_s, self._challenge = None, None, 0
            polys = hand_polygons(c.px)
            return HandMeasure(rgb=np.full((len(HAND_ROIS), 3), np.nan), bbox=bb,
                               polys=np.concatenate(polys) / (W, H),
                               poly_sizes=tuple(len(p) for p in polys),
                               palm_facing=palm_facing(c.px, c.label), motion=c.motion,
                               covers_face=True)

        # score = usable skin area x steadiness (only needed to choose between hands)
        scores = [1.0]
        if len(free) > 1:
            scores = []
            for c, _ in free:
                area = sum(_roi_skin(frame_bgr, p)[1] for p in hand_polygons(c.px))
                mot = c.motion if np.isfinite(c.motion) else 0.5
                scores.append(area / (1.0 + mot))
        best = int(np.argmax(scores))
        cur = None
        if self._subject is not None:
            for i, (c, bb) in enumerate(free):
                if (_iou(bb, _bbox(self._subject.px, W, H)) > 0.3
                        or self._match(c, [self._subject]) is not None):
                    cur = i
                    break
        if cur is None:
            chosen, self._challenge = best, 0
        elif best != cur and scores[best] > self.SWITCH_RATIO * scores[cur]:
            self._challenge += 1
            chosen = best if self._challenge >= self.SWITCH_FRAMES else cur
            if chosen == best:
                self._challenge = 0
        else:
            chosen, self._challenge = cur, 0
        c, _ = free[chosen]
        px = self._smooth(c.px, new_subject=cur is None or chosen != cur)
        self._subject = c
        polys = hand_polygons(px)
        rgb = np.stack([_roi_skin(frame_bgr, p)[0] for p in polys])
        return HandMeasure(rgb=rgb, bbox=_bbox(px, W, H), polys=np.concatenate(polys) / (W, H),
                           poly_sizes=tuple(len(p) for p in polys),
                           palm_facing=palm_facing(px, c.label), motion=c.motion)
