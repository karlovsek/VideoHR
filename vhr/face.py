"""Face detection, subject selection, landmarks, skin ROIs and per-frame measurements.

Two-stage design:
1. OpenCV YuNet finds all faces on the (downscaled) frame - it handles small faces well.
2. The subject is selected among them (size x centrality, with hysteresis), and
   MediaPipe FaceLandmarker runs on a crop around that face, so the face always fills the
   landmarker input. (FaceLandmarker's built-in short-range detector misses faces that are
   only ~10 % of the frame wide, which is typical for news/interview footage.)
Skin colour is averaged on the full-resolution frame for maximum pixel count.
"""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import MODELS_DIR

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = MODELS_DIR / "face_landmarker.task"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
CROP_SCALE = 1.8  # crop side = CROP_SCALE * detected face size
CROP_SIZE = 256  # landmarker input crop is resized to this width

# MediaPipe face-mesh landmark indices for skin regions (canonical 468-point mesh).
# Image-left/right are mirror pairs (117<->346, 118<->347, ...).
ROIS: dict[str, list[int]] = {
    "forehead": [67, 109, 10, 338, 297, 299, 296, 336, 9, 107, 66, 69],
    "cheek_l": [117, 118, 101, 36, 205, 187, 123],
    "cheek_r": [346, 347, 330, 266, 425, 411, 352],
}
ROI_NAMES = tuple(ROIS)

# Regions for skin masks (MediaPipe face-mesh contours)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54,
             103, 67, 109]
NON_SKIN = {
    "eye_l": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "eye_r": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "brow_l": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    "brow_r": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    "lips": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39,
             40, 185],
}


NOSE_TIP = 1
FACE_LEFT, FACE_RIGHT = 234, 454  # face width reference


def skin_mask(landmarks: np.ndarray, h: int, w: int, feather: float = 0.04) -> np.ndarray:
    """Soft (0..1) mask of facial skin: face oval minus eyes, eyebrows and lips.
    `feather` is the edge softness as a fraction of the face width (0 = hard 0/1 mask)."""
    px = landmarks * (w, h)
    face_w = max(np.ptp(px[FACE_OVAL, 0]), 1.0)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(px[FACE_OVAL]).astype(np.int32)], 255)
    pad = max(int(face_w * 0.03), 1)
    for idx in NON_SKIN.values():
        hull = cv2.convexHull(np.round(px[idx]).astype(np.int32))
        cv2.fillPoly(m, [hull], 0)
        cv2.polylines(m, [hull], True, 0, 2 * pad)
    mask = m.astype(np.float32) / 255.0
    if feather <= 0:
        return mask
    return cv2.GaussianBlur(mask, (0, 0), max(face_w * feather, 1.0))


def ensure_file(url: str, path: Path, min_size: int) -> Path:
    """Download `url` to `path` once (atomic .part rename, size-checked)."""
    if path.exists() and path.stat().st_size >= min_size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


def ensure_models() -> tuple[Path, Path]:
    """Download the model files on first use (~4 MB total)."""
    return (ensure_file(MODEL_URL, MODEL_PATH, 1_000_000),
            ensure_file(YUNET_URL, YUNET_PATH, 100_000))


# Facial expression channels (MediaPipe blendshapes, left/right averaged). Descriptive only:
# they describe facial movements, not emotions (docs/RESEARCH.md).
EXPR_NAMES = ("smile", "frown", "brow_raise", "lip_press", "jaw_open", "squint", "gaze_away")
_EXPR_PAIRS = {"smile": "mouthSmile", "frown": "browDown", "lip_press": "mouthPress",
               "squint": "eyeSquint"}
_GAZE = ("eyeLookOut", "eyeLookIn", "eyeLookUp", "eyeLookDown")


def expression_vector(scores: dict[str, float]) -> np.ndarray:
    """Blendshape name -> score dict to the EXPR_NAMES vector (0..1)."""
    def lr(base):
        return 0.5 * (scores.get(base + "Left", 0.0) + scores.get(base + "Right", 0.0))
    v = {k: lr(b) for k, b in _EXPR_PAIRS.items()}
    v["brow_raise"] = scores.get("browInnerUp", 0.0)
    v["jaw_open"] = scores.get("jawOpen", 0.0)
    v["gaze_away"] = max(lr(g) for g in _GAZE)
    return np.array([v[k] for k in EXPR_NAMES])


@dataclass
class FrameMeasure:
    """Measurements for one frame. Coordinates are normalized to [0, 1]."""
    rgb: np.ndarray  # (n_rois, 3) mean skin RGB, NaN if ROI unusable
    bbox: np.ndarray  # (4,) x0, y0, x1, y1
    polys: np.ndarray  # (sum of ROI points, 2) normalized ROI polygon vertices
    blink: float  # 0..1 mean eye-blink blendshape (NaN if disabled)
    pose: np.ndarray  # (5,) nose_x, nose_y (face widths), yaw, pitch, roll (deg)
    landmarks: np.ndarray | None = None  # (478, 2) all normalized landmarks
    expr: np.ndarray | None = None  # (len(EXPR_NAMES),) expression channels, None if disabled
    patch_rgb: np.ndarray | None = None  # (P, 3) pulse-map patch RGB (desktop app), None if off


def _euler_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    r = m[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _skin_mean(frame_bgr: np.ndarray, poly_px: np.ndarray) -> np.ndarray:
    """Mean RGB of skin-like pixels inside a polygon; NaN if too few pixels."""
    h, w = frame_bgr.shape[:2]
    x0, y0 = np.floor(poly_px.min(axis=0)).astype(int)
    x1, y1 = np.ceil(poly_px.max(axis=0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, w), min(y1, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return np.full(3, np.nan)
    crop = frame_bgr[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(poly_px - (x0, y0)).astype(np.int32)], 255)
    inside = mask > 0
    n_inside = int(inside.sum())
    if n_inside < 20:
        return np.full(3, np.nan)
    # Loose YCrCb skin gate removes hair, eyebrows, glasses frames and specular glints.
    ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    skin = inside & (cr >= 130) & (cr <= 180) & (cb >= 70) & (cb <= 135) & (y > 30) & (y < 245)
    sel = skin if skin.sum() >= max(20, 0.25 * n_inside) else inside
    bgr = crop[sel].astype(np.float64).mean(axis=0)
    return bgr[::-1]  # -> RGB


class FaceTracker:
    """Per-frame subject tracking and measurement. Use as a context manager."""

    DETECT_EVERY = 3  # run the full-frame face detector every N frames while tracking
    SWITCH_FRAMES = 4  # detections (= 12 frames) a clearly better face must win before switching
    LOST_FRAMES = 5  # detections (= 15 frames) the subject may be missing before another is accepted

    def __init__(self, blinks: bool = True, detect_width: int = 640, patches: bool = False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (FaceLandmarker, FaceLandmarkerOptions,
                                                   RunningMode)

        self._mp = mp
        self.blinks = blinks
        self.patches = patches  # also measure the pulse-map patches (vhr.pulsemap)
        self.detect_width = detect_width
        lm_path, yunet_path = ensure_models()
        opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(lm_path)),
            # VIDEO mode on a face-centred crop: the face stays put inside the crop, so the
            # landmarker can track it and skip its internal detector on most frames.
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4,
            output_face_blendshapes=blinks,
            output_facial_transformation_matrixes=True,
        )
        self._lm = FaceLandmarker.create_from_options(opts)
        self._yunet = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.6, 0.3, 50)
        self._det_size: tuple[int, int] | None = None
        self._prev_bbox: np.ndarray | None = None
        self._challenge = 0
        self._missing = 0
        self._px_s: np.ndarray | None = None
        self._frame_i = 0
        self._last_ts = -1
        self._ts_offset = 0
        self._rebase = False

    def reset(self) -> None:
        """Forget the tracked subject and smoothing, e.g. after a jump in a video. Timestamps
        may start over (even go backwards): they are re-based to stay increasing."""
        self._prev_bbox = self._px_s = None
        self._challenge = self._missing = self._frame_i = 0
        self._rebase = True

    def close(self) -> None:
        self._lm.close()

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ detection
    def detect_faces(self, small_bgr: np.ndarray) -> np.ndarray:
        """All faces as normalized (x0, y0, x1, y1) boxes, shape (K, 4)."""
        h, w = small_bgr.shape[:2]
        if self._det_size != (w, h):
            self._yunet.setInputSize((w, h))
            self._det_size = (w, h)
        _, faces = self._yunet.detect(small_bgr)
        if faces is None or len(faces) == 0:
            return np.zeros((0, 4))
        x, y, bw, bh = faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 3]
        return np.clip(np.stack([x / w, y / h, (x + bw) / w, (y + bh) / h], 1), 0, 1)

    def select_subject(self, boxes: np.ndarray) -> np.ndarray | None:
        """Pick the subject among detected faces.

        score = area * centrality (speakers are usually framed large and central).
        Hysteresis: keep following the current face (matched by IoU) and only switch when
        another face scores 1.25x higher for SWITCH_FRAMES consecutive frames. If the
        subject is briefly missing, report no face instead of jumping to a bystander.
        """
        if len(boxes) == 0:
            self._missing += 1
            if self._missing > self.LOST_FRAMES:
                self._prev_bbox = None
            return None
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
        score = area * (1.0 - 0.8 * np.abs(cx - 0.5))
        best = int(np.argmax(score))
        cur = None
        if self._prev_bbox is not None:
            ious = np.array([_iou(b, self._prev_bbox) for b in boxes])
            if ious.max() > 0.3:
                cur = int(np.argmax(ious))
        if cur is None and self._prev_bbox is not None and self._missing < self.LOST_FRAMES:
            self._missing += 1
            return None
        self._missing = 0
        if cur is None:
            chosen, self._challenge = best, 0
        elif best != cur and score[best] > 1.25 * score[cur]:
            self._challenge += 1
            chosen = best if self._challenge >= self.SWITCH_FRAMES else cur
            if chosen == best:
                self._challenge = 0
        else:
            chosen, self._challenge = cur, 0
        self._prev_bbox = boxes[chosen]
        return boxes[chosen]

    def _smooth_landmarks(self, px: np.ndarray) -> np.ndarray:
        """Adaptive exponential smoothing: strong when the head is still (removes landmark
        jitter that would make ROI edges flicker), light during real movement."""
        prev = self._px_s
        face_w = max(np.linalg.norm(px[FACE_RIGHT] - px[FACE_LEFT]), 1.0)
        if prev is None or prev.shape != px.shape:
            self._px_s = px
            return px
        disp = np.median(np.linalg.norm(px - prev, axis=1)) / face_w
        if disp > 0.25:  # subject switch or camera cut: restart
            self._px_s = px
            return px
        alpha = float(np.clip(disp / 0.03, 0.25, 1.0))
        self._px_s = alpha * px + (1 - alpha) * prev
        return self._px_s

    # ------------------------------------------------------------------ main entry
    def process(self, frame_bgr: np.ndarray, small_bgr: np.ndarray | None = None,
                timestamp_ms: int = 0) -> FrameMeasure | None:
        """Analyze one frame. `small_bgr` is the downscaled copy used for face detection
        (default: `frame_bgr` resized to `detect_width`); landmarks and skin colour use the
        full-resolution `frame_bgr`. None if no subject."""
        detect = self._frame_i % self.DETECT_EVERY == 0 or self._prev_bbox is None
        self._frame_i += 1
        if detect:
            if small_bgr is None:
                from .video import resize_to_width
                small_bgr = resize_to_width(frame_bgr, self.detect_width)[0]
            box = self.select_subject(self.detect_faces(small_bgr))
        else:
            box = self._prev_bbox  # subject moves little between detector runs
        if box is None:
            self._px_s = None
            return None
        if self._rebase:
            self._ts_offset = self._last_ts + 1000 - int(timestamp_ms)  # a 1 s gap
            self._rebase = False
        ts = max(int(timestamp_ms) + self._ts_offset, self._last_ts + 1)  # strictly increasing
        self._last_ts = ts
        H, W = frame_bgr.shape[:2]
        bx0, by0, bx1, by1 = box * (W, H, W, H)
        side = CROP_SCALE * max(bx1 - bx0, by1 - by0)
        cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
        x1, y1 = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        crop = frame_bgr[y0:y1, x0:x1]
        scale = CROP_SIZE / (x1 - x0)
        crop = cv2.resize(crop, (CROP_SIZE, max(int(round((y1 - y0) * scale)), 16)),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        res = self._lm.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.face_landmarks:
            return None

        lc = np.array([(p.x, p.y) for p in res.face_landmarks[0]], dtype=np.float64)
        px = lc * (x1 - x0, y1 - y0) + (x0, y0)  # full-frame pixel coordinates
        px = self._smooth_landmarks(px)
        pts = px / (W, H)
        bbox = np.clip([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], 0, 1)

        means = np.stack([_skin_mean(frame_bgr, px[idx]) for idx in ROIS.values()])
        polys = np.concatenate([pts[idx] for idx in ROIS.values()])

        blink = math.nan
        expr = None
        if self.blinks and res.face_blendshapes:
            scores = {c.category_name: c.score for c in res.face_blendshapes[0]}
            blink = 0.5 * (scores.get("eyeBlinkLeft", 0.0) + scores.get("eyeBlinkRight", 0.0))
            expr = expression_vector(scores)

        face_w = max(np.linalg.norm(px[FACE_RIGHT] - px[FACE_LEFT]), 1.0)
        nose = px[NOSE_TIP] / face_w
        yaw = pitch = roll = math.nan
        if res.facial_transformation_matrixes:
            yaw, pitch, roll = _euler_from_matrix(np.asarray(res.facial_transformation_matrixes[0]))
        pose = np.array([nose[0], nose[1], yaw, pitch, roll])

        patch_rgb = None
        if self.patches:
            from .pulsemap import patch_means
            patch_rgb = patch_means(frame_bgr, pts)

        return FrameMeasure(rgb=means, bbox=bbox, polys=polys, blink=blink, pose=pose,
                            landmarks=pts, expr=expr, patch_rgb=patch_rgb)
