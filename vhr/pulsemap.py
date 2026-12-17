"""Pulse map (desktop app only): where on the face the pulse is detected.

A fixed grid of small square patches is laid over the face in face coordinates: the centre is
halfway between the top of the forehead (landmark 10) and the chin (152), one axis runs across
the face (234 -> 454), the other down it (10 -> 152). The grid follows head motion and scale, so
a patch index always means the same spot on the face.

Per frame each patch gives its mean RGB (`patch_means`, from one integral image). Once per
second `patch_snr` extracts every patch's pulse with the session's rPPG method and scores it
at the **fused heart rate** the app reports: "strong" means "this skin pulses at the shown
heart rate", not just "something periodic". `draw_heatmap` / `face_picture` turn the scores
into a colour overlay (blue = little pulse, red = clear pulse).

Typical blue areas: hair over the forehead, beard, shadow, glare, the face edge (background
mixed in) and anything that moves (mouth while talking).
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .face import FACE_LEFT, FACE_OVAL, FACE_RIGHT, NON_SKIN, skin_mask

TOP, CHIN = 10, 152
GRID_COLS, GRID_ROWS = 9, 11
PATCH_FRAC = 0.1  # patch side as a fraction of the face width
MIN_VALID = 0.8  # share of the scored window a patch must be measured in
SNR_LO, SNR_HI = -7.0, 3.0  # dB at the ends of the colour scale (noise-only patches: about -5)

_U = np.linspace(-1, 1, GRID_COLS + 2)[1:-1]  # patch centres inside [-1, 1], edges excluded
_V = np.linspace(-1, 1, GRID_ROWS + 2)[1:-1]
GRID_UV = np.array([(u, v) for v in _V for u in _U])  # (P, 2), row-major from the forehead
N_PATCHES = len(GRID_UV)


def _frame(px: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Face frame in pixels: centre, half-width axis, half-height axis."""
    c = 0.5 * (px[TOP] + px[CHIN])
    ax = 0.5 * (px[FACE_RIGHT] - px[FACE_LEFT])
    ay = 0.5 * (px[CHIN] - px[TOP])
    return c, ax, ay


def patch_centres(landmarks: np.ndarray) -> np.ndarray:
    """(P, 2) patch centres in the landmarks' coordinates (normalized or pixels)."""
    c, ax, ay = _frame(np.asarray(landmarks, dtype=np.float64))
    return c + GRID_UV[:, :1] * ax + GRID_UV[:, 1:] * ay


def skin_patches(px: np.ndarray, centres: np.ndarray, side: float) -> np.ndarray:
    """(P,) True where a patch centre lies on facial skin: inside the face oval and clear of
    the eyes, eyebrows and lips (the regions of `face.skin_mask`)."""
    oval = px[FACE_OVAL].astype(np.float32)
    hulls = [cv2.convexHull(px[idx].astype(np.float32)) for idx in NON_SKIN.values()]
    ok = np.zeros(len(centres), bool)
    for i, (x, y) in enumerate(centres):
        pt = (float(x), float(y))
        if cv2.pointPolygonTest(oval, pt, True) <= 0:
            continue
        ok[i] = all(cv2.pointPolygonTest(h, pt, True) < -0.4 * side for h in hulls)
    return ok


def patch_means(frame_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """(P, 3) mean RGB of each patch (NaN off skin or outside the frame)."""
    h, w = frame_bgr.shape[:2]
    px = np.asarray(landmarks, dtype=np.float64) * (w, h)
    face_w = max(float(np.linalg.norm(px[FACE_RIGHT] - px[FACE_LEFT])), 1.0)
    side = max(face_w * PATCH_FRAC, 2.0)
    cen = patch_centres(px)
    out = np.full((N_PATCHES, 3), np.nan)
    ok = skin_patches(px, cen, side)
    if not ok.any():
        return out
    half = side / 2
    x0 = np.clip(np.round(cen[:, 0] - half), 0, w).astype(int)
    x1 = np.clip(np.round(cen[:, 0] + half), 0, w).astype(int)
    y0 = np.clip(np.round(cen[:, 1] - half), 0, h).astype(int)
    y1 = np.clip(np.round(cen[:, 1] + half), 0, h).astype(int)
    ok &= ((x1 - x0) * (y1 - y0)) >= 4
    if not ok.any():
        return out
    # integral image over the region the patches cover only
    bx0, by0 = int(x0[ok].min()), int(y0[ok].min())
    bx1, by1 = int(x1[ok].max()), int(y1[ok].max())
    ii = cv2.integral(frame_bgr[by0:by1, bx0:bx1])  # (H+1, W+1, 3) float64 / int32
    ii = ii.astype(np.float64)
    a, b, c_, d = y0[ok] - by0, y1[ok] - by0, x0[ok] - bx0, x1[ok] - bx0
    s = ii[b, d] - ii[a, d] - ii[b, c_] + ii[a, c_]
    area = ((b - a) * (d - c_))[:, None]
    out[ok] = (s / area)[:, ::-1]  # BGR -> RGB
    return out


class PatchHistory:
    """Ring buffer of (t, patch RGB) for the last `keep_s` seconds. (A whole-session store
    like `live._Samples` would grow by ~200 MB/h with ~100 patches.)"""

    def __init__(self, keep_s: float):
        self.keep_s = keep_s
        self._buf: deque[tuple[float, np.ndarray]] = deque()

    def add(self, t: float, rgb: np.ndarray) -> None:
        self._buf.append((t, rgb))
        while self._buf and self._buf[0][0] < t - self.keep_s:
            self._buf.popleft()

    def __len__(self) -> int:
        return len(self._buf)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """(N,) times and (N, P, 3) RGB."""
        if not self._buf:
            return np.zeros(0), np.zeros((0, N_PATCHES, 3))
        return (np.array([t for t, _ in self._buf]), np.stack([x for _, x in self._buf]))


def _resample(ts: np.ndarray, x: np.ndarray, grid: np.ndarray, max_gap: float) -> np.ndarray:
    """Linear interpolation of (N, ...) samples at `ts` onto `grid`, for all columns at once
    (they share the sample times). A grid point is NaN where either neighbouring sample is
    NaN or the neighbours are more than `max_gap` apart (stricter than `live.resample`,
    which bridges single missing samples, and much faster for ~300 columns)."""
    j = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
    t_l, t_r = ts[j - 1], ts[j]
    dt = t_r - t_l
    w = np.clip((grid - t_l) / np.where(dt > 0, dt, 1.0), 0.0, 1.0)
    ok = (dt <= max_gap) & (grid >= ts[0] - 1e-6) & (grid <= ts[-1] + 1e-6)
    shape = (-1,) + (1,) * (x.ndim - 1)
    out = x[j - 1] * (1 - w).reshape(shape) + x[j] * w.reshape(shape)
    out[~ok] = np.nan
    return out


def _fill_gaps(x: np.ndarray) -> np.ndarray:
    """`rppg.fill_gaps` for every column of (n, C) at once: NaNs linearly interpolated,
    leading/trailing NaNs take the nearest valid value. Columns must have a valid sample."""
    n = len(x)
    ok = np.isfinite(x)
    if ok.all():
        return x
    idx = np.arange(n)[:, None]
    prev = np.maximum.accumulate(np.where(ok, idx, -1), axis=0)
    nxt = np.minimum.accumulate(np.where(ok, idx, n)[::-1], axis=0)[::-1]
    prev = np.where(prev < 0, nxt, prev)  # before the first valid sample
    nxt = np.where(nxt >= n, prev, nxt)  # after the last one
    cols = np.arange(x.shape[1])
    xp, xn = x[prev, cols], x[nxt, cols]
    span = (nxt - prev).astype(float)
    w = np.where(span > 0, (idx - prev) / np.where(span > 0, span, 1.0), 0.0)
    return np.where(ok, x, xp + w * (xn - xp))


def _window_sums(x: np.ndarray, l: int) -> np.ndarray:
    """Sums of `l` consecutive rows: (n, ...) -> (n - l + 1, ...)."""
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    return c[l:] - c[:-l]


def batch_pulse(rgb: np.ndarray, fps: float, method: str, win_s: float = 1.6) -> np.ndarray:
    """`rppg.pos` / `rppg.chrom` / `rppg.green` for many signals at once: (n, P, 3) gap-free
    RGB -> (n, P) raw pulse (before the band-pass), equal to calling the rppg function per
    column. POS and CHROM: inside each window the pulse is a linear map a_w of the RGB
    samples (fixed by the window's mean and covariance), so the overlap-add is
    h(t) = sum over windows w containing t of a_w / sd_w . (C(t) - mean_w), computed from
    moving sums without the per-window loop."""
    from . import rppg

    eps = rppg.EPS
    n, P, _ = rgb.shape
    if method == "green" or n < 2:
        return np.stack([rppg.METHOD_FNS[method](rgb[:, k], fps) for k in range(P)], 1)
    w_s = win_s if method == "pos" else max(win_s, 1.6)
    l = min(max(int(round(w_s * fps)), 2), n)
    # channel-first (3, n, P); coefficient vectors are triples of (nw, P) arrays
    c = np.moveaxis(rgb, 2, 0)
    off = c.mean(axis=1, keepdims=True)
    c0 = c - off  # centred: keeps the moving covariance numerically exact
    mu0 = _window_sums(np.moveaxis(c0, 0, 1), l).transpose(1, 0, 2) / l  # (3, nw, P)
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    prods = np.stack([c0[i] * c0[j] for i, j in pairs], 1)  # (n, 6, P)
    m2 = _window_sums(prods, l) / l  # (nw, 6, P)
    cov = {(i, j): m2[:, q] - mu0[i] * mu0[j] for q, (i, j) in enumerate(pairs)}  # population
    mu = mu0 + off

    def sd(a):  # std of a . C over each window: sqrt(a' Cov a)
        q = sum(a[i] * a[i] * cov[i, i] for i in range(3))
        q = q + 2 * sum(a[i] * a[j] * cov[i, j] for i, j in pairs[3:])
        return np.sqrt(np.maximum(q, 0.0))

    zero = np.zeros(mu.shape[1:])
    if method == "pos":
        d = 1.0 / np.maximum(mu, eps)
        s1 = (zero, d[1], -d[2])  # G - B
        s2 = (-2 * d[0], d[1], d[2])  # -2R + G + B
        alpha = sd(s1) / np.maximum(sd(s2), eps)
        a = tuple(u + alpha * v for u, v in zip(s1, s2))
        ok = True
    elif method == "chrom":
        ok = np.all(mu > eps, axis=0)
        d = 1.0 / np.where(mu > eps, mu, 1.0)
        x = (3 * d[0], -2 * d[1], zero)
        y = (1.5 * d[0], d[1], -1.5 * d[2])
        alpha = sd(x) / np.maximum(sd(y), eps)
        a = tuple(u - alpha * v for u, v in zip(x, y))
    else:
        raise ValueError(f"unknown method {method!r}")
    s = sd(a)
    keep = (s > eps) & ok
    inv = np.where(keep, 1.0 / np.maximum(s, eps), 0.0)
    bk = np.stack([ai * inv for ai in a])  # (3, nw, P) = a_w / sd_w
    k = (bk * mu).sum(axis=0)  # (nw, P)
    # h(t) = C(t) . sum_{w in [t-l+1, t]} b_w - sum_{w in [t-l+1, t]} k_w (w within 0..nw-1)
    nw = bk.shape[1]
    cb = np.concatenate([np.zeros((3, 1, P)), np.cumsum(bk, axis=1)], axis=1)
    ck = np.concatenate([np.zeros((1, P)), np.cumsum(k, axis=0)])
    t = np.arange(n)
    hi_ = np.minimum(t, nw - 1) + 1
    lo_ = np.maximum(t - l + 1, 0)
    return (c * (cb[:, hi_] - cb[:, lo_])).sum(axis=0) - (ck[hi_] - ck[lo_])


def patch_snr(ts: np.ndarray, rgb: np.ndarray, f0_hz: float, method: str, lo: float, hi: float,
              window_s: float, margin_s: float = 2.0) -> np.ndarray:
    """(P,) SNR in dB of each patch's pulse at the heart rate `f0_hz` (de Haan SNR, as
    `rppg.snr_db`) over the last `window_s` seconds; NaN where under MIN_VALID of that window
    is measured. `margin_s` of extra history keeps the band-pass edge out of the window."""
    from scipy import signal

    from . import rppg
    from .live import LIVE_FS, MAX_GAP_S

    out = np.full(rgb.shape[1] if rgb.ndim == 3 else N_PATCHES, np.nan)
    if len(ts) < 2 or not np.isfinite(f0_hz):
        return out
    t1 = float(ts[-1])
    span = min(window_s + margin_s, t1 - float(ts[0]))
    n = int(np.floor(span * LIVE_FS)) + 1
    W = min(int(round(window_s * LIVE_FS)), n)
    if W < 2 * LIVE_FS:
        return out
    grid = t1 - (n - 1 - np.arange(n)) / LIVE_FS
    g = _resample(ts, rgb, grid, MAX_GAP_S)  # (n, P, 3)
    valid = np.all(np.isfinite(g), axis=2)  # (n, P)
    use = np.flatnonzero(valid[-W:].mean(axis=0) >= MIN_VALID)
    if not len(use):
        return out
    # == rppg.extract_pulse per patch (gap fill, method, band-pass), batched for speed
    filled = _fill_gaps(g[:, use].reshape(n, -1)).reshape(n, len(use), 3)
    pulses = rppg.bandpass(batch_pulse(filled, LIVE_FS, method), LIVE_FS, lo, hi)
    x = pulses[-W:]
    # == rppg.spectrum per column (Hann periodogram, nfft 4096 for these window lengths)
    nfft = max(4096, 1 << int(np.ceil(np.log2(max(W, 2)))))
    f, p = signal.periodogram(x - x.mean(axis=0), fs=LIVE_FS, window="hann", nfft=nfft,
                              detrend=False, axis=0)
    # == rppg.snr_db, vectorized: the masks depend on f0 only
    tol = 0.1
    band = (f >= lo) & (f <= max(hi, 2 * f0_hz + 2 * tol))
    sig = band & ((np.abs(f - f0_hz) <= tol) | (np.abs(f - 2 * f0_hz) <= 2 * tol))
    noise = band & ~sig
    ps, pn = p[sig].sum(axis=0), p[noise].sum(axis=0)
    good = (ps > 0) & (pn > 0)
    out[use] = np.where(good, 10 * np.log10(np.where(good, ps, 1) / np.where(good, pn, 1)),
                        -20.0)
    return out


# --------------------------------------------------------------------------- drawing
def _colours(snr: np.ndarray) -> np.ndarray:
    """SNR (dB) -> 0..1 position on the colour scale."""
    return np.clip((snr - SNR_LO) / (SNR_HI - SNR_LO), 0.0, 1.0)


def _turbo(v01: np.ndarray) -> np.ndarray:
    """0..1 array (H, W) -> BGR uint8 (H, W, 3) on the TURBO colour map."""
    return cv2.applyColorMap(np.round(v01 * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def draw_heatmap(img: np.ndarray, landmarks: np.ndarray, snr: np.ndarray, alpha: float = 0.55,
                 mirror: bool = False) -> np.ndarray:
    """Blend the pulse map onto `img` (BGR, in place, returned). `landmarks` are normalized
    to `img`'s frame before any mirroring; `mirror=True` when `img` is shown mirrored.
    Patches with NaN SNR are left uncoloured."""
    h, w = img.shape[:2]
    lm = np.asarray(landmarks, dtype=np.float64)
    if mirror:
        lm = lm.copy()
        lm[:, 0] = 1 - lm[:, 0]
    px = lm * (w, h)
    snr = np.asarray(snr, dtype=np.float64)
    fin = np.isfinite(snr)
    if not fin.any():
        return img
    oval = px[FACE_OVAL]
    face_w = max(float(np.linalg.norm(px[FACE_RIGHT] - px[FACE_LEFT])), 1.0)
    x0, y0 = np.floor(oval.min(axis=0) - 0.05 * face_w).astype(int)
    x1, y1 = np.ceil(oval.max(axis=0) + 0.05 * face_w).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return img
    # Splat the patch values as Gaussians on a low-res canvas over the face box.
    cw = 96
    s = cw / (x1 - x0)
    ch = max(int(round((y1 - y0) * s)), 2)
    val = np.zeros((ch, cw), np.float32)
    wt = np.zeros((ch, cw), np.float32)
    cen = (patch_centres(px)[fin] - (x0, y0)) * s
    ix = np.round(cen[:, 0]).astype(int)
    iy = np.round(cen[:, 1]).astype(int)
    inb = (ix >= 0) & (ix < cw) & (iy >= 0) & (iy < ch)
    np.add.at(val, (iy[inb], ix[inb]), _colours(snr[fin][inb]).astype(np.float32))
    np.add.at(wt, (iy[inb], ix[inb]), 1.0)
    sigma = max(0.6 * face_w * s / GRID_COLS, 0.8)
    val = cv2.GaussianBlur(val, (0, 0), sigma)
    wt = cv2.GaussianBlur(wt, (0, 0), sigma)
    peak = wt.max()
    if peak <= 0:
        return img
    v01 = np.clip(val / np.maximum(wt, 1e-6), 0, 1)
    cover = np.clip(wt / (0.35 * peak), 0, 1)  # fade out far from any measured patch
    # skin mask, colour and alpha on the canvas; one upscale; float32 blend
    crop_lm = (px - (x0, y0)) / (x1 - x0, y1 - y0)
    a = alpha * skin_mask(crop_lm, ch, cw) * cover
    size = (x1 - x0, y1 - y0)
    col = cv2.resize(_turbo(v01), size, interpolation=cv2.INTER_LINEAR)
    a = cv2.resize(a.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    roi = img[y0:y1, x0:x1]
    roi[:] = cv2.blendLinear(col, np.ascontiguousarray(roi), a, 1.0 - a)
    return img


def face_picture(img: np.ndarray, landmarks: np.ndarray, snr: np.ndarray, size: int = 220,
                 mirror: bool = False) -> np.ndarray:
    """Square face crop (BGR, size x size) with the pulse map and a colour legend."""
    h, w = img.shape[:2]
    px = np.asarray(landmarks, dtype=np.float64) * (w, h)
    oval = px[FACE_OVAL]
    cx, cy = 0.5 * (oval.min(axis=0) + oval.max(axis=0))
    half = 0.62 * float(np.max(oval.max(axis=0) - oval.min(axis=0)))
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    side = max(int(round(2 * half)), 8)
    # padded crop (black outside the frame)
    crop = np.zeros((side, side, 3), np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + side, w), min(y0 + side, h)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    legend_h = 18
    face_h = size - legend_h
    pic = cv2.resize(crop, (face_h, face_h),
                     interpolation=cv2.INTER_AREA if side > face_h else cv2.INTER_LINEAR)
    lm = (px - (x0, y0)) / side
    if mirror:
        pic = cv2.flip(pic, 1)
    draw_heatmap(pic, lm, snr, alpha=0.6, mirror=mirror)
    out = np.full((size, size, 3), (29, 26, 23), np.uint8)  # panel background #171a1d
    ox = (size - face_h) // 2
    out[:face_h, ox:ox + face_h] = pic
    # legend: "weak" [colour bar] "strong"
    font, fs, grey = cv2.FONT_HERSHEY_SIMPLEX, 0.36, (153, 144, 138)
    (tw_w, th), _ = cv2.getTextSize("weak", font, fs, 1)
    tw_s = cv2.getTextSize("strong", font, fs, 1)[0][0]
    by = face_h + (legend_h - 8) // 2
    bx0, bx1 = 4 + tw_w + 5, size - 4 - tw_s - 5
    if bx1 - bx0 >= 10:
        out[by:by + 8, bx0:bx1] = _turbo(np.tile(np.linspace(0, 1, bx1 - bx0), (8, 1)))
    ty = by + 4 + th // 2
    cv2.putText(out, "weak", (4, ty), font, fs, grey, 1, cv2.LINE_AA)
    cv2.putText(out, "strong", (size - 4 - tw_s, ty), font, fs, grey, 1, cv2.LINE_AA)
    return out
