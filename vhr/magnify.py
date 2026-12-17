"""Video magnification: Eulerian (Wu et al. 2012) and phase-based Riesz (Wadhwa et al. 2014).

Methods
-------
color   - Eulerian colour magnification: Gaussian-pyramid level + ideal temporal band-pass
          (MATLAB `amplify_spatial_Gdown_temporal_ideal`). Reveals the pulse in skin colour.
iir     - Eulerian linear motion magnification: Laplacian pyramid + difference of two
          first-order IIR low-passes (MATLAB `amplify_spatial_lpyr_temporal_iir`).
butter  - Same with first-order Butterworth low-passes (MATLAB
          `amplify_spatial_lpyr_temporal_butter`; reproduces its cut-off normalisation).
riesz   - Phase-based motion magnification with the Riesz pyramid (Wadhwa, Rubinstein,
          Durand, Freeman, ICCP 2014). Moves image structures by amplifying local phase
          instead of adding intensity, so it supports larger amplification with far less
          noise and fewer clipping artefacts than linear EVM.

The Eulerian code follows the authors' reference MATLAB implementation (EVM_Matlab 1.1)
step by step - YIQ colour space, binomial-5 pyramids, per-level spatial-wavelength
attenuation, chromatic attenuation - so the published results can be reproduced.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .config import OUTPUT_DIR, safe_name
from .video import FFmpegWriter, frame_range, iter_frames, probe, resize_to_width

ProgressCB = Callable[[float, str], None]

# MATLAB rgb2ntsc / ntsc2rgb (YIQ)
_RGB2YIQ = np.array([[0.299, 0.587, 0.114],
                     [0.596, -0.274, -0.322],
                     [0.211, -0.523, 0.312]], dtype=np.float32)
_YIQ2RGB = np.linalg.inv(_RGB2YIQ).astype(np.float32)


def rgb2yiq(rgb: np.ndarray) -> np.ndarray:
    return rgb @ _RGB2YIQ.T


def yiq2rgb(yiq: np.ndarray) -> np.ndarray:
    """MATLAB ntsc2rgb semantics: clip negatives, and scale pixels whose max exceeds 1
    down so they fit (keeps hue), then clip to [0, 1]."""
    rgb = np.maximum(yiq @ _YIQ2RGB.T, 0)
    mx = rgb.max(axis=-1, keepdims=True)
    rgb = np.where(mx > 1, rgb / np.maximum(mx, 1e-6), rgb)
    return np.clip(rgb, 0, 1)


# --------------------------------------------------------------------------- pyramids
def blur_dn(img: np.ndarray, levels: int) -> np.ndarray:
    """Binomial-5 blur + 2x downsample, `levels` times (MATLAB blurDn / cv2.pyrDown)."""
    for _ in range(levels):
        img = cv2.pyrDown(img)
    return img


def max_pyr_height(h: int, w: int, filt: int = 5) -> int:
    """MATLAB maxPyrHt(size(im), 5) as used by buildLpyr(..., 'auto'): number of times both
    dimensions can be halved while staying >= the filter size."""
    ht = 0
    while h >= filt and w >= filt:
        h //= 2
        w //= 2
        ht += 1
    return ht


def build_lpyr(img: np.ndarray, levels: int) -> list[np.ndarray]:
    """Laplacian pyramid, finest first; last entry is the low-pass residual."""
    pyr = []
    cur = img
    for _ in range(levels - 1):
        down = cv2.pyrDown(cur)
        up = cv2.pyrUp(down, dstsize=(cur.shape[1], cur.shape[0]))
        pyr.append(cur - up)
        cur = down
    pyr.append(cur)
    return pyr


def recon_lpyr(pyr: list[np.ndarray]) -> np.ndarray:
    cur = pyr[-1]
    for band in reversed(pyr[:-1]):
        cur = cv2.pyrUp(cur, dstsize=(band.shape[1], band.shape[0])) + band
    return cur


def level_gains(n_levels: int, h: int, w: int, alpha: float, lambda_c: float) -> list[float]:
    """Per-level amplification of the reference code (finest first).

    Bands whose representative spatial wavelength is below lambda_c get a reduced alpha
    (the linear approximation breaks down for fine detail); finest band and the
    low-pass residual are not amplified.
    """
    delta = lambda_c / 8 / (1 + alpha)
    lam = np.hypot(h, w) / 3  # wavelength assigned to the coarsest level
    gains = [0.0] * n_levels
    for l in range(n_levels - 1, -1, -1):  # coarsest -> finest
        cur = (lam / delta / 8 - 1) * 2  # exaggeration factor 2
        if l == n_levels - 1 or l == 0:
            gains[l] = 0.0
        else:
            gains[l] = alpha if cur > alpha else cur
        lam /= 2
    return gains


# --------------------------------------------------------------------------- I/O
def read_frames(path: str | Path, start: float | None = None, end: float | None = None,
                max_width: int | None = None,
                max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    """Read a clip into memory as RGB float32 [0, 1], downscaled to `max_width` while reading
    (resizing the uint8 frame first keeps peak memory at the output size)."""
    meta = probe(path)
    first, last = frame_range(meta, start, end)
    if max_frames:
        last = min(last, first + max_frames)
    frames = [cv2.cvtColor(resize_to_width(f, max_width)[0], cv2.COLOR_BGR2RGB)
              .astype(np.float32) / 255.0 for _, f in iter_frames(meta, first, last)]
    if not frames:
        raise RuntimeError(f"No frames read from {path}")
    return frames, meta.fps


def to_uint8(rgb01: np.ndarray) -> np.ndarray:
    return (np.clip(rgb01, 0, 1) * 255 + 0.5).astype(np.uint8)


def _tick(progress: ProgressCB | None, k: int, n: int, label: str,
          base: float = 0.0, span: float = 1.0) -> None:
    if progress and k % 10 == 0:
        progress(base + span * k / n, f"{label} {k}/{n}")


# --------------------------------------------------------------------------- methods
def gaussian_stack(frames: list[np.ndarray], level: int) -> np.ndarray:
    """YIQ frames blurred and downsampled `level` times, stacked (T, h', w', 3)."""
    return np.stack([blur_dn(rgb2yiq(f), level) for f in frames])


def bandpass_amplify(stack: np.ndarray, fps: float, alpha: float, fl: float, fh: float,
                     chrom_atten: float = 1.0) -> np.ndarray:
    """Ideal temporal band-pass of a Gaussian stack, amplified (MATLAB ideal_bandpassing)."""
    n = len(stack)
    freq = np.arange(n) / n * fps
    mask = (freq > fl) & (freq < fh)  # reference keeps positive frequencies only
    spec = np.fft.fft(stack, axis=0)
    spec[~mask] = 0
    filt = np.real(np.fft.ifft(spec, axis=0)).astype(np.float32)
    filt[..., 0] *= alpha
    filt[..., 1:] *= alpha * chrom_atten
    return filt


def magnify_color(frames: list[np.ndarray], fps: float, alpha: float, level: int,
                  fl: float, fh: float, chrom_atten: float = 1.0,
                  progress: ProgressCB | None = None) -> list[np.ndarray]:
    """Eulerian colour magnification (Gaussian level + ideal band-pass), MATLAB-exact."""
    h, w = frames[0].shape[:2]
    filt = bandpass_amplify(gaussian_stack(frames, level), fps, alpha, fl, fh, chrom_atten)
    out = []
    for k, f in enumerate(frames):
        up = cv2.resize(filt[k], (w, h), interpolation=cv2.INTER_CUBIC)
        out.append(yiq2rgb(rgb2yiq(f) + up))
        _tick(progress, k, len(frames), "Rendering")
    return out


def magnify_linear_motion(frames: list[np.ndarray], fps: float, alpha: float,
                          lambda_c: float, filter_type: str = "iir",
                          r1: float = 0.4, r2: float = 0.05,
                          fl: float = 0.4, fh: float = 3.0, chrom_atten: float = 0.1,
                          progress: ProgressCB | None = None) -> list[np.ndarray]:
    """Eulerian linear motion magnification with a Laplacian pyramid and a streaming
    temporal band-pass (difference of two first-order low-passes), MATLAB-exact."""
    h, w = frames[0].shape[:2]
    n_lev = max_pyr_height(h, w) + 1  # buildLpyr 'auto' height incl. residual
    gains = level_gains(n_lev, h, w, alpha, lambda_c)
    active = [l for l in range(n_lev) if gains[l] != 0]

    # Both variants are first-order low-passes y = b0*x + b1*x_prev - a1*y_prev.
    if filter_type == "iir":
        lows = [(r1, 0.0, r1 - 1), (r2, 0.0, r2 - 1)]
    elif filter_type == "butter":
        from scipy.signal import butter
        # The reference passes fc/fs (not fc/(fs/2)) to butter(); reproduced on purpose.
        lows = []
        for fc in (fh, fl):
            b, a = butter(1, fc / fps, "low")
            lows.append((b[0] / a[0], b[1] / a[0], a[1] / a[0]))
    else:
        raise ValueError(f"Unknown linear filter {filter_type!r}")
    (b0h, b1h, a1h), (b0l, b1l, a1l) = lows

    nch = 1 if chrom_atten == 0 else 3  # with chroma muted only luminance can change

    def pyramid(yiq):  # 2-D luminance plane when nch == 1 (cv2 drops singleton channels)
        return build_lpyr(np.ascontiguousarray(yiq[..., 0] if nch == 1 else yiq), n_lev)

    prev = pyramid(rgb2yiq(frames[0]))
    lp1 = {l: prev[l].copy() for l in active}
    lp2 = {l: prev[l].copy() for l in active}
    zeros = [np.zeros_like(b) for b in prev]
    out = [frames[0]]
    n = len(frames)
    for k in range(1, n):
        yiq = rgb2yiq(frames[k])
        pyr = pyramid(yiq)
        bands = list(zeros)
        for l in active:
            lp1[l] = b0h * pyr[l] + b1h * prev[l] - a1h * lp1[l]
            lp2[l] = b0l * pyr[l] + b1l * prev[l] - a1l * lp2[l]
            bands[l] = (lp1[l] - lp2[l]) * gains[l]
        prev = pyr
        delta = recon_lpyr(bands).reshape(h, w, nch)
        delta[..., 1:] *= chrom_atten
        yiq[..., :nch] += delta
        out.append(yiq2rgb(yiq))
        _tick(progress, k, n, "Magnifying")
    return out


class _Biquad:
    """Per-pixel streaming 2nd-order IIR section (direct form II transposed)."""

    def __init__(self, b: np.ndarray, a: np.ndarray, shape: tuple[int, ...]):
        self.b, self.a = b / a[0], a / a[0]
        self.z1 = np.zeros(shape, np.float32)
        self.z2 = np.zeros(shape, np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        b, a = self.b, self.a
        y = b[0] * x + self.z1
        self.z1 = b[1] * x - a[1] * y + self.z2
        self.z2 = b[2] * x - a[2] * y
        return y


def magnify_riesz(frames: list[np.ndarray], fps: float, alpha: float, fl: float, fh: float,
                  sigma: float = 2.0, noise_floor: float = 0.5,
                  progress: ProgressCB | None = None) -> list[np.ndarray]:
    """Phase-based motion magnification with the Riesz pyramid (Wadhwa et al. 2014).

    Per Laplacian level: Riesz transform -> quaternionic phase difference to the previous
    frame (accumulated, so no phase wrapping) -> temporal Butterworth band-pass ->
    amplitude-weighted spatial smoothing -> phase shift by alpha. Only luminance is
    processed; chrominance is passed through.

    noise_floor: amplification fades out where the local Riesz amplitude is below
    2 x noise_floor x (median amplitude of that level); 0 disables (pure paper version).
    """
    from scipy.signal import butter
    h, w = frames[0].shape[:2]
    n_lev = max(max_pyr_height(h, w) - 1, 2)
    b, a = butter(1, [fl / (fps / 2), min(fh / (fps / 2), 0.99)], "bandpass")  # 2nd order
    k_r1 = np.array([[0, 0, 0], [0.5, 0, -0.5], [0, 0, 0]], np.float32)  # Riesz approx
    k_r2 = k_r1.T.copy()

    def riesz(band):
        return (cv2.filter2D(band, -1, k_r1, borderType=cv2.BORDER_REFLECT),
                cv2.filter2D(band, -1, k_r2, borderType=cv2.BORDER_REFLECT))

    def luma_pyramid(f):
        yiq = rgb2yiq(f)
        return yiq, build_lpyr(np.ascontiguousarray(yiq[..., 0]), n_lev + 1)

    _, pyr0 = luma_pyramid(frames[0])
    prev = [(band, *riesz(band)) for band in pyr0[:-1]]
    phase = [np.zeros((2, *band.shape), np.float32) for band in pyr0[:-1]]  # cos/sin parts
    filters = [_Biquad(b, a, ph.shape) for ph in phase]
    ksize = int(2 * round(3 * sigma) + 1)
    out = [frames[0]]
    n = len(frames)
    for k in range(1, n):
        yiq, pyr = luma_pyramid(frames[k])
        new_bands = []
        for l, band in enumerate(pyr[:-1]):
            r1, r2 = riesz(band)
            i0, a1, a2 = prev[l]
            prev[l] = (band, r1, r2)
            # quaternion product q_cur * conj(q_prev)
            qr = band * i0 + r1 * a1 + r2 * a2
            qx = -band * a1 + i0 * r1
            qy = -band * a2 + i0 * r2
            qxy = np.sqrt(qx * qx + qy * qy) + 1e-9
            amp = np.sqrt(qr * qr + qxy * qxy) + 1e-9
            dphi = np.arccos(np.clip(qr / amp, -1, 1))
            phase[l][0] += dphi * qx / qxy
            phase[l][1] += dphi * qy / qxy
            fc, fs_ = filters[l](phase[l])
            # amplitude-weighted spatial smoothing of the filtered phase
            wgt = np.sqrt(amp)
            den = cv2.GaussianBlur(wgt, (ksize, ksize), sigma) + 1e-9
            fc = cv2.GaussianBlur(fc * wgt, (ksize, ksize), sigma) / den
            fs_ = cv2.GaussianBlur(fs_ * wgt, (ksize, ksize), sigma) / den
            if noise_floor > 0:
                # phase is meaningless where there is no structure (flat/dark areas): fade out
                # amplification where the local amplitude approaches the level's noise floor
                ref = noise_floor * float(np.median(den)) + 1e-9
                keep = np.clip((den - ref) / ref, 0, 1)
                fc, fs_ = fc * keep, fs_ * keep
            pc, ps = alpha * fc, alpha * fs_
            mag = np.sqrt(pc * pc + ps * ps) + 1e-9
            sinc = np.sin(mag) / mag
            new_bands.append(np.cos(mag) * band - (pc * sinc) * r1 - (ps * sinc) * r2)
        new_bands.append(pyr[-1])
        yiq[..., 0] = recon_lpyr(new_bands)
        out.append(yiq2rgb(yiq))
        _tick(progress, k, n, "Magnifying")
    return out


# --------------------------------------------------------------------------- presets
@dataclass
class MagnifyParams:
    method: str = "color"  # color | iir | butter | riesz
    alpha: float = 50.0
    level: int = 4  # color: Gaussian pyramid level
    lambda_c: float = 16.0  # iir/butter: cut-off spatial wavelength
    fl: float = 50 / 60  # Hz
    fh: float = 60 / 60  # Hz
    r1: float = 0.4  # iir
    r2: float = 0.05  # iir
    chrom_atten: float = 1.0
    sigma: float = 2.0  # riesz phase smoothing
    noise_floor: float = 0.5  # riesz: suppress phase noise in flat/dark regions (0 = off)
    auto_band: bool = False  # set fl/fh = (heart rate estimated by rPPG) +- band_half_width
    band_half_width: float = 0.1  # Hz
    drop_last: int = 0  # the reference code processes len-10 frames (matters for 'color')
    note: str = ""

    def describe(self) -> str:
        band = (f"r1={self.r1:g} r2={self.r2:g}" if self.method == "iir"
                else "auto (rPPG)" if self.auto_band else f"{self.fl:.3g}-{self.fh:.3g} Hz")
        return f"{self.method}, alpha {self.alpha:g}, {band}. {self.note}"


# Parameters from the authors' reproduceResults.m (EVM_Matlab 1.1) plus phase-based variants.
PRESETS: dict[str, MagnifyParams] = {
    "face": MagnifyParams("color", 50, 4, fl=50 / 60, fh=60 / 60, chrom_atten=1, drop_last=10,
                          note="Pulse colour on face.mp4 (paper Fig. 1)"),
    "face2-color": MagnifyParams("color", 50, 6, fl=50 / 60, fh=60 / 60, chrom_atten=1, drop_last=10,
                                 note="Pulse colour on face2.mp4"),
    "face2-motion": MagnifyParams("butter", 20, lambda_c=80, fl=0.5, fh=10, chrom_atten=0, drop_last=10,
                                  note="Head motion from heartbeat on face2.mp4"),
    "wrist": MagnifyParams("iir", 10, lambda_c=16, r1=0.4, r2=0.05, chrom_atten=0.1, drop_last=10,
                           note="Radial artery pulse on wrist.mp4"),
    "baby": MagnifyParams("iir", 10, lambda_c=16, r1=0.4, r2=0.05, chrom_atten=0.1, drop_last=10,
                          note="Breathing of sleeping baby (baby.mp4)"),
    "baby2": MagnifyParams("color", 150, 6, fl=140 / 60, fh=160 / 60, chrom_atten=1, drop_last=10,
                           note="Infant pulse colour (baby2.mp4)"),
    "wrist-riesz": MagnifyParams("riesz", 30, fl=0.8, fh=2.0, sigma=2,
                                 note="Phase-based wrist pulse: larger motion, less noise"),
    "face2-riesz": MagnifyParams("riesz", 20, fl=0.8, fh=2.0, sigma=2,
                                 note="Phase-based head motion from heartbeat"),
    "pulse-color": MagnifyParams("color", 50, 4, fl=0.8, fh=2.0, chrom_atten=1,
                                 note="Generic pulse colour, static subject (48-120 BPM)"),
    "pulse-auto": MagnifyParams("color", 50, 4, fl=0.8, fh=2.0, chrom_atten=1, auto_band=True,
                                note="Pulse colour, band = rPPG heart rate +-0.1 Hz; "
                                     "use with --stabilize for moving/talking people"),
}


@dataclass
class MagnifyResult:
    path: Path
    params: MagnifyParams  # effective parameters (band filled in when auto_band)
    estimated_bpm: float | None = None

    def describe(self) -> str:
        p = self.params
        text = f"{p.method}, alpha {p.alpha:g}, band {p.fl:.3g}-{p.fh:.3g} Hz -> {self.path}"
        if self.estimated_bpm is not None:
            text = f"Estimated heart rate {self.estimated_bpm:g} BPM. " + text
        return text


def resolve_source(url: str | None = None, file: str | None = None,
                   progress: ProgressCB | None = None) -> str:
    """Local path of the input: downloads (cached) when a URL is given."""
    if bool(url) == bool(file):
        raise ValueError("Provide exactly one input: a URL or a local file.")
    if url:
        from .downloader import download
        return str(download(url, progress_cb=progress))
    if not Path(file).exists():
        raise FileNotFoundError(f"File not found: {file}")
    return str(file)


def default_out_path(src: str | Path, tag: str, timestamp: bool = False) -> Path:
    stamp = f"_{datetime.now():%Y%m%d-%H%M%S}" if timestamp else ""
    return OUTPUT_DIR / "magnify" / f"{safe_name(Path(src).stem)}_{safe_name(tag)}{stamp}.mp4"


# Landmarks that move rigidly with the skull (eye corners, nose bridge/tip, forehead, temples)
RIGID_POINTS = [33, 133, 362, 263, 168, 6, 197, 195, 1, 10, 151, 109, 338, 234, 454]


def track_landmarks(frames: list[np.ndarray], fps: float,
                    progress: ProgressCB | None = None) -> list[np.ndarray | None]:
    """Normalized (478, 2) landmarks per frame; the last ones are held while the face is
    briefly lost, None after 0.5 s without a face."""
    from .face import FaceTracker

    out, last, miss = [], None, 0
    with FaceTracker(blinks=False) as tr:
        for k, f in enumerate(frames):
            m = tr.process(cv2.cvtColor(to_uint8(f), cv2.COLOR_RGB2BGR),
                           timestamp_ms=int(k * 1000 / fps))
            if m is not None:
                last, miss = m.landmarks, 0
            else:
                miss += 1
                if miss > int(fps / 2):
                    last = None
            out.append(last)
            _tick(progress, k, len(frames), "Tracking face")
    return out


def magnify_color_stabilized(frames: list[np.ndarray], fps: float, p: MagnifyParams,
                             landmarks: list[np.ndarray | None], crop_width: int = 256,
                             progress: ProgressCB | None = None) -> list[np.ndarray]:
    """Face-stabilised colour magnification for moving / talking subjects.

    Every frame is aligned to the median face pose with a similarity transform estimated
    from rigid landmarks; colour EVM runs on the aligned face crops (where a skin pixel stays
    the same skin pixel), and the amplified colour change is warped back and applied only on
    facial skin. Frames without a face are left unchanged.
    """
    from .face import skin_mask

    h, w = frames[0].shape[:2]
    if all(lm is None for lm in landmarks):
        raise RuntimeError("No face found for stabilised magnification.")
    ref = np.median(np.stack([lm for lm in landmarks if lm is not None]), axis=0) * (w, h)
    x0, y0 = ref.min(axis=0)
    x1, y1 = ref.max(axis=0)
    side = 1.3 * max(x1 - x0, y1 - y0)
    ox, oy = (x0 + x1 - side) / 2, (y0 + y1 - side) / 2  # crop origin in frame pixels
    scale = crop_width / side
    size = crop_width
    ref_crop = (ref - (ox, oy)) * scale
    mask_crop = skin_mask(ref_crop / size, size, size)[..., None]
    fallback = np.array([[scale, 0, -ox * scale], [0, scale, -oy * scale]])
    level = max(1, min(p.level, max_pyr_height(size, size) - 1))

    # align, keeping only the small Gaussian level of each crop
    small, mats, last_m = [], [], fallback
    for k, (f, lm) in enumerate(zip(frames, landmarks)):
        m = None
        if lm is not None:
            m, _ = cv2.estimateAffinePartial2D((lm * (w, h))[RIGID_POINTS].astype(np.float32),
                                               ref_crop[RIGID_POINTS].astype(np.float32))
            m = m if m is not None else last_m
            last_m = m
        mats.append(m)
        crop = cv2.warpAffine(f, m if m is not None else last_m, (size, size),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        small.append(blur_dn(rgb2yiq(crop), level))
        _tick(progress, k, len(frames), "Aligning face", 0.0, 0.5)
    filt = bandpass_amplify(np.stack(small), fps, p.alpha, p.fl, p.fh, p.chrom_atten)

    out = []
    for k, (f, m) in enumerate(zip(frames, mats)):
        if m is None:
            out.append(f)
            continue
        d = cv2.resize(filt[k], (size, size), interpolation=cv2.INTER_CUBIC) * mask_crop
        d_full = cv2.warpAffine(d, cv2.invertAffineTransform(m), (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out.append(yiq2rgb(rgb2yiq(f) + d_full))
        _tick(progress, k, len(frames), "Rendering", 0.5, 0.5)
    return out


def estimate_pulse_hz(frames: list[np.ndarray], fps: float,
                      landmarks: list[np.ndarray | None], lo: float = 0.7,
                      hi: float = 3.0) -> float:
    """Dominant pulse frequency of the clip: POS on the mean facial-skin colour."""
    from . import rppg
    from .face import skin_mask

    h, w = frames[0].shape[:2]
    rgb = np.full((len(frames), 3), np.nan)
    for k, (f, lm) in enumerate(zip(frames, landmarks)):
        if lm is not None:
            m = skin_mask(lm, h, w, feather=0) > 0.5
            if m.any():
                rgb[k] = f[m].mean(axis=0)
    pulse = rppg.extract_pulse(rgb, fps, "pos", lo, hi)
    f, pw = rppg.spectrum(pulse, fps)
    band = (f >= lo) & (f <= hi)
    return float(f[band][np.argmax(pw[band])])


def magnify(frames: list[np.ndarray], fps: float, p: MagnifyParams,
            landmarks: list[np.ndarray | None] | None = None, stabilize: bool = False,
            progress: ProgressCB | None = None) -> list[np.ndarray]:
    """Magnified frames for `p` (pure: no I/O). `stabilize` needs `landmarks` and the
    colour method."""
    if stabilize:
        if p.method != "color":
            raise ValueError("Stabilisation is only for colour magnification (it would remove "
                             "the motion that motion magnification is meant to show).")
        return magnify_color_stabilized(frames, fps, p, landmarks, progress=progress)
    if p.method == "color":
        return magnify_color(frames, fps, p.alpha, p.level, p.fl, p.fh, p.chrom_atten, progress)
    if p.method in ("iir", "butter"):
        return magnify_linear_motion(frames, fps, p.alpha, p.lambda_c, p.method, p.r1, p.r2,
                                     p.fl, p.fh, p.chrom_atten, progress)
    if p.method == "riesz":
        return magnify_riesz(frames, fps, p.alpha, p.fl, p.fh, p.sigma, p.noise_floor, progress)
    raise ValueError(f"Unknown method {p.method!r}")


def run_magnify(path: str | Path, params: MagnifyParams, out_path: str | Path,
                start: float | None = None, end: float | None = None,
                side_by_side: bool = False, max_width: int | None = None,
                face_mask: bool = False, stabilize: bool = False,
                progress: ProgressCB | None = None) -> MagnifyResult:
    """Magnify a clip and write an mp4 (optionally original | magnified side by side).

    face_mask: apply the magnification only on facial skin (face oval minus eyes, brows and
    lips). Makes pulse-colour magnification usable on footage where the person talks or the
    background moves - unmasked EVM amplifies every change in the frequency band.
    stabilize: (colour only; the skin mask is then applied in aligned space) align the face
    before magnifying - removes the colour artefacts head movement causes in pixel-fixed EVM.
    """
    frames, fps = read_frames(path, start, end, max_width)
    if params.drop_last and len(frames) > params.drop_last + 30:
        frames = frames[:-params.drop_last]  # mirror the reference code (len-10 frames)
    p = params
    lms = None
    if p.auto_band or stabilize or face_mask:  # track the face once for everything
        lms = track_landmarks(frames, fps, progress)
    bpm = None
    if p.auto_band:
        f0 = estimate_pulse_hz(frames, fps, lms)
        bpm = round(f0 * 60, 1)
        p = dataclasses.replace(p, fl=max(f0 - p.band_half_width, 0.3), fh=f0 + p.band_half_width)
    out = magnify(frames, fps, p, lms, stabilize, progress)

    from .face import skin_mask
    h, w = frames[0].shape[:2]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ow = 2 * w if side_by_side else w
    buf = np.empty((h - h % 2, ow - ow % 2, 3), np.uint8)  # H.264 needs even dimensions
    with FFmpegWriter(out_path, buf.shape[1], buf.shape[0], fps, "rgb24", crf=16,
                      preset="medium") as writer:
        for k, (src, mag) in enumerate(zip(frames, out)):
            if face_mask and not stabilize and lms[k] is not None:
                mag = src + skin_mask(lms[k], h, w)[..., None] * (mag - src)
            frame = np.concatenate([src, mag], axis=1) if side_by_side else mag
            buf[:] = to_uint8(frame[:buf.shape[0], :buf.shape[1]])
            writer.write(buf)
    if progress:
        progress(1.0, "Done")
    return MagnifyResult(out_path, p, bpm)
