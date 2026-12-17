import numpy as np

from vhr.camera import lock_changed_image


def test_lock_ok_when_image_unchanged():
    assert not lock_changed_image(np.array([100.0, 110.0, 130.0]), np.array([97.0, 108.0, 131.0]))


def test_lock_rejected_when_image_goes_dark():
    # Integrated Camera: driver reports a placeholder exposure; locking to it -> 139 -> 9
    assert lock_changed_image(np.array([130.0, 139.0, 148.0]), np.array([8.0, 9.0, 10.0]))


def test_lock_rejected_on_colour_shift():
    assert lock_changed_image(np.array([100.0, 110.0, 130.0]), np.array([140.0, 110.0, 90.0]))


# ---------------------------------------------------------------------------- recorder
import shutil  # noqa: E402

import cv2  # noqa: E402
import pytest  # noqa: E402

from vhr.camera import (REC_QUALITY, Recorder, frames_to_write, rec_mb_per_min,  # noqa: E402
                        recording_info, recording_markdown)
from vhr.stress import STATIC_FRAC  # noqa: E402
from vhr.video import identical_fraction  # noqa: E402

FPS = 30.0
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def _simulate(times, fps=FPS):
    """Slots per frame for capture times `times`, as the Recorder counts them."""
    out, written = [], 0
    for t in times:
        n = frames_to_write(t, times[0], fps, written)
        out.append(n)
        written += n
    return out, written


def test_frames_to_write_steady_rate():
    t = np.arange(90) / FPS
    n, written = _simulate(t)
    assert all(k == 1 for k in n) and written == 90


def test_frames_to_write_ignores_jitter():
    rng = np.random.default_rng(1)
    t = np.arange(300) / FPS + rng.uniform(-0.012, 0.012, 300)  # +-12 ms timestamp jitter
    n, written = _simulate(t)
    assert all(k == 1 for k in n) and written == 300


def test_frames_to_write_fills_a_stall():
    t = np.r_[np.arange(30), np.arange(36, 66)] / FPS  # 0.2 s without frames after 1 s
    n, written = _simulate(t)
    assert n[30] == 7  # 6 slots of the gap + the frame itself
    assert sum(k - 1 for k in n) == 6
    assert written == 66  # video length = real time


def test_frames_to_write_drops_early_frames():
    t = np.arange(120) / 60.0  # camera delivers 60 fps, nominal 30
    n, written = _simulate(t)
    assert n.count(0) > 50
    assert abs(written - 2.0 * FPS) <= 1


def test_rec_mb_per_min_scales_with_pixels():
    assert rec_mb_per_min("Near-lossless", 1920, 1080) == pytest.approx(
        2.25 * rec_mb_per_min("Near-lossless", 1280, 720))
    assert rec_mb_per_min("Lossless", 1280, 720) > rec_mb_per_min("Compact", 1280, 720)


def _skin_frames(n, w=320, h=240, seed=0):
    """Skin-coloured frames with fixed texture, a sub-grey-level colour change per frame
    (a pulse-like wave) and mild sensor noise."""
    rng = np.random.default_rng(seed)
    texture = rng.normal(0, 4, (h, w, 1))
    base = np.array([120.0, 140.0, 185.0])  # BGR skin tone
    out = []
    for i in range(n):
        pulse = 0.6 * np.sin(2 * np.pi * 1.2 * i / FPS) * np.array([0.3, 1.0, 0.5])
        f = base + pulse + texture + rng.normal(0, 1.0, (h, w, 3))
        out.append(np.clip(np.round(f), 0, 255).astype(np.uint8))
    return out


def _decode(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    return frames


@needs_ffmpeg
@pytest.mark.parametrize("quality", list(REC_QUALITY))
def test_recorder_quality_presets(tmp_path, quality):
    frames = _skin_frames(60)
    out = tmp_path / f"{quality}.mp4"
    rec = Recorder(out, 320, 240, FPS, quality=quality)
    for f in frames:
        rec.write(f, block=True)
    rec.close()
    assert rec.error is None
    dec = _decode(out)
    assert len(dec) == len(frames)
    mae = np.mean([np.abs(a.astype(float) - b).mean() for a, b in zip(dec, frames)])
    if quality == "Lossless":
        assert mae < 1.0
    elif quality == "Near-lossless":
        assert mae < 3.0
    # the pulse-like colour wave must survive in the ROI mean (it is what rPPG measures)
    roi = (slice(60, 180), slice(80, 240), 1)
    r = np.corrcoef([f[roi].mean() for f in dec], [f[roi].mean() for f in frames])[0, 1]
    square = [np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]])]
    ident = np.mean([identical_fraction(a, b, square) for a, b in zip(dec[:-1], dec[1:])])
    if quality == "Compact":
        assert ident > STATIC_FRAC  # skip blocks: flagged as a static scene
        assert r < 0.6  # and the colour change is mostly gone
    else:
        assert ident < 0.5 * STATIC_FRAC
        assert r > 0.99


@needs_ffmpeg
def test_recorder_timed_writes_keep_real_time(tmp_path):
    frames = _skin_frames(10, 64, 48)
    out = tmp_path / "timed.mp4"
    rec = Recorder(out, 64, 48, FPS, quality="Near-lossless")
    t = 100.0 + np.r_[np.arange(30), np.arange(45, 75)] / FPS  # 0.5 s gap after 1 s
    for i, ti in enumerate(t):
        rec.write(frames[i % 10], ti, block=True)
    rec.close()
    assert rec.t0 == 100.0
    assert rec.written == 75 and rec.duplicated == 15 and rec.dropped == 0
    assert len(_decode(out)) == 75
    info = recording_info(rec, "2026-12-17T10:00:00", "0: Test camera", "none")
    assert info["frames_written"] == 75 and info["duration_s"] == 2.5
    assert info["size_mb"] >= 0 and info["quality"] == "Near-lossless"
    md = recording_markdown(info)
    assert "timed.mp4" in md and "15 repeated" in md
