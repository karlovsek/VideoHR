import numpy as np

from vhr import magnify as M

FPS = 30.0


def test_yiq_roundtrip():
    rgb = np.random.default_rng(0).uniform(0.05, 0.95, (8, 8, 3)).astype(np.float32)
    assert np.allclose(M.yiq2rgb(M.rgb2yiq(rgb)), rgb, atol=1e-5)


def test_laplacian_pyramid_reconstructs():
    img = np.random.default_rng(1).uniform(0, 1, (101, 77)).astype(np.float32)
    pyr = M.build_lpyr(img, M.max_pyr_height(*img.shape) + 1)
    assert np.allclose(M.recon_lpyr(pyr), img, atol=1e-5)


def test_max_pyr_height_matches_matlab():
    # maxPyrHt(size, 5): halve until any dimension < 5
    assert M.max_pyr_height(352, 640) == 7
    assert M.max_pyr_height(592, 528) == 7
    assert M.max_pyr_height(4, 100) == 0


def _color_clip(bpm=60.0, amp=0.002, seconds=10, h=64, w=64):
    t = np.arange(int(seconds * FPS)) / FPS
    base = np.array([0.6, 0.45, 0.4], np.float32)
    sig = amp * np.sin(2 * np.pi * bpm / 60 * t)
    return [np.clip(np.full((h, w, 3), base) * (1 + s), 0, 1).astype(np.float32) for s in sig]


def test_color_magnification_amplifies_in_band_only():
    frames = _color_clip(bpm=60.0)  # 1 Hz
    out = M.magnify_color(frames, FPS, alpha=50, level=2, fl=0.8, fh=1.2, chrom_atten=1)
    g_in = np.array([f[..., 1].mean() for f in frames])
    g_out = np.array([f[..., 1].mean() for f in out])
    gain = g_out.std() / g_in.std()
    assert gain > 10  # strongly amplified (the reference ideal filter keeps +f only: ~alpha/2)

    off = _color_clip(bpm=180.0)  # 3 Hz, outside the band
    out2 = M.magnify_color(off, FPS, alpha=50, level=2, fl=0.8, fh=1.2, chrom_atten=1)
    g2_in = np.array([f[..., 1].mean() for f in off])
    g2_out = np.array([f[..., 1].mean() for f in out2])
    assert g2_out.std() / g2_in.std() < 1.5


def _moving_edge_clip(shift_px=0.15, hz=1.2, seconds=6, h=96, w=96):
    """Smooth vertical stripes translating sinusoidally by a sub-pixel amount."""
    t = np.arange(int(seconds * FPS)) / FPS
    x = np.arange(w, dtype=np.float32)
    frames = []
    for d in shift_px * np.sin(2 * np.pi * hz * t):
        row = 0.5 + 0.3 * np.sin(2 * np.pi * (x - d) / 16)
        frames.append(np.repeat(np.repeat(row[None, :, None], h, 0), 3, 2).astype(np.float32))
    return frames


def _displacement(frames, period=16):
    """Horizontal displacement from the Fourier phase of the stripe frequency
    (cv2.phaseCorrelate is unreliable on perfectly periodic patterns)."""
    k = frames[0].shape[1] // period
    ph = [np.angle(np.fft.rfft(f[..., 0].mean(0))[k]) for f in frames]
    return -np.unwrap(ph) * period / (2 * np.pi)


def test_riesz_magnifies_subpixel_motion():
    frames = _moving_edge_clip()
    out = M.magnify_riesz(frames, FPS, alpha=10, fl=0.8, fh=2.0, sigma=1.0, noise_floor=0)
    d_in = _displacement(frames)[60:]
    d_out = _displacement(out)[60:]  # skip filter start-up
    gain = d_out.std() / d_in.std()
    assert 6 < gain < 13  # ~ (1 + alpha) x band-pass response
    assert np.corrcoef(d_in, d_out)[0, 1] > 0.8


def test_linear_motion_magnification_amplifies():
    frames = _moving_edge_clip(hz=1.0)
    out = M.magnify_linear_motion(frames, FPS, alpha=10, lambda_c=16, filter_type="butter",
                                  fl=0.5, fh=3.0, chrom_atten=0)
    d_in, d_out = _displacement(frames)[60:], _displacement(out)[60:]
    assert d_out.std() / d_in.std() > 2


def test_run_magnify_end_to_end(tmp_path):
    """Synthetic clip -> file -> run_magnify (colour, side by side) -> readable H.264."""
    from vhr.video import FFmpegWriter, probe

    src = tmp_path / "pulse.mp4"
    with FFmpegWriter(src, 64, 64, FPS, "rgb24", crf=10) as w:
        for f in _color_clip(bpm=60.0, seconds=4):
            w.write(M.to_uint8(f))
    params = M.MagnifyParams("color", alpha=50, level=2, fl=0.8, fh=1.2)
    res = M.run_magnify(src, params, tmp_path / "out.mp4", side_by_side=True)
    meta = probe(res.path)
    assert (meta.width, meta.height) == (128, 64)
    assert meta.frame_count == 120
    assert res.estimated_bpm is None and res.params == params
