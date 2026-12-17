import time

import numpy as np

from vhr import pulsemap
from vhr.face import FACE_LEFT, FACE_OVAL, FACE_RIGHT, NON_SKIN
from vhr.live import LIVE_FS, LiveAnalyzer


def synth_landmarks(cx=0.5, cy=0.5, rx=0.15, ry=0.2) -> np.ndarray:
    """(478, 2) normalized landmarks: an elliptic face oval with small eye, brow and lip
    clusters; everything else at the centre."""
    lm = np.tile([cx, cy], (478, 1)).astype(float)
    th = np.arange(len(FACE_OVAL)) * 2 * np.pi / len(FACE_OVAL)
    lm[FACE_OVAL] = np.stack([cx + rx * np.sin(th), cy - ry * np.cos(th)], 1)
    lm[FACE_LEFT], lm[FACE_RIGHT] = (cx - rx, cy), (cx + rx, cy)
    spots = {"eye_l": (-0.4, -0.15, 0.08), "eye_r": (0.4, -0.15, 0.08),
             "brow_l": (-0.4, -0.3, 0.06), "brow_r": (0.4, -0.3, 0.06), "lips": (0, 0.55, 0.1)}
    for name, (u, v, r) in spots.items():
        idx = NON_SKIN[name]
        a = np.arange(len(idx)) * 2 * np.pi / len(idx)
        lm[idx] = np.stack([cx + u * rx + r * rx * np.cos(a), cy + v * ry + r * ry * np.sin(a)], 1)
    return lm


def test_patch_centres_follow_face():
    lm = synth_landmarks()
    c = pulsemap.patch_centres(lm)
    assert c.shape == (pulsemap.N_PATCHES, 2)
    assert np.allclose(c.mean(axis=0), (0.5, 0.5), atol=1e-9)
    # inside the oval's bounding ellipse
    assert np.all(((c[:, 0] - 0.5) / 0.15) ** 2 + ((c[:, 1] - 0.5) / 0.2) ** 2 < 2.0)
    # moves and scales with the face
    lm2 = synth_landmarks(cx=0.3, cy=0.6, rx=0.3, ry=0.4)
    c2 = pulsemap.patch_centres(lm2)
    assert np.allclose(c2 - (0.3, 0.6), 2 * (c - (0.5, 0.5)), atol=1e-9)


def test_patch_means_skin_only():
    lm = synth_landmarks()
    h, w = 480, 640
    frame = np.zeros((h, w, 3), np.uint8)
    frame[:] = (40, 80, 160)  # BGR
    rgb = pulsemap.patch_means(frame, lm)
    ok = np.all(np.isfinite(rgb), axis=1)
    assert 30 < ok.sum() < pulsemap.N_PATCHES
    assert np.allclose(rgb[ok], (160, 80, 40))
    # patches centred on the eyes are NaN
    px = lm * (w, h)
    cen = pulsemap.patch_centres(px)
    eye = px[NON_SKIN["eye_l"]].mean(axis=0)
    nearest = np.argmin(np.linalg.norm(cen - eye, axis=1))
    assert not ok[nearest]
    # corner patches lie outside the oval
    assert not ok[0] and not ok[pulsemap.GRID_COLS - 1]


def _patch_signals(seconds=12.0, fs=LIVE_FS, f_hr=1.2, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    P = pulsemap.N_PATCHES
    base = np.array([150.0, 100.0, 80.0])
    rgb = base + rng.normal(0, 0.3, (len(t), P, 3))
    pulse = 0.8 * np.sin(2 * np.pi * f_hr * t)
    strong = np.arange(P) % 2 == 0
    # blood volume pulse: mostly green, some red and blue
    rgb[:, strong] += pulse[:, None, None] * np.array([0.33, 0.77, 0.53])
    return t, rgb, strong


def test_patch_snr_separates_pulsing_patches():
    t, rgb, strong = _patch_signals()
    rgb[:, 5] = np.nan  # never measured
    snr = pulsemap.patch_snr(t, rgb, 1.2, "pos", 0.7, 3.5, 10.0)
    assert np.isnan(snr[5])
    s = snr[strong & np.isfinite(snr)]
    n = snr[~strong & np.isfinite(snr)]
    assert np.median(s) >= np.median(n) + 6
    assert np.min(s) > np.max(n)


def test_patch_snr_needs_valid_window():
    t, rgb, _ = _patch_signals()
    rgb[-int(4 * LIVE_FS):, 3] = np.nan  # last 4 of 10 s missing: 60 % < 80 %
    snr = pulsemap.patch_snr(t, rgb, 1.2, "pos", 0.7, 3.5, 10.0)
    assert np.isnan(snr[3]) and np.isfinite(snr[2])


def test_patch_history_ring():
    h = pulsemap.PatchHistory(5.0)
    for i in range(300):
        h.add(i / 30, np.zeros((pulsemap.N_PATCHES, 3)))
    ts, rgb = h.arrays()
    assert ts[-1] - ts[0] <= 5.0 + 1e-9 and len(ts) == len(rgb)


def test_draw_heatmap_inside_face_only():
    lm = synth_landmarks()
    img = np.full((480, 640, 3), 100, np.uint8)
    snr = np.linspace(-12, 5, pulsemap.N_PATCHES)
    out = pulsemap.draw_heatmap(img.copy(), lm, snr)
    changed = np.any(out != 100, axis=2)
    assert changed.sum() > 1000
    ys, xs = np.nonzero(changed)
    assert xs.min() > 0.3 * 640 and xs.max() < 0.7 * 640
    assert ys.min() > 0.25 * 480 and ys.max() < 0.75 * 480
    # all NaN: nothing drawn
    same = pulsemap.draw_heatmap(img.copy(), lm, np.full(pulsemap.N_PATCHES, np.nan))
    assert np.array_equal(same, img)


def test_draw_heatmap_mirror():
    lm = synth_landmarks(cx=0.35)  # face left of centre
    img = np.full((480, 640, 3), 100, np.uint8)
    snr = np.full(pulsemap.N_PATCHES, 5.0)
    out = pulsemap.draw_heatmap(img.copy(), lm, snr, mirror=True)
    xs = np.nonzero(np.any(out != 100, axis=2))[1]
    assert xs.min() > 0.45 * 640  # drawn on the mirrored side
    # mirrored landmarks on a flipped image = flipped drawing on the original
    plain = pulsemap.draw_heatmap(img.copy(), lm, snr)
    assert np.abs(out[:, ::-1].astype(int) - plain.astype(int)).mean() < 0.2


def test_face_picture_shape():
    lm = synth_landmarks(cx=0.05)  # partly outside the frame: padded
    img = np.full((480, 640, 3), 100, np.uint8)
    pic = pulsemap.face_picture(img, lm, np.zeros(pulsemap.N_PATCHES), size=220)
    assert pic.shape == (220, 220, 3) and pic.dtype == np.uint8


def test_patch_means_fast():
    lm = synth_landmarks(rx=0.25, ry=0.33)
    frame = np.random.default_rng(1).integers(0, 255, (360, 640, 3), np.uint8)
    pulsemap.patch_means(frame, lm)
    a = time.perf_counter()
    for _ in range(50):
        pulsemap.patch_means(frame, lm)
    assert (time.perf_counter() - a) / 50 < 0.004  # target ~2 ms (slack for slow CI)


def test_live_tick_with_patches():
    from vhr.face import FrameMeasure
    t, prgb, strong = _patch_signals(seconds=14.0)
    lm = synth_landmarks()
    an = LiveAnalyzer("pos")
    assert an.pulse_map is None
    rgb_roi = prgb[:, :3]  # any pulsing patches stand in for the 3 ROIs
    for i, ti in enumerate(t):
        m = FrameMeasure(rgb=rgb_roi[i], bbox=np.array([0.35, 0.3, 0.65, 0.7]),
                         polys=np.zeros((26, 2)), blink=0.0, pose=np.zeros(5), landmarks=lm,
                         patch_rgb=prgb[i])
        an.add(float(ti), m)
    an.tick()
    a = time.perf_counter()
    st = an.tick()
    dt = time.perf_counter() - a
    assert st is not None and abs(st.bpm_raw - 72) < 3
    pm = an.pulse_map
    assert pm is not None and pm.shape == (pulsemap.N_PATCHES,)
    assert np.nanmedian(pm[strong]) > np.nanmedian(pm[~strong]) + 6
    assert len(an.patches.arrays()[0]) <= (an.window_s + 3.0) * LIVE_FS + 2
    print(f"tick with patches: {1000 * dt:.1f} ms")


def test_batch_pulse_equals_rppg():
    from vhr import rppg
    t, rgb, _ = _patch_signals(seconds=6.0)
    rgb = rgb[:, :7] + np.linspace(0, 20, len(t))[:, None, None]  # drift: non-stationary windows
    for method in ("pos", "chrom", "green"):
        got = pulsemap.batch_pulse(rgb, LIVE_FS, method)
        want = np.stack([rppg.METHOD_FNS[method](rgb[:, k], LIVE_FS) for k in range(7)], 1)
        assert np.allclose(got, want, atol=1e-6 * np.abs(want).max()), method
    # bandpass on (n, P) equals per column
    x = pulsemap.batch_pulse(rgb, LIVE_FS, "pos")
    bp = rppg.bandpass(x, LIVE_FS, 0.7, 3.5)
    assert np.allclose(bp[:, 2], rppg.bandpass(x[:, 2], LIVE_FS, 0.7, 3.5))


def test_fill_gaps_and_resample_helpers():
    from vhr import rppg
    from vhr.live import resample
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 4))
    x[:3, 0] = np.nan
    x[10:14, 1] = np.nan
    x[-5:, 2] = np.nan
    got = pulsemap._fill_gaps(x.copy())
    for c in range(4):
        assert np.allclose(got[:, c], rppg.fill_gaps(x[:, c])[0])
    # resampling gap-free jittered samples matches live.resample
    ts = np.cumsum(rng.uniform(0.02, 0.045, 200))
    v = rng.normal(size=(200, 6, 3))
    grid = np.arange(ts[0], ts[-1], 1 / LIVE_FS)
    assert np.allclose(pulsemap._resample(ts, v, grid, 0.25), resample(ts, v, grid, group=3))
    # a gap longer than max_gap is NaN
    ts2 = ts.copy()
    ts2[100:] += 1.0
    r = pulsemap._resample(ts2, v, np.array([ts2[99] + 0.5]), 0.25)
    assert np.all(np.isnan(r))
