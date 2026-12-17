import numpy as np
from scipy.signal import lfilter

from vhr import resp

FS = 30.0
N = int(30 * FS)


def breathing(rate_per_min, rng, snr=1.0):
    t = np.arange(N) / FS
    f = rate_per_min / 60
    disp = np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))
    v = np.diff(disp, prepend=disp[0])
    flow = v + rng.standard_normal(N) * v.std() / snr
    nose = np.cumsum(v + rng.standard_normal(N) * v.std() / snr)
    return flow, nose


def test_breathing_rate_recovered():
    rng = np.random.default_rng(0)
    for rate in (10.0, 15.0, 24.0):
        res = [resp.estimate_resp(*breathing(rate, rng), FS) for _ in range(20)]
        rates = np.array([r for r, _ in res])
        conf = np.array([c for _, c in res])
        assert abs(np.median(rates) - rate) <= 1.0
        assert np.mean(conf >= resp.RELIABLE) >= 0.9


def test_noise_only_is_rarely_reliable():
    rng = np.random.default_rng(1)
    gens = (lambda: (rng.standard_normal(N), rng.standard_normal(N)),
            lambda: (rng.standard_normal(N), np.cumsum(rng.standard_normal(N))),
            lambda: (lfilter([1], [1, -0.95], rng.standard_normal(N)),
                     lfilter([1], [1, -0.95], rng.standard_normal(N))))
    conf = np.array([resp.estimate_resp(*g(), FS)[1] for g in gens for _ in range(150)])
    assert np.mean(conf >= resp.RELIABLE) <= 0.05


def test_speech_lowers_confidence_and_missing_sources():
    rng = np.random.default_rng(2)
    flow, nose = breathing(15.0, rng)
    _, quiet = resp.estimate_resp(flow, nose, FS, speech_frac=0.0)
    _, talking = resp.estimate_resp(flow, nose, FS, speech_frac=0.8)
    assert talking < quiet
    assert np.isnan(resp.estimate_resp(None, None, FS)[0])
    assert np.isnan(resp.estimate_resp(np.full(N, np.nan), None, FS)[0])


def test_chest_motion_detects_vertical_shift():
    rng = np.random.default_rng(3)
    img = (rng.random((240, 320)) * 255).astype(np.uint8)
    img = np.ascontiguousarray(np.kron(img[:60, :80], np.ones((4, 4), np.uint8)))  # smooth texture
    bbox = np.array([0.4, 0.1, 0.6, 0.45])  # chest region lies below, inside the frame
    moved = np.roll(img, 2, axis=0)  # everything moves down 2 px
    assert resp.chest_motion(img, moved, bbox) > 0
    assert resp.chest_motion(moved, img, bbox) < 0
    assert np.isnan(resp.chest_motion(img, img, np.array([0.4, 0.8, 0.6, 0.99])))  # off frame
