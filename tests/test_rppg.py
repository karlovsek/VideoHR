import numpy as np
import pytest

from vhr import rppg

FPS = 30.0


def synth_rgb(bpm=72.0, seconds=30, noise=0.002, motion=0.0, seed=0):
    """Skin-like RGB trace with a pulse following the PPG skin-tone signature
    (strongest in green), plus sensor noise and an optional luminance motion artifact."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FPS)) / FPS
    pulse = np.sin(2 * np.pi * bpm / 60 * t) + 0.3 * np.sin(2 * np.pi * 2 * bpm / 60 * t)
    base = np.array([180.0, 130.0, 110.0])
    signature = np.array([0.33, 0.77, 0.53])  # relative pulsatile strength R, G, B
    rgb = base * (1 + 0.003 * pulse[:, None] * signature)
    if motion:
        # intensity change common to all channels (head motion / lighting) at 0.3 Hz + 1.9 Hz
        lum = motion * (np.sin(2 * np.pi * 0.3 * t) + 0.5 * np.sin(2 * np.pi * 1.9 * t + 1))
        rgb = rgb * (1 + lum[:, None])
    rgb = rgb * (1 + noise * rng.standard_normal(rgb.shape))
    return rgb


def bpm_of(rgb, method):
    pulse = rppg.extract_pulse(rgb, FPS, method, 0.7, 3.5)
    track = rppg.estimate_hr(pulse[:, None], np.ones((len(pulse), 1), bool), FPS, 0.7, 3.5)
    return np.nanmedian(track.bpm), np.nanmedian(track.snr)


@pytest.mark.parametrize("method", ["pos", "chrom", "green"])
@pytest.mark.parametrize("bpm", [55.0, 72.0, 110.0])
def test_clean_signal_bpm(method, bpm):
    est, _ = bpm_of(synth_rgb(bpm=bpm), method)
    assert abs(est - bpm) < 3.0


@pytest.mark.parametrize("method", ["pos", "chrom"])
def test_robust_to_luminance_motion(method):
    # Motion artifact 5x larger than the pulse amplitude: POS/CHROM should cancel it.
    est, _ = bpm_of(synth_rgb(bpm=72.0, motion=0.015), method)
    assert abs(est - 72.0) < 3.0


def test_snr_higher_for_clean_signal():
    _, snr_clean = bpm_of(synth_rgb(noise=0.001), "pos")
    _, snr_noisy = bpm_of(synth_rgb(noise=0.02, seed=1), "pos")
    assert snr_clean > snr_noisy


def test_fill_gaps_handles_nans():
    x = np.array([[1.0], [np.nan], [3.0], [np.nan]])
    filled, valid = rppg.fill_gaps(x)
    assert np.allclose(filled[:, 0], [1, 2, 3, 3])
    assert valid.tolist() == [True, False, True, False]


def test_smooth_track_limits_jumps():
    raw = np.array([70.0] * 10 + [140.0] * 10)
    out = rppg.smooth_track(raw, kernel=1, max_jump=10)
    assert np.max(np.abs(np.diff(out))) <= 10 + 1e-9


def test_pos_vectorized_matches_reference_loop():
    rgb = synth_rgb(seconds=5, noise=0.01)
    l = int(round(1.6 * FPS))
    ref = np.zeros(len(rgb))
    for s in range(len(rgb) - l + 1):
        cn = rgb[s:s + l] / rgb[s:s + l].mean(axis=0)
        s1 = cn[:, 1] - cn[:, 2]
        s2 = -2 * cn[:, 0] + cn[:, 1] + cn[:, 2]
        h = s1 + s1.std() / s2.std() * s2
        ref[s:s + l] += (h - h.mean()) / h.std()
    assert np.allclose(rppg.pos(rgb, FPS), ref)


def test_chrom_vectorized_matches_reference_loop():
    rgb = synth_rgb(seconds=5, noise=0.01)
    assert np.allclose(rppg.chrom(rgb, FPS), rppg.chrom_reference(rgb, FPS))
