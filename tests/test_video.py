import numpy as np

from vhr.video import identical_fraction

SQUARE = [np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]])]


def test_identical_fraction_counts_repeated_pixels_in_polygon():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
    assert identical_fraction(a, a.copy(), SQUARE) == 1.0
    b = a.copy()
    b[:, 50:] ^= 1  # right half changes by one grey level
    assert abs(identical_fraction(a, b, SQUARE) - 0.5) < 0.05
    # changes outside the polygon do not count
    c = a.copy()
    c[:20] ^= 1
    assert identical_fraction(a, c, SQUARE) == 1.0
    # one changed channel makes the pixel non-identical; works on single-channel frames too
    d = a.copy()
    d[..., 2] ^= 1
    assert identical_fraction(a, d, SQUARE) == 0.0
    assert identical_fraction(a[..., 1], b[..., 1], SQUARE) < 0.6


def test_identical_fraction_empty_region_is_nan():
    a = np.zeros((50, 50), np.uint8)
    assert np.isnan(identical_fraction(a, a, []))
    assert np.isnan(identical_fraction(a, a, [np.array([[1.5, 1.5], [2.0, 1.5], [2.0, 2.0]])]))
