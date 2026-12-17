import numpy as np

from vhr.camera import lock_changed_image


def test_lock_ok_when_image_unchanged():
    assert not lock_changed_image(np.array([100.0, 110.0, 130.0]), np.array([97.0, 108.0, 131.0]))


def test_lock_rejected_when_image_goes_dark():
    # Integrated Camera: driver reports a placeholder exposure; locking to it -> 139 -> 9
    assert lock_changed_image(np.array([130.0, 139.0, 148.0]), np.array([8.0, 9.0, 10.0]))


def test_lock_rejected_on_colour_shift():
    assert lock_changed_image(np.array([100.0, 110.0, 130.0]), np.array([140.0, 110.0, 90.0]))
