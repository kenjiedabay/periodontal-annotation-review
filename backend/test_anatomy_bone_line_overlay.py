import cv2
import numpy as np

from app.anatomy_prediction import _thin_bone_line


def test_thick_bone_region_becomes_thin_centerline():
    mask = np.zeros((64, 64), np.uint8)
    cv2.line(mask, (5, 30), (58, 30), 1, 9)
    line = _thin_bone_line(mask)
    assert line.any()
    assert np.count_nonzero(line) < np.count_nonzero(mask) * .35
    ys, xs = np.where(line)
    assert xs.min() <= 8 and xs.max() >= 55
    assert abs(float(np.median(ys)) - 30) <= 1


def test_tiny_noise_is_removed():
    mask = np.zeros((16, 16), np.uint8); mask[2, 2] = 1
    assert not _thin_bone_line(mask).any()
