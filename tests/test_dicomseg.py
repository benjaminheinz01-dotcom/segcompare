"""DICOM-SEG frames -> label volumes on a common grid (no real DICOM files needed)."""
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from segcompare.dicomseg import Seg, to_label_images
from segcompare.metrics import dice

from test_metrics import sphere


def make_seg(ball, flipped=False, spacing=1.0, segment="Kidney", skip_empty=True):
    """One frame per non-empty slice, as SEG writers usually store it."""
    z, rows, cols = ball.shape
    row, col = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    origin = np.zeros(3)
    frames, positions = [], []
    for k in range(z):
        mask = ball[k]
        if skip_empty and not mask.any():
            continue
        if flipped:                                   # same anatomy, stored with both in-plane axes reversed
            mask = mask[::-1, ::-1]
            pos = origin + np.array([(cols - 1) * spacing, (rows - 1) * spacing, k * spacing])
        else:
            pos = origin + np.array([0, 0, k * spacing])
        frames.append(mask)
        positions.append(pos)
    sign = -1 if flipped else 1
    return Seg(Path("x.dcm"), sign * row, sign * col, (spacing, spacing), spacing, (rows, cols),
               np.array(positions), np.ones(len(frames), int), np.array(frames), {1: segment})


def arrays(images):
    return [sitk.GetArrayFromImage(i) > 0 for i in images]


def test_common_grid_keeps_slices_marked_by_only_one():
    big, small = sphere(10), sphere(6)
    a, b = to_label_images([make_seg(small), make_seg(big)], {"Kidney": 1})
    ra, rb = arrays([a, b])
    assert ra.shape == rb.shape
    assert ra.sum() == small.sum() and rb.sum() == big.sum()      # nothing cut off


def test_mirrored_storage_is_resampled_to_the_same_anatomy():
    ball = sphere(8)
    ball[:, :, :5] = False                                         # asymmetric, so a mirror would show
    a, b = to_label_images([make_seg(ball), make_seg(ball, flipped=True)], {"Kidney": 1})
    ra, rb = arrays([a, b])
    assert dice(ra, rb) > 0.99


def test_unknown_segments_are_skipped():
    (img,) = to_label_images([make_seg(sphere(5), segment="Background")], {"Kidney": 1})
    assert not sitk.GetArrayFromImage(img).any()
