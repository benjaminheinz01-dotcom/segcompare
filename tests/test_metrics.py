"""Metrics are checked against spheres, whose true values we can calculate by hand."""
import math

import numpy as np
import pytest

from segcompare.metrics import compare_masks, dice, signed_distance


def sphere(radius_mm, spacing=(0.5, 0.5, 0.5), size_mm=60.0, centre_mm=(30.0, 30.0, 30.0)):
    """Binary ball on a voxel grid (z, y, x) with the given voxel size."""
    axes = [np.arange(int(size_mm / s)) * s + s / 2 for s in spacing]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    cz, cy, cx = centre_mm
    return (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= radius_mm ** 2


def test_identical_masks_are_perfect():
    a = sphere(10)
    r = compare_masks(a, a.copy(), (0.5, 0.5, 0.5))
    assert r.dice == 1.0 and r.jaccard == 1.0
    assert r.hd95_mm == 0.0 and r.assd_mm == 0.0 and r.nsd == 1.0
    assert r.volume_diff_pct == 0.0


def test_one_millimetre_larger_sphere():
    # AI segmentation 1 mm "too thick" everywhere.
    ref, test = sphere(20), sphere(21)
    r = compare_masks(ref, test, (0.5, 0.5, 0.5), tolerance_mm=1.0)
    expected_dice = 2 * 20 ** 3 / (20 ** 3 + 21 ** 3)            # = 0.927
    assert r.dice == pytest.approx(expected_dice, abs=0.01)
    assert r.assd_mm == pytest.approx(1.0, abs=0.3)             # half-voxel discretisation
    assert r.hd95_mm == pytest.approx(1.0, abs=0.5)
    assert r.volume_diff_pct == pytest.approx(100 * (21 ** 3 / 20 ** 3 - 1), abs=2.0)  # +15.8 %
    assert r.volume_ref_ml == pytest.approx(4 / 3 * math.pi * 20 ** 3 / 1000, rel=0.02)


def test_tolerance_decides_surface_dice():
    ref, test = sphere(20), sphere(22)                          # 2 mm off everywhere
    assert compare_masks(ref, test, (0.5,) * 3, tolerance_mm=1.0).nsd < 0.2
    assert compare_masks(ref, test, (0.5,) * 3, tolerance_mm=3.0).nsd == 1.0


def test_anisotropic_voxels_are_measured_in_mm():
    # Thick CT slices (2 mm) but fine in-plane resolution must still give mm.
    spacing = (2.0, 0.5, 0.5)
    r = compare_masks(sphere(20, spacing), sphere(22, spacing), spacing)
    assert r.assd_mm == pytest.approx(2.0, abs=0.6)


def test_missed_fragment_hides_in_dice_and_hd95_but_shows_in_max_distance():
    # Why Dice alone is not enough: a big bone plus a small fragment.
    big = sphere(20)
    fragment = sphere(3, centre_mm=(30.0, 30.0, 55.0))
    ref = big | fragment
    r = compare_masks(ref, big, (0.5,) * 3)                    # AI misses the fragment
    assert r.dice > 0.99
    assert r.hd95_mm < 1.0                                      # fragment is < 5 % of the surface
    assert r.hd_max_mm > 5.0


def test_empty_test_mask_is_reported():
    r = compare_masks(sphere(10), np.zeros_like(sphere(10)), (0.5,) * 3)
    assert r.dice == 0.0 and math.isnan(r.hd95_mm)
    assert "nur in händischer" in r.note


def test_signed_distance_sign():
    m = sphere(10)
    sd = signed_distance(m, (0.5,) * 3)
    assert sd[60, 60, 60] < 0                                   # centre is inside
    assert sd[0, 0, 0] > 0
    assert dice(m, m) == 1.0
