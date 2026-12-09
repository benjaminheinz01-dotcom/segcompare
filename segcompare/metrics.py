"""Agreement metrics between two binary segmentations of the same CT.

Conventions
-----------
* ``reference`` is the manual (human) segmentation, ``test`` the AI result.
* Masks are boolean numpy arrays in (z, y, x) order, ``spacing`` is the voxel
  size in millimetres in the same order.
* Surface distances are measured between the centres of surface voxels.
  This is the common voxel-based definition (as in MONAI); it has a
  discretisation error of up to about half a voxel.

Every metric is a plain function so that its definition can be read and
cited in a thesis without digging through a framework.
"""
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

# 6-neighbourhood: a voxel is on the surface if one of its face neighbours
# lies outside the mask.
_FACE_NEIGHBOURS = ndimage.generate_binary_structure(3, 1)


@dataclass
class Agreement:
    """All metrics for one structure (e.g. 'left hip bone') in one case."""

    dice: float                 # volume overlap, 0 (none) .. 1 (identical)
    jaccard: float              # intersection over union, stricter than Dice
    volume_ref_ml: float
    volume_test_ml: float
    volume_diff_pct: float      # (test - ref) / ref; positive = AI too large
    hd95_mm: float              # 95th percentile Hausdorff distance (symmetric)
    hd_max_mm: float            # maximum surface distance (very outlier-sensitive)
    assd_mm: float              # average symmetric surface distance
    nsd: float                  # normalised surface Dice at ``tolerance_mm``
    tolerance_mm: float
    note: str = ""

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def dice(ref: np.ndarray, test: np.ndarray) -> float:
    """Dice = 2 |A ∩ B| / (|A| + |B|)."""
    total = ref.sum() + test.sum()
    return float(2.0 * np.logical_and(ref, test).sum() / total) if total else 1.0


def jaccard(ref: np.ndarray, test: np.ndarray) -> float:
    """Jaccard / IoU = |A ∩ B| / |A ∪ B|."""
    union = np.logical_or(ref, test).sum()
    return float(np.logical_and(ref, test).sum() / union) if union else 1.0


def surface(mask: np.ndarray) -> np.ndarray:
    """Voxels of ``mask`` that touch the outside (6-neighbourhood)."""
    eroded = ndimage.binary_erosion(mask, structure=_FACE_NEIGHBOURS, border_value=0)
    return mask & ~eroded


def surface_distances(ref: np.ndarray, test: np.ndarray,
                      spacing: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Distances (mm) from every surface voxel of one mask to the other surface.

    Returns ``(ref_to_test, test_to_ref)``. A Euclidean distance transform
    gives, for every voxel, the distance to the nearest surface voxel of the
    other mask - like a map of "how far to the nearest coastline".
    """
    s_ref, s_test = surface(ref), surface(test)
    dist_to_test = ndimage.distance_transform_edt(~s_test, sampling=spacing)
    dist_to_ref = ndimage.distance_transform_edt(~s_ref, sampling=spacing)
    return dist_to_test[s_ref], dist_to_ref[s_test]


def crop_to_union(ref: np.ndarray, test: np.ndarray, margin: int = 3):
    """Cut both masks down to the box around them (saves memory and time)."""
    union = ref | test
    if not union.any():
        return ref, test
    idx = np.argwhere(union)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = idx.max(0) + margin + 1
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    return ref[box], test[box]


def compare_masks(ref: np.ndarray, test: np.ndarray, spacing: Sequence[float],
                  tolerance_mm: float = 1.0) -> Agreement:
    """Compute every metric for one pair of binary masks."""
    ref = np.asarray(ref, dtype=bool)
    test = np.asarray(test, dtype=bool)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    v_ref, v_test = ref.sum() * voxel_ml, test.sum() * voxel_ml
    nan = float("nan")

    if not ref.any() or not test.any():
        note = ("in beiden leer" if not ref.any() and not test.any()
                else "nur in händischer Segmentierung" if ref.any() else "nur in KI-Segmentierung")
        return Agreement(dice(ref, test), jaccard(ref, test), v_ref, v_test,
                         _pct(v_test, v_ref), nan, nan, nan, nan, tolerance_mm, note)

    ref_c, test_c = crop_to_union(ref, test)
    d_rt, d_tr = surface_distances(ref_c, test_c, spacing)
    both = np.concatenate([d_rt, d_tr])
    return Agreement(
        dice=dice(ref_c, test_c),
        jaccard=jaccard(ref_c, test_c),
        volume_ref_ml=v_ref,
        volume_test_ml=v_test,
        volume_diff_pct=_pct(v_test, v_ref),
        hd95_mm=float(max(np.percentile(d_rt, 95), np.percentile(d_tr, 95))),
        hd_max_mm=float(both.max()),
        assd_mm=float(both.mean()),
        nsd=float((both <= tolerance_mm).sum() / both.size),
        tolerance_mm=tolerance_mm,
    )


def signed_distance(mask: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Signed distance (mm) to the surface of ``mask``: negative inside, positive outside."""
    outside = ndimage.distance_transform_edt(~mask, sampling=spacing)
    inside = ndimage.distance_transform_edt(mask, sampling=spacing)
    return outside - inside


def _pct(value: float, reference: float) -> Optional[float]:
    return float(100.0 * (value - reference) / reference) if reference else float("nan")
