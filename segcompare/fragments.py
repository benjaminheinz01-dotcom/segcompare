"""Fragment level: does the AI find every fracture fragment - and keep it separate?

A whole-bone Dice of 0.93 says nothing about whether a small fragment was
missed or glued to its neighbour. For surgical planning and 3D printing that
is exactly what matters: a fragment that is merged into the main piece cannot
be repositioned in a printed model.

Method (instance matching as in *Panoptic Quality*, Kirillov et al. 2019)
-----------------------------------------------------------------------------
* Reference fragments: every label of a structure in the manual segmentation
  (PENGWIN gives each fragment its own label).
* AI fragments: either its labels (if the AI labels fragments) or - for models
  that only know "the bone" - the connected pieces of its mask
  ("components"; pieces smaller than ``min_ml`` are ignored as noise).
* A reference and an AI fragment *match* if their IoU (overlap / union) is
  above 0.5. Above 0.5 a fragment can match at most one partner, so no
  optimisation is needed.

Every reference fragment gets one status:

==================  ===========================================================
getrennt erkannt    matched one-to-one (IoU > 0.5)
verschmolzen        covered by the AI, but inside a piece that mainly belongs
                    to another fragment (fracture line not recognised)
unvollständig       mostly covered, but no single AI piece matches it
                    (e.g. split into several pieces or much too large)
übersehen           less than half of the fragment lies inside the AI mask
==================  ===========================================================

AI pieces that mainly lie outside the reference bone are counted as
*zusätzlich* (false positive). The summary number is the fragment F1 score,
2·TP / (2·TP + FN + FP): 1 = every fragment found and separated, nothing extra.
"""
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy import ndimage

MATCH_IOU = 0.5          # IoU threshold for "same fragment"
COVERED = 0.5            # share of a fragment that must lie inside the AI mask

STATUS = ("getrennt erkannt", "verschmolzen", "unvollständig", "übersehen")


@dataclass
class FragmentResult:
    """One reference fragment of one structure in one case."""

    case: str
    structure: str
    fragment: int               # label number in the manual segmentation
    volume_ml: float
    coverage: float             # share of the fragment inside the AI mask (0..1)
    iou: float                  # with the best-overlapping AI piece
    dice: float                 # with the best-overlapping AI piece
    status: str

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class FragmentSummary:
    """Counts for one structure in one case."""

    case: str
    structure: str
    n_reference: int
    n_test: int                 # AI pieces (after removing noise)
    separated: int
    merged: int
    incomplete: int
    missed: int
    extra: int                  # AI pieces outside the reference bone
    f1: float


def instances(array: np.ndarray, labels: Sequence[int], mode: str,
              voxel_ml: float = 1.0, min_ml: float = 0.0) -> np.ndarray:
    """Integer image: 0 = background, 1..n = one fragment each.

    mode "labels":     every label number is one fragment.
    mode "components": the connected pieces of the combined mask are the
                       fragments (6-neighbourhood: touching faces join pieces).
    """
    out = np.zeros(array.shape, np.int32)
    if mode == "labels":
        for i, lab in enumerate((l for l in labels if (array == l).any()), 1):
            out[array == lab] = i
        return out
    if mode != "components":
        raise ValueError(f"Unbekannter Fragment-Modus: {mode!r} (labels oder components)")
    pieces, n = ndimage.label(np.isin(array, labels))
    sizes = np.bincount(pieces.ravel(), minlength=n + 1) * voxel_ml
    keep = np.flatnonzero(sizes >= min_ml)
    keep = keep[keep > 0]
    lookup = np.zeros(n + 1, np.int32)
    lookup[keep] = np.arange(1, keep.size + 1)
    return lookup[pieces]


def overlap_matrix(ref: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Voxel counts: entry [i, j] = voxels in reference fragment i and AI piece j
    (row/column 0 = background)."""
    n_ref, n_test = int(ref.max()) + 1, int(test.max()) + 1
    pairs = ref.astype(np.int64) * n_test + test
    return np.bincount(pairs.ravel(), minlength=n_ref * n_test).reshape(n_ref, n_test)


def match_fragments(case: str, structure: str, ref: np.ndarray, test: np.ndarray,
                    test_mask: np.ndarray, reference_labels: Sequence[int],
                    voxel_ml: float):
    """Classify every reference fragment. ``ref``/``test`` come from
    :func:`instances`; ``test_mask`` is the full AI mask of the structure
    (including noise pieces), used for the coverage.

    Returns ``(list of FragmentResult, FragmentSummary)``.
    """
    m = overlap_matrix(ref, test)
    ref_size, test_size = m.sum(1), m.sum(0)
    union = ref_size[:, None] + test_size[None, :] - m
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, m / union, 0.0)
    iou[0, :] = iou[:, 0] = 0.0                                  # background is no fragment

    covered = np.bincount(ref.ravel(), weights=test_mask.ravel().astype(float),
                          minlength=ref_size.size)
    matched_test = set()
    results: List[FragmentResult] = []
    for i in range(1, ref_size.size):
        j = int(np.argmax(m[i, 1:]) + 1) if m.shape[1] > 1 and m[i, 1:].any() else 0
        best_iou = float(iou[i, j]) if j else 0.0
        coverage = float(covered[i] / ref_size[i])
        if best_iou > MATCH_IOU:
            status = STATUS[0]
            matched_test.add(j)
        elif coverage < COVERED:
            status = STATUS[3]
        elif j and int(np.argmax(m[1:, j]) + 1) != i:              # piece mainly belongs elsewhere
            status = STATUS[1]
        else:
            status = STATUS[2]
        dice = 2 * m[i, j] / (ref_size[i] + test_size[j]) if j else 0.0
        results.append(FragmentResult(case, structure, int(reference_labels[i - 1]),
                                      float(ref_size[i] * voxel_ml), coverage, best_iou,
                                      float(dice), status))

    # AI pieces without a partner: inside the bone they are part of a merge or
    # split (already counted above); mostly outside the bone they are extra.
    extra = sum(1 for j in range(1, test_size.size)
                if j not in matched_test and m[0, j] > test_size[j] / 2)
    count = {s: sum(r.status == s for r in results) for s in STATUS}
    tp, fn = count[STATUS[0]], len(results) - count[STATUS[0]]
    f1 = 2 * tp / (2 * tp + fn + extra) if (2 * tp + fn + extra) else 1.0
    summary = FragmentSummary(case, structure, len(results), test_size.size - 1, tp,
                              count[STATUS[1]], count[STATUS[2]], count[STATUS[3]], extra, f1)
    return results, summary


def compare_fragments(case: str, structure: str, ref_array: np.ndarray, test_array: np.ndarray,
                      ref_labels: Sequence[int], test_labels: Sequence[int], voxel_ml: float,
                      test_mode: str = "components", min_ml: float = 0.1):
    """Fragment comparison for one structure; arrays are full label maps on the same grid."""
    ref_labels = [l for l in ref_labels if (ref_array == l).any()]
    ref = instances(ref_array, ref_labels, "labels")
    test = instances(test_array, test_labels, test_mode, voxel_ml, min_ml)
    test_mask = np.isin(test_array, test_labels)
    box = _box(ref > 0, test_mask)
    if ref[box].size == 0:                                        # structure absent in both
        return [], FragmentSummary(case, structure, 0, 0, 0, 0, 0, 0, 0, float("nan"))
    return match_fragments(case, structure, ref[box], test[box], test_mask[box], ref_labels, voxel_ml)


def _box(*masks: np.ndarray):
    union = np.logical_or.reduce(masks)
    if not union.any():
        return tuple(slice(0, 0) for _ in union.shape)
    idx = np.argwhere(union)
    return tuple(slice(a, b + 1) for a, b in zip(idx.min(0), idx.max(0)))
