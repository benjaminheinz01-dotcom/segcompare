"""Reading label maps and translating label numbers into anatomical structures.

Manual and AI segmentations usually number the same bone differently
(PENGWIN: left hip bone = labels 11-20, one per fragment; TotalSegmentator:
hip_left = one number). A *mapping* file says which numbers belong together:

    {
      "name": "PENGWIN (manuell) vs. TotalSegmentator",
      "structures": {
        "Hüftbein links": {"reference": [11, 12, ...], "test": [77]}
      },
      "test_fragments": "components"
    }

``test_fragments`` (only for ``--fragments``): "components" if the AI marks
the whole bone with one number (fragments = connected pieces), "labels" if it
gives each fragment its own number. In the manual segmentation every label
is one fragment.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import SimpleITK as sitk


@dataclass
class LabelMap:
    """A segmentation volume with its geometry."""

    array: np.ndarray            # (z, y, x) integer labels
    spacing: Tuple[float, ...]   # mm, (z, y, x)
    image: sitk.Image            # original, keeps origin and direction

    @property
    def shape(self):
        return self.array.shape


@dataclass
class Mapping:
    name: str
    structures: Dict[str, Dict[str, List[int]]]
    test_fragments: str = "components"


class ReadError(ValueError):
    """A segmentation file could not be read (damaged or not an image format)."""


def load_labelmap(path: Path) -> LabelMap:
    """Read .nii/.nii.gz/.mha/.nrrd (anything SimpleITK understands)."""
    try:
        image = sitk.ReadImage(str(path))
    except RuntimeError:
        raise ReadError(f"„{Path(path).name}“ konnte nicht gelesen werden – beschädigt oder keine "
                        f"Segmentierung (.nii, .nii.gz, .mha, .nrrd)?") from None
    array = sitk.GetArrayFromImage(image)
    if not np.issubdtype(array.dtype, np.integer):
        array = np.rint(array).astype(np.int32)
    return LabelMap(array, tuple(image.GetSpacing())[::-1], image)


def load_mapping(path: Path) -> Mapping:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Mapping(data.get("name", Path(path).stem), data["structures"],
                   data.get("test_fragments", "components"))


def same_geometry(a: LabelMap, b: LabelMap, tol: float = 1e-3) -> bool:
    """True if both volumes lie on exactly the same voxel grid."""
    ia, ib = a.image, b.image
    return (ia.GetSize() == ib.GetSize()
            and np.allclose(ia.GetSpacing(), ib.GetSpacing(), atol=tol)
            and np.allclose(ia.GetOrigin(), ib.GetOrigin(), atol=tol)
            and np.allclose(ia.GetDirection(), ib.GetDirection(), atol=tol))


def resample_like(moving: LabelMap, fixed: LabelMap) -> LabelMap:
    """Put ``moving`` onto the voxel grid of ``fixed`` (nearest neighbour keeps labels intact)."""
    out = sitk.Resample(moving.image, fixed.image, sitk.Transform(), sitk.sitkNearestNeighbor, 0,
                        moving.image.GetPixelID())
    return LabelMap(sitk.GetArrayFromImage(out), fixed.spacing, out)


def select(labelmap: LabelMap, labels: List[int]) -> np.ndarray:
    """Binary mask of all voxels carrying one of ``labels``."""
    return np.isin(labelmap.array, np.asarray(labels, dtype=labelmap.array.dtype))
