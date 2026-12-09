"""Read DICOM segmentation objects (DICOM-SEG) into label volumes.

A DICOM-SEG stores one 2D mask per frame, each with its own position in the
patient (ImagePositionPatient) and the segment it belongs to. Usually only
slices that contain something are stored. To compare two SEGs of the same
scan (e.g. AI and corrected), both are placed on one common grid that covers
the slices of both, so nothing that only one of them marked gets cut off.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pydicom
import SimpleITK as sitk

POSITION_TOL_MM = 0.05


@dataclass
class Seg:
    """Frames of one DICOM-SEG, already unpacked."""

    path: Path
    row: np.ndarray            # direction of increasing column index (patient coords)
    col: np.ndarray            # direction of increasing row index
    pixel_spacing: tuple       # (between rows, between columns) in mm
    slice_spacing: float
    shape: tuple               # (rows, columns)
    positions: np.ndarray      # (frames, 3) ImagePositionPatient
    segment_of_frame: np.ndarray
    masks: np.ndarray          # (frames, rows, columns) bool
    segments: Dict[int, str]   # segment number -> label

    @property
    def normal(self) -> np.ndarray:
        return np.cross(self.row, self.col)


def _first(ds, group: str):
    return ds[group][0] if group in ds else None


def read_seg(path: Path) -> Seg:
    ds = pydicom.dcmread(str(path))
    shared = ds.SharedFunctionalGroupsSequence[0]
    frames = ds.PerFrameFunctionalGroupsSequence

    orient = _first(shared, "PlaneOrientationSequence") or _first(frames[0], "PlaneOrientationSequence")
    measures = _first(shared, "PixelMeasuresSequence") or _first(frames[0], "PixelMeasuresSequence")
    ori = np.asarray(orient.ImageOrientationPatient, float)
    spacing = float(getattr(measures, "SpacingBetweenSlices", 0) or getattr(measures, "SliceThickness", 0) or 0)

    positions = np.array([f.PlanePositionSequence[0].ImagePositionPatient for f in frames], float)
    seg_nr = np.array([f.SegmentIdentificationSequence[0].ReferencedSegmentNumber for f in frames], int)
    pixels = ds.pixel_array
    if pixels.ndim == 2:
        pixels = pixels[None]
    if ds.SegmentationType == "FRACTIONAL":
        masks = pixels > (int(ds.MaximumFractionalValue) / 2)
    else:
        masks = pixels > 0
    segments = {int(s.SegmentNumber): str(s.SegmentLabel) for s in ds.SegmentSequence}
    return Seg(Path(path), ori[:3], ori[3:], tuple(float(v) for v in measures.PixelSpacing), spacing,
               (int(ds.Rows), int(ds.Columns)), positions, seg_nr, masks, segments)


def _same_plane_grid(segs: Sequence[Seg]) -> bool:
    a = segs[0]
    return all(np.allclose(s.row, a.row, atol=1e-4) and np.allclose(s.col, a.col, atol=1e-4)
               and np.allclose(s.pixel_spacing, a.pixel_spacing, atol=1e-4) and s.shape == a.shape
               for s in segs[1:])


def to_label_images(segs: Sequence[Seg], label_numbers: Dict[str, int]) -> List[sitk.Image]:
    """All SEGs of one scan as label images on one common grid.

    label_numbers maps segment labels (e.g. 'Kidney') to the number written into
    the volume; segments not listed (e.g. 'Background') are skipped.
    If the SEGs were stored on different grids (other pixel size, mirrored axes),
    all are resampled onto the grid of the first one, enlarged to cover all.
    """
    if not _same_plane_grid(segs):
        return resample_to_common_grid([to_label_images([s], label_numbers)[0] for s in segs])
    ref = segs[0]
    row, col, normal = ref.row, ref.col, ref.normal
    all_pos = np.concatenate([s.positions for s in segs])
    u, v, d = all_pos @ row, all_pos @ col, all_pos @ normal
    if np.ptp(u) > POSITION_TOL_MM or np.ptp(v) > POSITION_TOL_MM:
        raise ValueError("Schichten sind in der Bildebene gegeneinander verschoben")

    levels = np.unique(np.round(d, 3))
    steps = np.diff(levels)
    dz = ref.slice_spacing or (steps.min() if steps.size else 1.0)
    if steps.size and np.abs(steps / dz - np.round(steps / dz)).max() > 0.05:
        dz = float(steps.min())                       # header spacing does not fit the stored slices
    d0 = levels.min()
    n_slices = int(round((levels.max() - d0) / dz)) + 1
    origin = u.mean() * row + v.mean() * col + d0 * normal

    images = []
    for s in segs:
        vol = np.zeros((n_slices, *ref.shape), np.uint8)
        k = np.round((s.positions @ normal - d0) / dz).astype(int)
        values = np.array([label_numbers.get(s.segments.get(int(nr), ""), 0) for nr in s.segment_of_frame])
        # Segments may overlap (a tumour inside its organ). Higher numbers are written
        # last and win, so lesions keep their own label; an organ is then compared as
        # "organ + its lesions" via the mapping.
        for i in np.argsort(values, kind="stable"):
            if values[i]:
                vol[k[i]][s.masks[i]] = values[i]
        img = sitk.GetImageFromArray(vol)
        img.SetSpacing((ref.pixel_spacing[1], ref.pixel_spacing[0], float(dz)))
        img.SetOrigin(tuple(float(x) for x in origin))
        img.SetDirection(tuple(float(x) for x in np.column_stack([row, col, normal]).ravel()))
        images.append(img)
    return images


def resample_to_common_grid(images: Sequence[sitk.Image]) -> List[sitk.Image]:
    """Nearest-neighbour resampling onto the grid of images[0], enlarged so that
    every voxel of every image lies inside (nothing marked by only one is lost)."""
    ref = images[0]
    lo = np.zeros(3)
    hi = np.asarray(ref.GetSize(), float) - 1
    for img in images:
        size = img.GetSize()
        for corner in np.ndindex(2, 2, 2):
            idx = [c * (n - 1) for c, n in zip(corner, size)]
            point = img.TransformContinuousIndexToPhysicalPoint([float(i) for i in idx])
            pos = np.asarray(ref.TransformPhysicalPointToContinuousIndex(point))
            lo, hi = np.minimum(lo, pos), np.maximum(hi, pos)
    lo, hi = np.floor(lo - 0.5), np.ceil(hi + 0.5)
    grid = sitk.Image([int(n) for n in hi - lo + 1], sitk.sitkUInt8)
    grid.SetSpacing(ref.GetSpacing())
    grid.SetDirection(ref.GetDirection())
    grid.SetOrigin(ref.TransformContinuousIndexToPhysicalPoint([float(x) for x in lo]))
    return [sitk.Resample(img, grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            for img in images]
