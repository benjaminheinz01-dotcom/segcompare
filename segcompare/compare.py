"""Compare manual and AI segmentations case by case, structure by structure."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import trimesh
from skimage.measure import marching_cubes

from .fragments import compare_fragments
from .labels import LabelMap, Mapping, load_labelmap, resample_like, same_geometry, select
from .metrics import compare_masks, crop_to_union, signed_distance

# Colour scale of the deviation map: AI surface lies ... (mm)
DEVIATION_RANGE_MM = 2.0


@dataclass
class Row:
    """One line of the results table."""

    case: str
    structure: str
    metrics: Dict[str, object]


def case_id(path: Path) -> str:
    """'004.nii.gz' -> '004', 'case_12_seg.mha' -> 'case_12_seg'."""
    return path.name.split(".")[0]


def pair_cases(ref_dir: Path, test_dir: Path) -> Tuple[List[Tuple[str, Path, Path]], List[str]]:
    """Match files with the same case id. Returns (pairs, warnings)."""
    exts = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd")
    collect = lambda d: {case_id(p): p for p in sorted(d.iterdir())
                         if p.is_file() and p.name.endswith(exts)}
    refs, tests = collect(ref_dir), collect(test_dir)
    pairs = [(c, refs[c], tests[c]) for c in sorted(refs) if c in tests]
    warnings = [f"Fall {c}: keine KI-Segmentierung gefunden" for c in sorted(set(refs) - set(tests))]
    warnings += [f"Fall {c}: keine händische Segmentierung gefunden" for c in sorted(set(tests) - set(refs))]
    return pairs, warnings


def compare_case(case: str, ref_path: Path, test_path: Path, mapping: Mapping,
                 tolerance_mm: float = 1.0, deviation_dir: Optional[Path] = None,
                 fragments: Optional[list] = None, min_fragment_ml: float = 0.1) -> Tuple[List[Row], List[str]]:
    """All structures of one case. Optionally writes deviation maps (PLY).

    If ``fragments`` is a list, the fragment comparison is run as well and its
    ``(results, summary)`` per structure is appended to that list.
    """
    ref = load_labelmap(ref_path)
    test = load_labelmap(test_path)
    notes = []
    if not same_geometry(ref, test):
        test = resample_like(test, ref)
        notes.append(f"Fall {case}: KI-Segmentierung lag auf anderem Voxelgitter und wurde angeglichen")

    rows = []
    for name, labels in mapping.structures.items():
        m_ref = select(ref, labels["reference"])
        m_test = select(test, labels["test"])
        result = compare_masks(m_ref, m_test, ref.spacing, tolerance_mm)
        rows.append(Row(case, name, result.as_dict()))
        if fragments is not None:
            voxel_ml = float(np.prod(ref.spacing)) / 1000.0
            fragments.append(compare_fragments(case, name, ref.array, test.array, labels["reference"],
                                               labels["test"], voxel_ml, mapping.test_fragments,
                                               min_fragment_ml))
        if deviation_dir is not None and m_ref.any() and m_test.any():
            target = deviation_dir / f"{case}_{_slug(name)}_abweichung.ply"
            deviation_map(m_ref, m_test, ref.spacing, target, axis_signs(ref))
    return rows, notes


def compare_folders(ref_dir: Path, test_dir: Path, mapping: Mapping, tolerance_mm: float = 1.0,
                    deviation_dir: Optional[Path] = None, progress=print, fragments: Optional[list] = None,
                    min_fragment_ml: float = 0.1) -> Tuple[List[Row], List[str]]:
    pairs, notes = pair_cases(ref_dir, test_dir)
    rows: List[Row] = []
    for i, (case, ref_path, test_path) in enumerate(pairs, 1):
        progress(f"[{i}/{len(pairs)}] Fall {case} …")
        case_rows, case_notes = compare_case(case, ref_path, test_path, mapping, tolerance_mm,
                                              deviation_dir, fragments, min_fragment_ml)
        rows += case_rows
        notes += case_notes
    return rows, notes


def axis_signs(labelmap: LabelMap) -> Tuple[float, float, float]:
    """+1/-1 per axis (x, y, z) so that the mesh is in patient coordinates (LPS:
    +x = patient left, +y = back, +z = head), even if the image is stored
    mirrored. Without this the "front" view could show the bone from behind."""
    if labelmap.image is None:
        return (1.0, 1.0, 1.0)
    d = np.asarray(labelmap.image.GetDirection(), float).reshape(3, 3)
    return tuple(float(np.sign(d[i, i]) or 1.0) for i in range(3))


def deviation_map(ref: np.ndarray, test: np.ndarray, spacing, target: Path,
                  signs: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> trimesh.Trimesh:
    """Surface of the AI segmentation, coloured by its distance to the manual one.

    Blue  = AI surface lies inside the manual one (AI too small there),
    white = agreement, red = AI surface lies outside (AI too large there).
    Saved as PLY with vertex colours; the distance in mm is kept as a
    per-vertex value as well, so other tools can re-colour it.
    """
    ref_c, test_c = crop_to_union(ref, test, margin=3)
    sdf = signed_distance(ref_c, spacing)
    verts, faces, _, _ = marching_cubes(np.pad(test_c, 1).astype(np.uint8), 0.5)
    verts -= 1                                                    # undo padding (voxel units)
    # Light smoothing removes the voxel "staircase", which otherwise shows up
    # as alternating colour stripes (the steps are up to half a voxel off).
    mesh = trimesh.Trimesh((verts * np.asarray(spacing))[:, ::-1], faces, process=False)  # outward normals
    trimesh.smoothing.filter_taubin(mesh, iterations=10)
    # Trilinear lookup of the signed distance at every (smoothed) vertex.
    from scipy.ndimage import map_coordinates
    voxel_pos = mesh.vertices[:, ::-1] / np.asarray(spacing)
    dist = map_coordinates(sdf, voxel_pos.T, order=1, mode="nearest")
    flip = np.asarray(signs, float)
    if (flip < 0).any():
        mesh.vertices = mesh.vertices * flip
        if (flip < 0).sum() % 2:                                  # a mirror turns the faces inside out
            mesh.faces = mesh.faces[:, ::-1]
    mesh.visual.vertex_colors = _diverging(dist)
    mesh.vertex_attributes["abweichung_mm"] = dist.astype(np.float32)
    target.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(target))
    return mesh


def _diverging(dist: np.ndarray) -> np.ndarray:
    """Blue - white - red colours for distances in [-range, +range] mm."""
    t = np.clip(dist / DEVIATION_RANGE_MM, -1, 1)
    white = np.array([245, 245, 245], float)
    red, blue = np.array([215, 48, 39], float), np.array([49, 104, 189], float)
    out = np.where(t[:, None] > 0, white + (red - white) * t[:, None], white + (blue - white) * (-t[:, None]))
    rgba = np.concatenate([out, np.full((len(t), 1), 255.0)], axis=1)
    return rgba.astype(np.uint8)


def _slug(text: str) -> str:
    table = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", " ": "-"})
    return "".join(ch for ch in text.lower().translate(table) if ch.isalnum() or ch == "-")


def rows_for(rows: Iterable[Row], structure: str) -> List[Row]:
    return [r for r in rows if r.structure == structure]
