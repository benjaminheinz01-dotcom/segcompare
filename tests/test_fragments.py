"""Fragment level with hand-made blocks whose correct answer is obvious.

Grid: 1 mm voxels, so 1000 voxels = 1 ml. "Bone" = a large block (label 11)
next to a small fragment (label 12) that touches it along a fracture line.
"""
import json

import numpy as np

from segcompare.cli import main
from segcompare.fragments import compare_fragments, instances

VOXEL_ML = 0.001


def bone():
    ref = np.zeros((30, 30, 40), np.uint8)
    ref[5:25, 5:25, 5:25] = 11          # main piece, 8 ml
    ref[5:25, 5:25, 25:32] = 12         # fragment, 2.8 ml, touches the main piece
    return ref


def run(test, mode="components", min_ml=0.1, test_labels=(77,)):
    return compare_fragments("001", "Knochen", bone(), test, [11, 12], list(test_labels), VOXEL_ML,
                             mode, min_ml)


def status(results):
    return {r.fragment: r.status for r in results}


def test_ai_that_labels_fragments_separates_them():
    test = np.where(bone() == 11, 77, np.where(bone() == 12, 78, 0)).astype(np.uint8)
    results, summary = run(test, mode="labels", test_labels=(77, 78))
    assert status(results) == {11: "getrennt erkannt", 12: "getrennt erkannt"}
    assert summary.f1 == 1.0
    assert results[1].iou == 1.0


def test_whole_bone_ai_merges_touching_fragment():
    """Typical for TotalSegmentator: one blob, the fracture line is not seen."""
    test = np.where(bone() > 0, 77, 0).astype(np.uint8)
    results, summary = run(test)
    assert status(results) == {11: "getrennt erkannt", 12: "verschmolzen"}
    assert results[1].coverage == 1.0                 # fully covered - Dice would look fine
    assert summary.f1 == 2 / 3


def test_fragment_outside_ai_mask_is_missed():
    test = np.where(bone() == 11, 77, 0).astype(np.uint8)
    results, _ = run(test)
    assert status(results)[12] == "übersehen"


def test_separated_by_a_gap_counts_as_separate_piece():
    test = np.where(bone() > 0, 77, 0).astype(np.uint8)
    test[:, :, 25] = 0                                 # AI leaves a 1-mm fracture gap
    results, _ = run(test)
    assert status(results) == {11: "getrennt erkannt", 12: "getrennt erkannt"}


def test_split_fragment_is_incomplete():
    test = np.where(bone() == 11, 77, 0).astype(np.uint8)
    test[5:25, 5:25, 26:32] = 77
    test[5:25, 5:25, 28] = 0                           # fragment cut in two, neither half > 0.5 IoU
    test[:, :, 25] = 0
    results, _ = run(test)
    assert status(results)[12] == "unvollständig"


def test_extra_piece_and_noise():
    test = np.where(bone() > 0, 77, 0).astype(np.uint8)
    test[:, :, 25] = 0
    test[0:3, 0:3, 36:40] = 77                         # 0.036 ml: noise, ignored
    test[26:30, 26:30, 33:40] = 77                     # 0.112 ml: extra piece outside the bone
    results, summary = run(test)
    assert summary.separated == 2
    assert summary.extra == 1
    assert summary.n_test == 3
    assert summary.f1 == 4 / 5


def test_components_ignore_small_pieces():
    mask = np.zeros((10, 10, 10), np.uint8)
    mask[0:5, 0:5, 0:5] = 1                            # 125 voxels
    mask[8, 8, 8] = 1                                  # 1 voxel
    assert instances(mask, [1], "components", voxel_ml=1.0, min_ml=10).max() == 1
    assert instances(mask, [1], "components", voxel_ml=1.0, min_ml=0).max() == 2


def test_cli_writes_fragment_table(tmp_path):
    import SimpleITK as sitk
    (tmp_path / "h").mkdir()
    (tmp_path / "k").mkdir()
    for folder, arr in (("h", bone()), ("k", np.where(bone() > 0, 77, 0).astype(np.uint8))):
        sitk.WriteImage(sitk.GetImageFromArray(arr), str(tmp_path / folder / "001.nii.gz"))
    mapping = tmp_path / "m.json"
    mapping.write_text(json.dumps({"name": "T", "structures": {
        "Knochen": {"reference": [11, 12], "test": [77]}}}), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["--ref", str(tmp_path / "h"), "--test", str(tmp_path / "k"), "--mapping", str(mapping),
                 "--out", str(out), "--fragments"]) == 0
    table = (out / "fragmente.csv").read_text(encoding="utf-8-sig")
    assert "001;Knochen;12;2,8;100;" in table and table.strip().endswith("verschmolzen")
    assert "Fragment-Ebene" in (out / "bericht.html").read_text(encoding="utf-8")
