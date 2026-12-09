"""End-to-end: label files on disk -> CLI -> CSV, HTML report and deviation maps."""
import json

import numpy as np
import SimpleITK as sitk
import trimesh

from segcompare.cli import main
from segcompare.compare import pair_cases

from test_metrics import sphere

SPACING = (0.5, 0.5, 0.5)


def write_labels(path, array, spacing=SPACING, origin=(0.0, 0.0, 0.0)):
    img = sitk.GetImageFromArray(array.astype(np.uint8))
    img.SetSpacing(tuple(spacing[::-1]))
    img.SetOrigin(origin)
    sitk.WriteImage(img, str(path))


def fractured_case():
    """Manual: a 'bone' split into two fragments (labels 11 and 12).
    AI: the same bone as one label (77), 1 mm too large."""
    ref = np.zeros(sphere(20).shape, np.uint8)
    bone = sphere(20)
    half = np.zeros_like(bone)
    half[:, :, : bone.shape[2] // 2] = True
    ref[bone & half] = 11
    ref[bone & ~half] = 12
    test = np.where(sphere(21), 77, 0)
    return ref, test


def make_dataset(tmp_path):
    ref_dir, test_dir = tmp_path / "haendisch", tmp_path / "ki"
    ref_dir.mkdir()
    test_dir.mkdir()
    ref, test = fractured_case()
    for case in ("001", "002"):
        write_labels(ref_dir / f"{case}.nii.gz", ref)
        write_labels(test_dir / f"{case}.nii.gz", test)
    write_labels(ref_dir / "003.nii.gz", ref)                   # AI result missing
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"name": "Test", "structures": {
        "Knochen": {"reference": [11, 12], "test": [77]},
        "Fehlt": {"reference": [99], "test": [98]},
    }}), encoding="utf-8")
    return ref_dir, test_dir, mapping


def test_cases_are_paired_by_filename(tmp_path):
    ref_dir, test_dir, _ = make_dataset(tmp_path)
    pairs, warnings = pair_cases(ref_dir, test_dir)
    assert [p[0] for p in pairs] == ["001", "002"]
    assert any("003" in w for w in warnings)


def test_cli_writes_table_report_and_maps(tmp_path, capsys):
    ref_dir, test_dir, mapping = make_dataset(tmp_path)
    out = tmp_path / "ergebnisse"
    code = main(["--ref", str(ref_dir), "--test", str(test_dir), "--mapping", str(mapping),
                 "--out", str(out), "--tolerance", "1,5", "--maps"])
    assert code == 0
    lines = (out / "ergebnisse.csv").read_text(encoding="utf-8-sig").splitlines()
    assert lines[0].startswith("Fall;Struktur;Dice")
    knochen = [l for l in lines if ";Knochen;" in l]
    assert len(knochen) == 2
    dice = float(knochen[0].split(";")[2].replace(",", "."))
    assert 0.90 < dice < 0.95                                    # fragments were merged correctly
    assert "in beiden leer" in (out / "ergebnisse.csv").read_text(encoding="utf-8-sig")
    assert "<img" in (out / "bericht.html").read_text(encoding="utf-8")

    ply = out / "abweichungskarten" / "001_knochen_abweichung.ply"
    mesh = trimesh.load(str(ply), process=False)
    colors = mesh.visual.vertex_colors[:, :3].astype(int)
    assert (colors[:, 0] > colors[:, 2]).mean() > 0.95           # mostly red = AI too large
    assert "Knochen" in capsys.readouterr().out


def test_different_voxel_grid_is_resampled(tmp_path):
    ref_dir, test_dir, mapping = make_dataset(tmp_path)
    _, test = fractured_case()
    write_labels(test_dir / "001.nii.gz", test[::2, ::2, ::2], spacing=(1.0, 1.0, 1.0),
                 origin=(0.25, 0.25, 0.25))
    code = main(["--ref", str(ref_dir / "001.nii.gz"), "--test", str(test_dir / "001.nii.gz"),
                 "--mapping", str(mapping), "--out", str(tmp_path / "e")])
    assert code == 0
    assert "angeglichen" in (tmp_path / "e" / "bericht.html").read_text(encoding="utf-8")


def test_cli_writes_self_contained_3d_view(tmp_path):
    ref_dir, test_dir, mapping = make_dataset(tmp_path)
    out = tmp_path / "ergebnisse"
    assert main(["--ref", str(ref_dir), "--test", str(test_dir), "--mapping", str(mapping),
                 "--out", str(out), "--maps"]) == 0
    page = (out / "ansicht_3d.html").read_text(encoding="utf-8")
    assert "data:text/javascript;base64," in page               # three.js embedded, works offline
    data = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    assert [(d["case"], d["structure"]) for d in data] == [("001", "Knochen"), ("002", "Knochen")]
    assert data[0]["metrics"]["Dice"].startswith("0,9")          # metrics taken from ergebnisse.csv
    s = data[0]["stats"]
    assert 0.8 < s["mean"] < 1.5 and s["smaller"] == 0           # AI ~1 mm too large everywhere
    assert abs(s["within1"] + s["larger"] + s["smaller"] - 1) < 1e-6
    assert 'href="ansicht_3d.html"' in (out / "bericht.html").read_text(encoding="utf-8")


def test_mirrored_image_gives_outward_facing_mesh(tmp_path):
    from segcompare.compare import deviation_map
    ref, test = sphere(20), sphere(21)
    plain = deviation_map(ref, test, SPACING, tmp_path / "a.ply")
    mirrored = deviation_map(ref, test, SPACING, tmp_path / "b.ply", signs=(-1.0, 1.0, 1.0))
    assert np.allclose(mirrored.vertices[:, 0], -plain.vertices[:, 0])
    assert mirrored.volume > 0 and plain.volume > 0                # faces still point outwards


def test_statistics_in_report_and_comparison_of_two_runs(tmp_path):
    from segcompare.vergleich import main as vergleich
    ref_dir, test_dir, mapping = make_dataset(tmp_path)
    out = tmp_path / "ergebnisse"
    assert main(["--ref", str(ref_dir), "--test", str(test_dir), "--mapping", str(mapping), "--out", str(out)]) == 0
    stats = (out / "statistik.csv").read_text(encoding="utf-8-sig")
    assert "Knochen;ml;2;" in stats and "zu wenige Fälle" in stats
    assert "Bland-Altman" in (out / "bericht.html").read_text(encoding="utf-8")

    assert vergleich([str(out), str(out), "--out", str(tmp_path / "vgl")]) == 0
    assert "Wilcoxon" in (tmp_path / "vgl" / "vergleich.html").read_text(encoding="utf-8")
