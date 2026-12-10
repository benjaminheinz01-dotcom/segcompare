"""Web interface: upload -> background run -> result files (Flask test client, no browser)."""
import io
import time

import pytest

from segcompare import web

from test_pipeline import make_dataset


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "RESULTS", tmp_path / "ergebnisse")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(web.tempfile, "tempdir", str(uploads))   # temporary upload folders land here
    web.JOBS.clear()
    return web.app.test_client()


def files_of(folder):
    return [(io.BytesIO(p.read_bytes()), p.name) for p in sorted(folder.iterdir())]


def wait(client, job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").get_json()
        if job["state"] in ("done", "error"):
            return job
        time.sleep(0.2)
    raise AssertionError("run did not finish")


def test_bundled_mappings_are_listed(client):
    mappings = client.get("/api/mappings").get_json()
    files = [m["file"] for m in mappings]
    assert "pengwin_vs_totalsegmentator_mit_S1.json" in files
    assert mappings[0]["structures"] == ["Kreuzbein", "Hüftbein links", "Hüftbein rechts"]


def test_upload_runs_and_serves_results(client, tmp_path):
    ref_dir, test_dir, mapping = make_dataset(tmp_path)
    res = client.post("/api/jobs", content_type="multipart/form-data", data={
        "ref": files_of(ref_dir), "test": files_of(test_dir),
        "mapping_file": (io.BytesIO(mapping.read_bytes()), "zuordnung.json"),
        "tolerance": "1,0", "maps": "1", "fragments": "1"})
    assert res.status_code == 202
    body = res.get_json()
    assert body["pairs"] == ["001", "002"]                      # 003 has no AI partner

    job = wait(client, body["id"])
    assert job["state"] == "done", job["error"]
    assert set(job["files"]) == {"table", "stats", "report", "viewer", "fragments"}
    report = client.get(job["files"]["report"])
    assert report.status_code == 200 and b"Knochen" in report.data
    log = client.get(f"/api/jobs/{body['id']}").get_json()["log"]
    assert any("[1/2] Fall 001" in line for line in log)
    # only results are kept, not the uploaded segmentations
    kept = [p.name for p in (tmp_path / "ergebnisse" / body["id"]).rglob("*")]
    assert not any(n.endswith(".nii.gz") for n in kept)
    assert not any((tmp_path / "uploads").iterdir())         # temporary upload folder deleted


def test_bundled_mapping_by_name(client, tmp_path):
    ref_dir, test_dir, _ = make_dataset(tmp_path)
    res = client.post("/api/jobs", content_type="multipart/form-data", data={
        "ref": files_of(ref_dir), "test": files_of(test_dir),
        "mapping": "pengwin_vs_totalsegmentator.json"})
    assert res.status_code == 202
    assert wait(client, res.get_json()["id"])["state"] == "done"


@pytest.mark.parametrize("change, message", [
    ({"test": []}, "händische und KI"),
    ({"mapping": ""}, "Zuordnungsdatei"),
    ({"mapping": "../../README.md"}, "Zuordnungsdatei"),
    ({"tolerance": "abc"}, "keine Zahl"),
])
def test_bad_requests_are_explained(client, tmp_path, change, message):
    ref_dir, test_dir, _ = make_dataset(tmp_path)
    data = {"ref": files_of(ref_dir), "test": files_of(test_dir),
            "mapping": "pengwin_vs_totalsegmentator.json"}
    data.update(change)
    res = client.post("/api/jobs", content_type="multipart/form-data", data=data)
    assert res.status_code == 400
    assert message in res.get_json()["error"]


def test_unpaired_and_wrong_files_are_rejected(client):
    def post(ref, test):
        return client.post("/api/jobs", content_type="multipart/form-data", data={
            "ref": [(io.BytesIO(b"x"), ref)], "test": [(io.BytesIO(b"x"), test)],
            "mapping": "pengwin_vs_totalsegmentator.json"})
    assert "Kein Fall" in post("001.nii.gz", "002.nii.gz").get_json()["error"]
    assert "kein unterstütztes Format" in post("bild.png", "bild.png").get_json()["error"]


def test_result_paths_cannot_leave_the_results_folder(client):
    assert client.get("/ergebnisse/../README.md").status_code == 404
    assert client.get("/ergebnisse/abc/bericht.html").status_code == 404
    assert client.get("/api/jobs/unbekannt").status_code == 404


def test_unreadable_file_gives_a_clear_message(client):
    res = client.post("/api/jobs", content_type="multipart/form-data", data={
        "ref": [(io.BytesIO(b"kein Bild"), "001.mha")], "test": [(io.BytesIO(b"kein Bild"), "001.mha")],
        "mapping": "pengwin_vs_totalsegmentator.json"})
    job = wait(client, res.get_json()["id"])
    assert job["state"] == "error"
    assert job["error"].startswith("„001.mha“ konnte nicht gelesen werden")
