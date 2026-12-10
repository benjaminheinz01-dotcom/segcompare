"""Local web interface: drop the files in, everything else runs automatically.

Start:   .venv/bin/python -m segcompare.web
Opens:   http://127.0.0.1:8766 in the browser

The server only listens on 127.0.0.1 (this computer). Uploaded segmentations
are written to a temporary folder for the run and deleted afterwards; only the
results (tables, report, 3D view) are kept in ``ergebnisse/web/<time>/``.

API
  GET  /api/mappings              -> bundled mapping files with their structures
  POST /api/jobs                  -> start a run (form: ref, test files, mapping, options)
  GET  /api/jobs/<id>             -> state, log lines and result links of a run
  GET  /ergebnisse/<id>/<file>    -> a result file (report, 3D view, CSV)
"""
import argparse
import contextlib
import io
import json
import re
import shutil
import tempfile
import threading
import time
import traceback
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # plots are drawn in a background thread: no GUI backend

from flask import Flask, abort, jsonify, request, send_from_directory  # noqa: E402
from werkzeug.utils import secure_filename  # noqa: E402

from .cli import run  # noqa: E402
from .compare import case_id  # noqa: E402
from .labels import ReadError, load_mapping  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "webstatic"
MAPPINGS = ROOT / "mappings"
RESULTS = ROOT / "ergebnisse" / "web"
EXTENSIONS = (".nii", ".nii.gz", ".mha", ".nrrd")
MAX_UPLOAD_GB = 8
PORT = 8766

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_GB * 1024 ** 3

JOBS: Dict[str, dict] = {}
RUN_LOCK = threading.Lock()   # one run at a time (it uses all CPU and a lot of memory)
JOB_ID = re.compile(r"^[0-9_-]+$")


class InputError(Exception):
    """Problem with the request (missing files, wrong format) -> HTTP 400."""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def mapping_info(path: Path) -> dict:
    """Name and structures of a mapping file, for the selection list."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"file": path.name, "name": data.get("name", path.stem),
            "structures": list(data.get("structures", {}))}


def save_uploads(files, target: Path) -> List[str]:
    """Write uploaded segmentations into ``target``; returns their case ids."""
    target.mkdir(parents=True)
    cases = []
    for f in files:
        name = secure_filename(f.filename or "")
        if not name.lower().endswith(EXTENSIONS):
            raise InputError(f"„{f.filename}“ ist kein unterstütztes Format "
                             f"({', '.join(EXTENSIONS)}).")
        if (target / name).exists():
            raise InputError(f"„{name}“ kommt doppelt vor.")
        f.save(target / name)
        cases.append(case_id(target / name))
    return cases


def read_mapping(tmp: Path):
    """The chosen mapping: one of the bundled files or an uploaded JSON."""
    uploaded = request.files.get("mapping_file")
    if uploaded and uploaded.filename:
        path = tmp / "zuordnung.json"
        uploaded.save(path)
    else:
        name = request.form.get("mapping", "")
        path = MAPPINGS / Path(name).name          # no paths outside mappings/
        if not name or not path.is_file():
            raise InputError("Bitte eine Zuordnungsdatei wählen.")
    try:
        return load_mapping(path)
    except (ValueError, KeyError, TypeError) as e:
        raise InputError(f"Die Zuordnungsdatei ist ungültig: {e}")


def number(field: str, default: float) -> float:
    text = request.form.get(field, "").strip().replace(",", ".")
    try:
        return float(text) if text else default
    except ValueError:
        raise InputError(f"„{text}“ ist keine Zahl.")


class _LogWriter(io.TextIOBase):
    """Collects printed lines of a run so the browser can show them."""

    def __init__(self, job: dict):
        self.job, self.buffer = job, ""

    def write(self, text: str) -> int:
        self.buffer += text
        *lines, self.buffer = self.buffer.split("\n")
        self.job["log"].extend(lines)
        return len(text)


def _run_job(job: dict, tmp: Path, mapping, options: dict) -> None:
    out = RESULTS / job["id"]
    log = _LogWriter(job)
    final = {"state": "error"}
    try:
        with RUN_LOCK, contextlib.redirect_stdout(log):
            job["state"] = "running"
            files = run(tmp / "haendisch", tmp / "ki", mapping, out, options["tolerance"],
                        options["maps"], options["fragments"], options["min_fragment_ml"])
        if files is None:
            raise InputError("Keine passenden Fallpaare gefunden (gleicher Dateiname in beiden Gruppen?).")
        final = {"state": "done", "folder": str(out),
                 "files": {kind: f"/ergebnisse/{job['id']}/{p.name}" for kind, p in files.items()}}
    except Exception as e:  # shown in the browser instead of a silent hang
        final["error"] = str(e) if isinstance(e, (InputError, ReadError)) else f"{type(e).__name__}: {e}"
        job["log"].append(traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)    # uploaded segmentations are not kept
        job["seconds"] = round(time.time() - job["started"], 1)
        job.update(final)                         # "done" only once the uploads are gone


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:name>")
def static_file(name):
    return send_from_directory(STATIC, name)


@app.get("/api/mappings")
def mappings():
    return jsonify([mapping_info(p) for p in sorted(MAPPINGS.glob("*.json"))])


@app.post("/api/jobs")
def start_job():
    if RUN_LOCK.locked():
        return jsonify(error="Es läuft schon eine Auswertung. Bitte warten, bis sie fertig ist."), 409
    tmp = Path(tempfile.mkdtemp(prefix="segcompare_"))
    try:
        ref_cases = save_uploads(request.files.getlist("ref"), tmp / "haendisch")
        test_cases = save_uploads(request.files.getlist("test"), tmp / "ki")
        if not ref_cases or not test_cases:
            raise InputError("Bitte händische und KI-Segmentierungen hinzufügen.")
        pairs = sorted(set(ref_cases) & set(test_cases))
        if not pairs:
            raise InputError("Kein Fall kommt in beiden Gruppen vor. Gleicher Dateiname = gleicher Fall, "
                             "z. B. 004.mha händisch und 004.mha KI.")
        mapping = read_mapping(tmp)
        options = {"tolerance": number("tolerance", 1.0),
                   "min_fragment_ml": number("min_fragment_ml", 0.1),
                   "maps": request.form.get("maps") == "1",
                   "fragments": request.form.get("fragments") == "1"}
        if options["tolerance"] <= 0:
            raise InputError("Die Toleranz muss größer als 0 sein.")
    except InputError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        return jsonify(error=str(e)), 400

    job_id = time.strftime("%Y-%m-%d_%H-%M-%S")
    while job_id in JOBS or (RESULTS / job_id).exists():
        job_id += "_2"
    job = {"id": job_id, "state": "queued", "log": [], "files": {}, "error": None,
           "pairs": pairs, "started": time.time(), "mapping": mapping.name}
    JOBS[job_id] = job
    threading.Thread(target=_run_job, args=(job, tmp, mapping, options), daemon=True).start()
    return jsonify(id=job_id, pairs=pairs), 202


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = JOBS.get(job_id)
    if job is None:
        abort(404)
    since = request.args.get("since", default=0, type=int)
    body = {k: v for k, v in job.items() if k not in ("log", "started")}
    body.update(log=job["log"][since:], log_total=len(job["log"]),
                seconds=job.get("seconds", round(time.time() - job["started"], 1)))
    return jsonify(body)


@app.get("/ergebnisse/<job_id>/<path:name>")
def result_file(job_id, name):
    if not JOB_ID.match(job_id):
        abort(404)
    return send_from_directory(RESULTS / job_id, name)


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(prog="segcompare.web", description="Weboberfläche für segcompare")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true", help="Browser nicht automatisch öffnen")
    args = ap.parse_args(argv)
    url = f"http://127.0.0.1:{args.port}"
    print(f"segcompare läuft auf {url}  (beenden mit ctrl+C)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
