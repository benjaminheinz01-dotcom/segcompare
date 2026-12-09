"""Prepare the NCI IDC "AIMI annotations" for segcompare.

Source: Zenodo 10.5281/zenodo.13244892 (CC BY 4.0). Each task zip holds the AI
segmentations (ai-segmentations-dcm), the corrections of a reviewer for about
10 % of them (qa-segmentations-dcm) and qa-results.csv that links both.

For every row with a corrected segmentation this writes

    <out>/<task>/<radiologe|laie>/korrigiert/<case>.nii.gz   (reference)
    <out>/<task>/<radiologe|laie>/ki/<case>.nii.gz           (AI, same grid)
    <out>/<task>/mapping.json

Important: "korrigiert" is the AI result edited by a human, not an independent
manual segmentation. Cases the reviewer accepted unchanged have no corrected
file and are therefore not part of this comparison (listed in uebersicht.csv).

Usage: python scripts/aimi_prepare.py daten/aimi/roh daten/aimi/nifti
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segcompare.dicomseg import read_seg, to_label_images  # noqa: E402

# Segment label -> (number in the volume, German name, is organ). Organs get low
# numbers, lesions high ones, so a lesion inside its organ keeps its own label.
LABELS = {
    "Kidney": (1, "Niere", True), "Liver": (2, "Leber", True), "Lung": (3, "Lunge", True),
    "Prostate": (4, "Prostata", True), "Breast": (5, "Brust", True),
    "Breast Fibroglandular Tissue": (6, "Drüsengewebe", False),
    "Edema": (10, "Ödem", False), "Necrosis": (11, "Nekrose", False),
    "Enhancing Lesion": (12, "Anreichernder Tumor", False),
    "Cyst": (20, "Zyste", False), "Nodule": (21, "Rundherd", False), "Mass": (22, "Tumor/Läsion", False),
    "FDG-Avid Tumor": (23, "FDG-Tumor", False),
}
NUMBERS = {k: v[0] for k, v in LABELS.items()}


def reviewer_kind(row: dict) -> str:
    who = (row.get("Reviewer") or Path(row["CorrectedSegmentation"]).name.split("_")[0]).lower()
    return "laie" if who.startswith("ne") else "radiologe"


def case_name(row: dict) -> str:
    pid = (row.get("PatientID") or "fall").replace(" ", "-")
    series = row.get("SeriesInstanceUID") or row.get("PTSeriesInstanceUID") or row.get("StudyInstanceUID", "")
    return f"{pid}_{series[-6:]}"


def convert(job):
    ai_path, qa_path, out_ai, out_ref = job
    try:
        ai, qa = read_seg(ai_path), read_seg(qa_path)
        img_ref, img_ai = to_label_images([qa, ai], NUMBERS)
        out_ai.parent.mkdir(parents=True, exist_ok=True)
        out_ref.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(img_ref, str(out_ref), useCompression=True)
        sitk.WriteImage(img_ai, str(out_ai), useCompression=True)
        return None, set(ai.segments.values()) | set(qa.segments.values())
    except Exception as e:  # one broken file must not stop the batch
        return f"{qa_path.name}: {e}", set()


def mapping_for(task: str, present: set) -> dict:
    """Each organ incl. its lesions, the whole tumour (brain), and every label alone."""
    known = [l for l in LABELS if l in present]
    organs = [l for l in known if LABELS[l][2]]
    lesions = [l for l in known if not LABELS[l][2] and l != "Breast Fibroglandular Tissue"]
    structures = {}
    for organ in organs:
        inside = [organ] + (["Breast Fibroglandular Tissue"] if organ == "Breast" and "Breast Fibroglandular Tissue" in known else []) + lesions
        name = LABELS[organ][1] + (" (inkl. Läsionen)" if lesions else "")
        structures[name] = [NUMBERS[l] for l in inside]
    if not organs and len(lesions) > 1:
        structures["Tumor gesamt"] = [NUMBERS[l] for l in lesions]
    for l in known:
        if LABELS[l][2] and not lesions:
            continue                                   # already listed as organ
        name = LABELS[l][1] + (" (ohne Läsionen)" if LABELS[l][2] else "")
        structures.setdefault(name, [NUMBERS[l]])
    return {"name": f"AIMI {task}: korrigiert (Referenz) vs. KI",
            "structures": {k: {"reference": v, "test": v} for k, v in structures.items()}}


def main(src: Path, out: Path) -> int:
    jobs, overview, tasks = [], [], {}
    for task_dir in sorted(p for p in src.iterdir() if (p / "qa-results.csv").exists()):
        task = task_dir.name
        with (task_dir / "qa-results.csv").open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        corrected = [r for r in rows if r.get("CorrectedSegmentation")]
        reviewed = [r for r in rows if str(r.get("Validation", "")).lower() == "true" or r.get("LikertScore")]
        seen = Counter()
        for r in corrected:
            kind = reviewer_kind(r)
            name = case_name(r)
            seen[(kind, name)] += 1
            if seen[(kind, name)] > 1:
                name += f"_r{seen[(kind, name)]}"     # same scan corrected twice by the same kind of reviewer
            base = out / task / kind
            jobs.append((task_dir / "ai-segmentations-dcm" / Path(r["AISegmentation"]).name,
                         task_dir / "qa-segmentations-dcm" / Path(r["CorrectedSegmentation"]).name,
                         base / "ki" / f"{name}.nii.gz", base / "korrigiert" / f"{name}.nii.gz"))
            tasks.setdefault(task, set())
        kinds = Counter(reviewer_kind(r) for r in corrected)
        overview.append([task, len(rows), len(reviewed), len(corrected), kinds["radiologe"], kinds["laie"]])

    print(f"{len(jobs)} Paare werden umgewandelt …")
    problems, labels = [], defaultdict(set)
    with ProcessPoolExecutor() as pool:
        for job, (err, found) in zip(jobs, pool.map(convert, jobs, chunksize=4)):
            task = job[2].parents[2].name
            if err:
                problems.append([task, err])
            labels[task] |= found
    for task, present in labels.items():
        (out / task).mkdir(parents=True, exist_ok=True)
        (out / task / "mapping.json").write_text(json.dumps(mapping_for(task, present), ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    with (out / "uebersicht.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["Aufgabe", "KI-Segmentierungen", "geprüft", "korrigiert (Paare)", "davon Radiologe", "davon Laie"])
        w.writerows(overview)
    with (out / "probleme.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh, delimiter=";").writerows([["Aufgabe", "Fehler"]] + problems)
    print(f"fertig: {len(jobs) - len(problems)} umgewandelt, {len(problems)} Probleme (siehe probleme.csv)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
