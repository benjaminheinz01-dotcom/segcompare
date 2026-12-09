"""Run TotalSegmentator on every CT in a folder (pelvis bones only).

Usage:
    python scripts/run_totalsegmentator.py daten/pengwin/ct daten/pengwin/ki [--fast]

Writes one multi-label NIfTI per case (sacrum = 25, vertebrae_S1 = 26,
hip_left = 77, hip_right = 78 in TotalSegmentator's "total" task) and a timing log, so the
runtime can be reported in the thesis as well.
"""
import argparse
import csv
import tempfile
import time
from pathlib import Path

import SimpleITK as sitk
from totalsegmentator.python_api import totalsegmentator

# vertebrae_S1 is a separate class in TotalSegmentator, but part of the
# sacrum in most manual segmentations (e.g. PENGWIN) - so we request it too.
ROI = ["sacrum", "vertebrae_S1", "hip_left", "hip_right"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ct_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--fast", action="store_true", help="3-mm model (quicker, coarser)")
    ap.add_argument("--device", default="mps", help="mps (Apple GPU), cpu or gpu")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    log = args.out_dir / "laufzeiten.csv"
    with log.open("a", newline="") as fh:
        writer = csv.writer(fh)
        for ct in sorted(args.ct_dir.glob("*.mha")) + sorted(args.ct_dir.glob("*.nii*")):
            case = ct.name.split(".")[0]
            target = args.out_dir / f"{case}.nii.gz"
            if target.exists():
                print(f"{case}: schon vorhanden, übersprungen")
                continue
            with tempfile.TemporaryDirectory() as tmp:
                src = ct
                if ct.suffix == ".mha":   # TotalSegmentator wants NIfTI
                    src = Path(tmp) / f"{case}.nii.gz"
                    sitk.WriteImage(sitk.ReadImage(str(ct)), str(src))
                start = time.time()
                totalsegmentator(str(src), str(target), ml=True, roi_subset=ROI,
                                 fast=args.fast, device=args.device, quiet=True)
                seconds = time.time() - start
            writer.writerow([case, "fast" if args.fast else "normal", args.device, f"{seconds:.0f}"])
            fh.flush()
            print(f"{case}: fertig in {seconds:.0f} s -> {target}")


if __name__ == "__main__":
    main()
