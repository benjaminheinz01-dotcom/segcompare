"""Run segcompare on every task / reviewer group prepared by aimi_prepare.py.

Usage: python scripts/aimi_run.py daten/aimi/nifti ergebnisse/aimi
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segcompare.cli import main as segcompare  # noqa: E402


def main(src: Path, out: Path) -> int:
    for group in sorted(src.glob("*/*/korrigiert")):
        task, kind = group.parent.parent.name, group.parent.name
        print(f"\n===== {task} / {kind} =====", flush=True)
        segcompare(["--ref", str(group), "--test", str(group.parent / "ki"),
                    "--mapping", str(group.parent.parent / "mapping.json"),
                    "--out", str(out / task / kind)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
