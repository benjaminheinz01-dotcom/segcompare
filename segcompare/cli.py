"""Command line: compare a folder (or a single file) of manual vs. AI segmentations."""
import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

from .compare import compare_case, compare_folders, case_id
from .labels import load_mapping
from .report import (print_fragment_summary, print_summary, write_csv, write_fragment_csv,
                     write_html)
from .stats_report import print_stats, write_stats_csv
from .viewer import write_viewer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="segcompare",
        description="Vergleicht händische (Referenz) mit KI-Segmentierungen desselben CTs.")
    ap.add_argument("--ref", type=Path, required=True, help="Ordner oder Datei mit händischen Segmentierungen")
    ap.add_argument("--test", type=Path, required=True, help="Ordner oder Datei mit KI-Segmentierungen")
    ap.add_argument("--mapping", type=Path, required=True, help="JSON: welche Labels zu welcher Struktur gehören")
    ap.add_argument("--out", type=Path, default=Path("ergebnisse"), help="Ausgabeordner (Standard: ergebnisse)")
    ap.add_argument("--tolerance", type=lambda s: float(s.replace(",", ".")), default=1.0,
                    help="Toleranz für den Oberflächen-Dice in mm (Standard 1,0)")
    ap.add_argument("--maps", action="store_true",
                    help="farbige 3D-Abweichungskarten (PLY) und drehbare 3D-Ansicht (ansicht_3d.html) erzeugen")
    ap.add_argument("--fragments", action="store_true",
                    help="Fragment-Ebene: erkennt die KI jedes Bruchstück und hält es getrennt? (fragmente.csv)")
    ap.add_argument("--min-fragment-ml", type=lambda s: float(s.replace(",", ".")), default=0.1,
                    help="KI-Teile unter diesem Volumen gelten als Rauschen (Standard 0,1 ml)")
    args = ap.parse_args(argv)

    for p in (args.ref, args.test, args.mapping):
        if not p.exists():
            print(f"Nicht gefunden: {p}", file=sys.stderr)
            return 2
    result = run(args.ref, args.test, load_mapping(args.mapping), args.out, args.tolerance,
                 args.maps, args.fragments, args.min_fragment_ml)
    if result is None:
        print("Keine passenden Fallpaare gefunden (gleicher Dateiname in beiden Ordnern?).", file=sys.stderr)
        return 2
    return 0


def run(ref: Path, test: Path, mapping, out: Path, tolerance: float = 1.0, maps: bool = False,
        with_fragments: bool = False, min_fragment_ml: float = 0.1, progress=print) -> Optional[Dict[str, Path]]:
    """The whole evaluation: compare, write tables, report and 3D view, print a summary.

    Shared by the command line and the web interface. Returns the written
    files by kind (``table``, ``stats``, ``report``, ``fragments``, ``viewer``),
    or None if no case pairs were found.
    """
    maps_dir = out / "abweichungskarten" if maps else None
    fragments = [] if with_fragments else None

    if ref.is_dir():
        rows, notes = compare_folders(ref, test, mapping, tolerance, maps_dir, progress=progress,
                                      fragments=fragments, min_fragment_ml=min_fragment_ml)
    else:
        rows, notes = compare_case(case_id(ref), ref, test, mapping, tolerance, maps_dir,
                                   fragments, min_fragment_ml)
    if not rows:
        return None

    files = {"table": out / "ergebnisse.csv", "stats": out / "statistik.csv", "report": out / "bericht.html"}
    write_csv(rows, files["table"])
    write_stats_csv(rows, files["stats"])
    viewer = ""
    if maps_dir and any(maps_dir.glob("*_abweichung.ply")):
        progress("3D-Ansicht wird erstellt …")
        files["viewer"] = out / "ansicht_3d.html"
        write_viewer(maps_dir, files["viewer"], f"Abweichungskarten – {mapping.name}", files["table"])
        viewer = files["viewer"].name
    if fragments is not None:
        files["fragments"] = out / "fragmente.csv"
        write_fragment_csv(fragments, files["fragments"])
    write_html(rows, files["report"], mapping.name, tolerance, notes, viewer, fragments)
    print_summary(rows, tolerance)
    print_stats(rows)
    if fragments is not None:
        print_fragment_summary(fragments)
    for n in notes:
        print(f"Hinweis: {n}")
    print(f"\nTabelle: {files['table']}\nStatistik: {files['stats']}\nBericht: {files['report']}")
    if fragments is not None:
        print(f"Fragmente: {files['fragments']}")
    if maps_dir:
        print(f"Abweichungskarten: {maps_dir}/ (blau = KI zu klein, rot = KI zu groß)")
        if viewer:
            print(f"3D-Ansicht: {files['viewer']}")
    return files
