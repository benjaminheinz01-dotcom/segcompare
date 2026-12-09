"""Command line: compare a folder (or a single file) of manual vs. AI segmentations."""
import argparse
import sys
from pathlib import Path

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
    mapping = load_mapping(args.mapping)
    maps_dir = args.out / "abweichungskarten" if args.maps else None
    fragments = [] if args.fragments else None

    if args.ref.is_dir():
        rows, notes = compare_folders(args.ref, args.test, mapping, args.tolerance, maps_dir,
                                      fragments=fragments, min_fragment_ml=args.min_fragment_ml)
    else:
        rows, notes = compare_case(case_id(args.ref), args.ref, args.test, mapping, args.tolerance, maps_dir,
                                   fragments, args.min_fragment_ml)
    if not rows:
        print("Keine passenden Fallpaare gefunden (gleicher Dateiname in beiden Ordnern?).", file=sys.stderr)
        return 2

    write_csv(rows, args.out / "ergebnisse.csv")
    write_stats_csv(rows, args.out / "statistik.csv")
    viewer = ""
    if maps_dir and any(maps_dir.glob("*_abweichung.ply")):
        write_viewer(maps_dir, args.out / "ansicht_3d.html", f"Abweichungskarten – {mapping.name}",
                     args.out / "ergebnisse.csv")
        viewer = "ansicht_3d.html"
    if fragments is not None:
        write_fragment_csv(fragments, args.out / "fragmente.csv")
    write_html(rows, args.out / "bericht.html", mapping.name, args.tolerance, notes, viewer, fragments)
    print_summary(rows, args.tolerance)
    print_stats(rows)
    if fragments is not None:
        print_fragment_summary(fragments)
    for n in notes:
        print(f"Hinweis: {n}")
    print(f"\nTabelle: {args.out / 'ergebnisse.csv'}\nStatistik: {args.out / 'statistik.csv'}"
          f"\nBericht: {args.out / 'bericht.html'}")
    if fragments is not None:
        print(f"Fragmente: {args.out / 'fragmente.csv'}")
    if maps_dir:
        print(f"Abweichungskarten: {maps_dir}/ (blau = KI zu klein, rot = KI zu groß)")
        if viewer:
            print(f"3D-Ansicht: {args.out / viewer}")
    return 0
