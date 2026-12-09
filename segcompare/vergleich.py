"""Compare two evaluations of the same cases (e.g. two AI tools, or two settings).

    python -m segcompare.vergleich ergebnisse/A_ohne_S1 ergebnisse/B_mit_S1 --out ergebnisse/vergleich_A_B

Reads ergebnisse.csv of both, pairs rows by case and structure and tests per
metric with the Wilcoxon signed-rank test whether B differs from A (Holm-corrected).
"""
import argparse
import sys
from pathlib import Path

from .stats_report import compare_runs, de, p_text, read_run, write_comparison


def _csv(path: Path) -> Path:
    return path / "ergebnisse.csv" if path.is_dir() else path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="segcompare.vergleich",
                                 description="Vergleicht zwei Auswertungen derselben Fälle (Wilcoxon, gepaart).")
    ap.add_argument("a", type=Path, help="Ergebnisordner (oder ergebnisse.csv) von Auswertung A")
    ap.add_argument("b", type=Path, help="Ergebnisordner (oder ergebnisse.csv) von Auswertung B")
    ap.add_argument("--name-a", help="Anzeigename für A (Standard: Ordnername)")
    ap.add_argument("--name-b", help="Anzeigename für B (Standard: Ordnername)")
    ap.add_argument("--out", type=Path, default=Path("ergebnisse/vergleich"), help="Ausgabeordner")
    args = ap.parse_args(argv)

    for p in (args.a, args.b):
        if not _csv(p).exists():
            print(f"Nicht gefunden: {_csv(p)}", file=sys.stderr)
            return 2
    run_a, run_b = read_run(_csv(args.a)), read_run(_csv(args.b))
    name_a = args.name_a or (args.a if args.a.is_dir() else args.a.parent).name
    name_b = args.name_b or (args.b if args.b.is_dir() else args.b.parent).name
    results = compare_runs(run_a, run_b)
    if not results:
        print("Keine gemeinsamen Fälle (gleiche Fall-Nummer und Struktur) gefunden.", file=sys.stderr)
        return 2
    write_comparison(results, args.out, name_a, name_b)
    only = len(set(run_a) ^ set(run_b))
    print(f"A = {name_a}, B = {name_b}: bis zu {max(r['n'] for r in results)} gepaarte Fälle je Struktur"
          + (f", {only} Zeilen nur in einer Auswertung (ignoriert)" if only else ""))
    for r in results:
        print(f"  {r['structure']:<18}{r['metric']:<24} Median {de(r['median_a'], 3)} → {de(r['median_b'], 3)}  "
              f"B besser in {r['b_better']}/{r['n']}  p (Holm) = {p_text(r['p_holm'])}  {r['verdict']}")
    print(f"\nBericht: {args.out / 'vergleich.html'}\nTabelle: {args.out / 'vergleich.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
