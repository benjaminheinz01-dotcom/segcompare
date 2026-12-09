"""One overview page over all AIMI tasks (after aimi_run.py).

Usage: python scripts/aimi_summary.py ergebnisse/aimi daten/aimi/nifti/uebersicht.csv
"""
import csv
import html
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segcompare.stats_report import _pyplot, de, png  # noqa: E402

KINDS = {"radiologe": "Radiologe", "laie": "Laie", "radiologe_vs_laie": "Radiologe vs. Laie (Mensch–Mensch)"}
KEYS = ["Dice", "Oberflächen-Dice", "HD95 (mm)", "ASSD (mm)", "Volumendifferenz (%)"]
TASKS = {
    "brain-mr": "Hirntumor (MRT)", "breast-fdg-pet-ct": "Brust-Läsionen (PET/CT)", "breast-mr": "Brust (MRT)",
    "kidney-ct": "Niere (CT)", "liver-ct": "Leber (CT)", "liver-mr": "Leber (MRT)",
    "liver2-ct": "Leber + Läsionen (CT)", "lung-ct": "Lunge + Rundherde (CT)",
    "lung-fdg-pet-ct": "Lunge + Läsionen (PET/CT)", "lung2-ct": "Lunge + Rundherde (CT, v2)",
    "prostate-mr": "Prostata (MRT)",
}


def num(text):
    text = (text or "").strip()
    return float(text.replace(",", ".")) if text and text != "–" else np.nan


def load(results: Path):
    groups = []
    for csv_path in sorted(results.glob("*/*/ergebnisse.csv")):
        task, kind = csv_path.parent.parent.name, csv_path.parent.name
        with csv_path.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter=";"))
        for structure in dict.fromkeys(r["Struktur"] for r in rows):
            sel = [r for r in rows if r["Struktur"] == structure]
            vals = {k: np.array([num(r[k]) for r in sel]) for k in KEYS}
            empty = sum(1 for r in sel if "beiden leer" in r.get("Hinweis", ""))
            only_one = sum(1 for r in sel if "nur in" in r.get("Hinweis", ""))
            groups.append({"task": task, "kind": kind, "structure": structure, "n": len(sel),
                           "valid": int((~np.isnan(vals["Dice"])).sum()), "empty": empty, "only_one": only_one,
                           "vals": vals, "dir": f"{task}/{kind}"})
    return groups


def med(v, d):
    v = v[~np.isnan(v)]
    if not v.size:
        return "–"
    q1, m, q3 = np.percentile(v, [25, 50, 75])
    return f"{de(m, d)}<br><small>[{de(q1, d)}–{de(q3, d)}]</small>"


def dice_plot(groups):
    plt = _pyplot()
    sel = [g for g in groups if g["valid"] >= 3]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(sel) + 1), dpi=130)
    data = [g["vals"]["Dice"][~np.isnan(g["vals"]["Dice"])] for g in sel]
    ax.boxplot(data, vert=False, widths=0.6, showfliers=False)
    for i, d in enumerate(data, 1):
        ax.scatter(d, np.full(len(d), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)),
                   s=6, alpha=0.5, color="#3168bd", zorder=3)
    ax.set_yticks(range(1, len(sel) + 1))
    ax.set_yticklabels([f"{TASKS.get(g['task'], g['task'])} · {g['structure']}"
                        + ("" if g["kind"] == "radiologe" else f" · {KINDS.get(g['kind'], g['kind'])[:18]}") for g in sel],
                       fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Dice   (1 = KI unverändert übernommen bzw. Menschen identisch)", fontsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return png(fig)


def main(results: Path, counts_csv: Path) -> int:
    groups = load(results)
    with counts_csv.open(encoding="utf-8-sig", newline="") as fh:
        counts = list(csv.reader(fh, delimiter=";"))
    count_rows = "".join(f"<tr><td>{html.escape(TASKS.get(r[0], r[0]))}</td>" + "".join(f"<td>{c}</td>" for c in r[1:])
                         + "</tr>" for r in counts[1:])
    table = "".join(
        f"<tr><td><a href=\"{g['dir']}/bericht.html\">{html.escape(TASKS.get(g['task'], g['task']))}</a></td>"
        f"<td>{KINDS.get(g['kind'], g['kind'])}</td><td>{html.escape(g['structure'])}</td>"
        f"<td>{g['valid']}/{g['n']}</td>"
        + "".join(f"<td>{med(g['vals'][k], d)}</td>" for k, d in zip(KEYS, (3, 3, 2, 2, 1)))
        + f"<td>{g['only_one'] or ''}</td></tr>" for g in groups)
    total = sum(int(r[3]) for r in counts[1:])
    page = f"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><title>AIMI: KI vs. korrigierte KI</title><style>
body{{font:14px/1.5 -apple-system,system-ui,sans-serif;margin:32px auto;max-width:1200px;padding:0 16px;color:#1d1d1f}}
table{{border-collapse:collapse;width:100%;margin:12px 0 28px}} th,td{{border-bottom:1px solid #e3e3e8;padding:5px 8px;text-align:right;vertical-align:top}}
th:nth-child(-n+3),td:nth-child(-n+3){{text-align:left}} thead th{{background:#f5f5f7}} small{{color:#6e6e73}}
.box{{background:#f5f5f7;border-radius:10px;padding:12px 16px}} .warn{{background:#fff4e5;border-radius:10px;padding:10px 16px}}
img{{max-width:100%}}
</style></head><body>
<h1>NCI IDC AIMI: KI-Segmentierung vs. vom Menschen korrigierte Fassung</h1>
<p>{total} Paare aus 11 Aufgaben · Daten: Zenodo 10.5281/zenodo.13244892 (CC BY 4.0) · ausgewertet mit segcompare</p>
<div class="warn"><b>So ist das zu lesen:</b> Die Referenz ist <b>keine unabhängige händische Segmentierung</b>, sondern
die KI-Segmentierung, die ein Radiologe (oder Laie) <i>nachgebessert</i> hat. Gemessen wird also, <b>wie stark der Mensch
eingreifen musste</b>. Dice 1 = unverändert übernommen. Außerdem enthält die Auswahl nur Fälle, die überhaupt korrigiert
wurden – Fälle, die der Prüfer ohne Änderung akzeptiert hat, fehlen in den Aufgaben des ersten Durchgangs (2023; siehe Tabelle
unten). Die Zeilen <b>„Radiologe vs. Laie“</b> vergleichen dagegen zwei menschliche Korrekturen desselben Bildes – ein
kleiner Mensch-gegen-Mensch-Maßstab (je 3–6 Fälle). Beides lässt die KI hier
eher schlechter aussehen als im Durchschnitt aller Fälle, aber besser als gegen eine unabhängige Segmentierung.</div>
<h2>Dice je Aufgabe und Struktur</h2>
<img alt="Dice-Übersicht" src="{dice_plot(groups)}">
<h2>Kennzahlen (Median [IQR])</h2>
<p><small>gültig = Fälle, in denen die Struktur in mindestens einer Fassung vorkommt. „nur in einer“ = Struktur nur von
KI oder nur vom Menschen markiert (z. B. Tumor neu eingezeichnet). Klick auf die Aufgabe öffnet den Einzelbericht
mit Bland-Altman und allen Fällen.</small></p>
<table><thead><tr><th>Aufgabe</th><th>Prüfer</th><th>Struktur</th><th>gültig</th>{''.join(f'<th>{k}</th>' for k in KEYS)}
<th>nur in einer</th></tr></thead><tbody>{table}</tbody></table>
<h2>Auswahl der Fälle</h2>
<table><thead><tr>{''.join(f'<th>{html.escape(c)}</th>' for c in counts[0])}</tr></thead><tbody>{count_rows}</tbody></table>
</body></html>"""
    (results / "uebersicht.html").write_text(page, encoding="utf-8")
    print(f"Übersicht: {results / 'uebersicht.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
