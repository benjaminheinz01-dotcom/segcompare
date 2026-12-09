"""Results as table (CSV for Excel), summary statistics and an HTML report."""
import base64
import csv
import html
import io
import math
from datetime import date
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .compare import Row
from .fragments import STATUS
from .stats_report import stats_html

# Column key -> (German heading, number of decimals)
COLUMNS = {
    "dice": ("Dice", 3),
    "jaccard": ("Jaccard", 3),
    "nsd": ("Oberflächen-Dice", 3),
    "hd95_mm": ("HD95 (mm)", 2),
    "hd_max_mm": ("HD max (mm)", 2),
    "assd_mm": ("ASSD (mm)", 2),
    "volume_ref_ml": ("Volumen händisch (ml)", 1),
    "volume_test_ml": ("Volumen KI (ml)", 1),
    "volume_diff_pct": ("Volumendifferenz (%)", 1),
}
SUMMARY_KEYS = ["dice", "nsd", "hd95_mm", "assd_mm", "volume_diff_pct"]


def de(value, digits: int = 2) -> str:
    """German number format: 0.937 -> '0,937'; NaN -> '–'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}f}".replace(".", ",")


def write_csv(rows: Sequence[Row], path: Path) -> None:
    """Semicolon + decimal comma, so German Excel opens it directly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["Fall", "Struktur"] + [h for h, _ in COLUMNS.values()] + ["Toleranz (mm)", "Hinweis"])
        for r in rows:
            m = r.metrics
            w.writerow([r.case, r.structure] + [de(m[k], d) for k, (_, d) in COLUMNS.items()]
                       + [de(m["tolerance_mm"], 1), m.get("note", "")])


def summarise(rows: Sequence[Row]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Per structure and metric: n, mean, SD, median, IQR, min, max (NaN ignored)."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for structure in dict.fromkeys(r.structure for r in rows):
        out[structure] = {}
        for key in SUMMARY_KEYS:
            vals = np.array([r.metrics[key] for r in rows if r.structure == structure], float)
            vals = vals[~np.isnan(vals)]
            if vals.size == 0:
                continue
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            out[structure][key] = {
                "n": int(vals.size), "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if vals.size > 1 else float("nan"),
                "median": float(med), "q1": float(q1), "q3": float(q3),
                "min": float(vals.min()), "max": float(vals.max()),
            }
    return out


def print_summary(rows: Sequence[Row], tolerance_mm: float) -> None:
    stats = summarise(rows)
    head = f"{'Struktur':<20}{'n':>3}  {'Dice':>13}  {'Oberfl.-Dice':>13}  {'HD95 mm':>13}  {'ASSD mm':>13}  {'Vol.-Diff %':>13}"
    print(f"\nKI vs. händisch – Mittelwert ± SD (Oberflächen-Dice bei {de(tolerance_mm, 1)} mm Toleranz)")
    print(head)
    print("-" * len(head))
    for structure, s in stats.items():
        cell = lambda k, d: (f"{de(s[k]['mean'], d)} ± {de(s[k]['sd'], d)}" if k in s else "–").rjust(13)
        n = max((v["n"] for v in s.values()), default=0)
        print(f"{structure:<20}{n:>3}  {cell('dice', 3)}  {cell('nsd', 3)}  {cell('hd95_mm', 2)}  "
              f"{cell('assd_mm', 2)}  {cell('volume_diff_pct', 1)}")


def write_fragment_csv(fragments, path: Path) -> None:
    """One line per manual fragment: how the AI handled it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["Fall", "Struktur", "Fragment (Label)", "Volumen (ml)", "Im KI-Knochen (%)",
                    "IoU bestes KI-Teil", "Dice bestes KI-Teil", "Status"])
        for results, _ in fragments:
            for f in results:
                w.writerow([f.case, f.structure, f.fragment, de(f.volume_ml, 1), de(100 * f.coverage, 0),
                            de(f.iou, 3), de(f.dice, 3), f.status])


def fragment_totals(fragments) -> Dict[str, Dict[str, float]]:
    """Per structure, summed over all cases: counts per status, extras, F1."""
    out: Dict[str, Dict[str, float]] = {}
    for _, s in fragments:
        t = out.setdefault(s.structure, {"n": 0, **{k: 0 for k in STATUS}, "zusätzlich": 0})
        t["n"] += s.n_reference
        t[STATUS[0]] += s.separated
        t[STATUS[1]] += s.merged
        t[STATUS[2]] += s.incomplete
        t[STATUS[3]] += s.missed
        t["zusätzlich"] += s.extra
    for t in out.values():
        tp, fn = t[STATUS[0]], t["n"] - t[STATUS[0]]
        denom = 2 * tp + fn + t["zusätzlich"]
        t["f1"] = 2 * tp / denom if denom else float("nan")
    return out


def print_fragment_summary(fragments) -> None:
    totals = fragment_totals(fragments)
    print("\nFragment-Ebene – Anzahl händischer Fragmente und wie die KI sie behandelt (alle Fälle)")
    head = f"{'Struktur':<20}{'n':>4}{'getrennt':>10}{'verschm.':>10}{'unvollst.':>11}{'übersehen':>11}{'zusätzl.':>10}{'F1':>7}"
    print(head)
    print("-" * len(head))
    for st, t in totals.items():
        print(f"{st:<20}{t['n']:>4}{t[STATUS[0]]:>10}{t[STATUS[1]]:>10}{t[STATUS[2]]:>11}"
              f"{t[STATUS[3]]:>11}{t['zusätzlich']:>10}{de(t['f1'], 2):>7}")


def _fragment_html(fragments) -> str:
    if not fragments:
        return ""
    totals = fragment_totals(fragments)
    cols = ["n", *STATUS, "zusätzlich"]
    summary = "".join(f"<tr><th>{html.escape(st)}</th>" + "".join(f"<td>{t[c]}</td>" for c in cols)
                      + f"<td>{de(t['f1'], 2)}</td></tr>" for st, t in totals.items())
    detail = "".join(
        f"<tr><td>{html.escape(f.case)}</td><td>{html.escape(f.structure)}</td><td>{f.fragment}</td>"
        f"<td>{de(f.volume_ml, 1)}</td><td>{de(100 * f.coverage, 0)} %</td><td>{de(f.iou, 3)}</td>"
        f"<td class=\"st-{STATUS.index(f.status)}\">{html.escape(f.status)}</td></tr>"
        for results, _ in fragments for f in results)
    return f"""<h2>Fragment-Ebene</h2>
<div class="box"><b>Lesehilfe:</b> Jedes Label der händischen Segmentierung ist ein Fragment. Es gilt als
<b>getrennt erkannt</b>, wenn genau ein KI-Teil es mit IoU &gt; 0,5 trifft; <b>verschmolzen</b>, wenn es zwar im
KI-Knochen liegt, aber in einem Teil, das hauptsächlich zu einem anderen Fragment gehört (Bruchlinie nicht
erkannt); <b>übersehen</b>, wenn weniger als die Hälfte im KI-Knochen liegt. <b>Zusätzlich</b> = KI-Teile außerhalb
des Knochens. F1 = 2·getrennt / (2·getrennt + nicht getrennt + zusätzlich), 1 = perfekt.</div>
<table><thead><tr><th>Struktur</th><th>Fragmente</th>{''.join(f'<th>{c}</th>' for c in cols[1:])}<th>F1</th></tr></thead>
<tbody>{summary}</tbody></table>
<table><thead><tr><th>Fall</th><th>Struktur</th><th>Label</th><th>Volumen (ml)</th><th>im KI-Knochen</th>
<th>IoU</th><th>Status</th></tr></thead><tbody>{detail}</tbody></table>"""


def write_html(rows: Sequence[Row], path: Path, title: str, tolerance_mm: float, notes: List[str],
               viewer: str = "", fragments=None) -> None:
    """viewer: relative link to the 3D view (ansicht_3d.html), if one was made.
    fragments: results of the fragment comparison (``--fragments``), if any."""
    stats = summarise(rows)
    structures = list(stats)
    plots = "".join(_boxplot(rows, structures, key, COLUMNS[key][0]) for key in ["dice", "nsd", "hd95_mm", "assd_mm"])

    def stat_cell(s, key, d):
        if key not in s:
            return "<td>–</td>"
        v = s[key]
        return (f"<td>{de(v['mean'], d)} ± {de(v['sd'], d)}<br><small>Median {de(v['median'], d)} "
                f"[{de(v['q1'], d)}–{de(v['q3'], d)}]</small></td>")

    summary_rows = "".join(
        f"<tr><th>{html.escape(st)}</th><td>{max(v['n'] for v in s.values())}</td>"
        + "".join(stat_cell(s, k, COLUMNS[k][1]) for k in SUMMARY_KEYS) + "</tr>"
        for st, s in stats.items())
    detail_rows = "".join(
        f"<tr><td>{html.escape(r.case)}</td><td>{html.escape(r.structure)}</td>"
        + "".join(f"<td>{de(r.metrics[k], d)}</td>" for k, (_, d) in COLUMNS.items())
        + f"<td>{html.escape(str(r.metrics.get('note', '')))}</td></tr>" for r in rows)
    notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in notes)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8">
<title>{html.escape(title)}</title><style>
body{{font:14px/1.5 -apple-system,system-ui,sans-serif;margin:32px auto;max-width:1150px;padding:0 16px;color:#1d1d1f}}
table{{border-collapse:collapse;width:100%;margin:12px 0 28px}} th,td{{border-bottom:1px solid #e3e3e8;padding:6px 8px;text-align:right;vertical-align:top}}
th:first-child,td:first-child,td:nth-child(2){{text-align:left}} thead th{{background:#f5f5f7}}
small{{color:#6e6e73}} .plots{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}} .plots img{{width:100%}}
.box{{background:#f5f5f7;border-radius:10px;padding:12px 16px}}
.warn{{background:#fff4e5;border-radius:10px;padding:10px 16px}}
.st-0{{color:#1a7f37}} .st-1{{color:#b35900;font-weight:600}} .st-2{{color:#8a6d00}} .st-3{{color:#c62828;font-weight:600}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>Erstellt am {date.today().isoformat()} mit segcompare · {len({r.case for r in rows})} Fälle ·
Oberflächen-Dice bei {de(tolerance_mm, 1)} mm Toleranz</p>
<div class="box"><b>Lesehilfe:</b> Dice/Oberflächen-Dice 1 = perfekt. HD95 = Abweichung, die 95 % der Oberfläche
unterschreiten (mm). ASSD = mittlerer Oberflächenabstand (mm). Volumendifferenz &gt; 0 = KI-Segmentierung größer als händische.</div>
{f'<p class="box">🧊 <a href="{html.escape(viewer)}"><b>3D-Abweichungskarten öffnen</b></a> – drehbare Oberflächen, blau = KI zu klein, rot = KI zu groß.</p>' if viewer else ''}
<h2>Zusammenfassung je Struktur</h2>
<table><thead><tr><th>Struktur</th><th>n</th>{''.join(f'<th>{COLUMNS[k][0]}</th>' for k in SUMMARY_KEYS)}</tr></thead>
<tbody>{summary_rows}</tbody></table>
<div class="plots">{plots}</div>
{stats_html(rows)}
<h2>Alle Fälle</h2>
<table><thead><tr><th>Fall</th><th>Struktur</th>{''.join(f'<th>{h}</th>' for h, _ in COLUMNS.values())}<th>Hinweis</th></tr></thead>
<tbody>{detail_rows}</tbody></table>
{_fragment_html(fragments)}
{f'<h2>Hinweise</h2><ul>{notes_html}</ul>' if notes else ''}
</body></html>""", encoding="utf-8")


def _boxplot(rows: Sequence[Row], structures: List[str], key: str, label: str) -> str:
    """Box plot with every case as a dot, embedded as PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [[r.metrics[key] for r in rows if r.structure == s and not math.isnan(r.metrics[key])]
            for s in structures]
    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=130)
    ax.boxplot(data, widths=0.5, showfliers=False)
    for i, vals in enumerate(data, 1):
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=14, alpha=0.7, color="#3168bd", zorder=3)
    ax.set_xticks(range(1, len(structures) + 1))
    ax.set_xticklabels(structures, fontsize=8)
    ax.set_title(label, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return f'<img alt="{html.escape(label)}" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'
