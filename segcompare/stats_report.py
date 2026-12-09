"""Statistics in the report (one run) and the comparison of two runs.

One run  (part of bericht.html, statistik.csv):
    Bland-Altman of the volumes (ml and %) and a Wilcoxon test whether the AI
    volumes differ systematically from the manual ones.

Two runs (python -m segcompare.vergleich A B):
    same cases, e.g. two AI tools or two settings; per structure and metric a
    paired Wilcoxon test whether B differs from A, Holm-corrected.
"""
import base64
import csv
import html
import io
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .compare import Row
from .stats import ALPHA, bland_altman, interpret_ba, verdict


def de(value, digits: int = 2, sign: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:{'+' if sign else ''}.{digits}f}".replace(".", ",")


def p_text(p: float) -> str:
    if p is None or math.isnan(p):
        return "–"
    return "< 0,001" if p < 0.001 else de(p, 3)


def png(fig) -> str:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# --- one run: volumes --------------------------------------------------------------------------

def volume_stats(rows: Sequence[Row]) -> Dict[str, Dict[str, Dict]]:
    """Per structure: Bland-Altman in ml and in %, incl. Wilcoxon on the differences."""
    out = {}
    for structure in dict.fromkeys(r.structure for r in rows):
        sel = [r for r in rows if r.structure == structure]
        ref = [r.metrics["volume_ref_ml"] for r in sel]
        test = [r.metrics["volume_test_ml"] for r in sel]
        out[structure] = {"ml": bland_altman(ref, test), "pct": bland_altman(ref, test, relative=True),
                          "cases": [r.case for r in sel]}
    return out


STATS_COLUMNS = ["Struktur", "Einheit", "n", "Mittlere Differenz (Bias)", "95-%-KI Bias von", "95-%-KI Bias bis",
                 "SD Differenz", "Übereinstimmungsgrenze unten", "Übereinstimmungsgrenze oben",
                 "Steigung (proportionaler Fehler)", "p Steigung", "Wilcoxon p", "kleinstmögliches p", "Bewertung"]


def write_stats_csv(rows: Sequence[Row], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(STATS_COLUMNS)
        for structure, s in volume_stats(rows).items():
            for unit, key in (("ml", "ml"), ("%", "pct")):
                ba, wx = s[key], s[key]["wilcoxon"]
                w.writerow([structure, unit, ba["n"], de(ba["bias"], 2), de(ba["bias_ci_low"], 2),
                            de(ba["bias_ci_high"], 2), de(ba["sd"], 2), de(ba["loa_low"], 2), de(ba["loa_high"], 2),
                            de(ba["slope"], 3), p_text(ba["slope_p"]), p_text(wx["p"]), p_text(wx["p_min"]),
                            verdict(wx["p"], wx["p_min"])])


def print_stats(rows: Sequence[Row]) -> None:
    print("\nVolumen KI vs. händisch (Bland-Altman, Wilcoxon):")
    for structure, s in volume_stats(rows).items():
        ba, wx = s["ml"], s["ml"]["wilcoxon"]
        print(f"  {structure:<20} Bias {de(ba['bias'], 1, True)} ml  Grenzen [{de(ba['loa_low'], 1, True)}; "
              f"{de(ba['loa_high'], 1, True)}] ml  Wilcoxon p = {p_text(wx['p'])} ({verdict(wx['p'], wx['p_min'])})")


def _ba_plot(structure: str, ba: Dict, unit: str) -> str:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=130)
    x, y = np.asarray(ba["mean"]), np.asarray(ba["diff"])
    ax.scatter(x, y, s=22, color="#3168bd", zorder=3)
    ax.axhline(0, color="#999", lw=0.8)
    if ba["n"] >= 2:
        ax.axhspan(ba["bias_ci_low"], ba["bias_ci_high"], color="#d73027", alpha=0.10, lw=0)
        ax.axhline(ba["bias"], color="#d73027", lw=1.5, label=f"Bias {de(ba['bias'], 1, True)} {unit}")
        for v, name in ((ba["loa_low"], "−1,96 SD"), (ba["loa_high"], "+1,96 SD")):
            ax.axhline(v, color="#555", lw=1, ls="--")
            ax.annotate(f"{name}: {de(v, 1, True)}", (1, v), xycoords=("axes fraction", "data"), ha="right",
                        va="bottom", fontsize=7, color="#555")
        ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.set_title(f"{structure} – Bland-Altman ({unit})", fontsize=10)
    ax.set_xlabel("Mittelwert KI und händisch (ml)", fontsize=8)
    ax.set_ylabel(f"KI − händisch ({unit})", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return png(fig)


def stats_html(rows: Sequence[Row]) -> str:
    vs = volume_stats(rows)
    n_max = max((s["ml"]["n"] for s in vs.values()), default=0)
    warn = ""
    if n_max < 6:
        warn = (f'<p class="warn">⚠️ Nur {n_max} Fälle je Struktur: Mit weniger als 6 Paaren kann der Wilcoxon-Test '
                f'rechnerisch nie p &lt; 0,05 erreichen (kleinstmögliches p bei n = {n_max}: '
                f'{p_text(2 / 2 ** n_max if n_max else 1)}). Die Werte zeigen nur, wie die Auswertung aussehen wird. '
                f'Für belastbare Aussagen sind etwa 20–30 Fälle nötig.</p>')
    body = []
    for structure, s in vs.items():
        cells = []
        for unit, key in (("ml", "ml"), ("% vom Mittel", "pct")):
            ba, wx = s[key], s[key]["wilcoxon"]
            cells.append(
                f"<tr><td>{html.escape(structure)}</td><td>{unit}</td><td>{ba['n']}</td>"
                f"<td>{de(ba['bias'], 1, True)}<br><small>[{de(ba['bias_ci_low'], 1, True)}; "
                f"{de(ba['bias_ci_high'], 1, True)}]</small></td>"
                f"<td>{de(ba['loa_low'], 1, True)} bis {de(ba['loa_high'], 1, True)}</td>"
                f"<td>{p_text(ba['slope_p'])}</td>"
                f"<td>{p_text(wx['p'])}<br><small>{wx['positive']}× größer, {wx['negative']}× kleiner</small></td>"
                f"<td>{verdict(wx['p'], wx['p_min'])}</td></tr>")
        body.append("".join(cells))
    table = "".join(body)
    plots = "".join(f'<img alt="Bland-Altman {html.escape(st)}" src="{_ba_plot(st, s["ml"], "ml")}">'
                    for st, s in vs.items() if s["ml"]["n"] >= 1)
    readings = "".join(f"<li><b>{html.escape(st)}:</b> {html.escape(t)}</li>"
                       for st, s in vs.items() if (t := interpret_ba(s["ml"])))
    return f"""<h2>Statistik: Volumen KI vs. händisch</h2>
<div class="box"><b>Lesehilfe Bland-Altman:</b> Jeder Punkt ist ein Fall. Rote Linie = mittlere Differenz (Bias),
rot schattiert = ihr 95-%-Konfidenzintervall; schließt es 0 aus, weicht die KI <i>systematisch</i> ab (lässt sich
herausrechnen). Gestrichelt = Übereinstimmungsgrenzen (Bias ± 1,96 SD): Dort liegen 95 % aller Abweichungen –
je enger, desto verlässlicher. <b>p Steigung</b> &lt; 0,05 = die Abweichung wächst mit der Knochengröße; dann ist
die Zeile in % aussagekräftiger. <b>Wilcoxon</b> prüft, ob die KI-Volumen systematisch größer oder kleiner sind.</div>
{warn}
<table><thead><tr><th>Struktur</th><th>Einheit</th><th>n</th><th>Bias [95-%-KI]</th><th>Übereinstimmungsgrenzen</th>
<th>p Steigung</th><th>Wilcoxon p</th><th>Bewertung</th></tr></thead><tbody>{table}</tbody></table>
<ul>{readings}</ul>
<div class="plots">{plots}</div>"""


# --- two runs ----------------------------------------------------------------------------------

# CSV heading -> (short name, higher is better?, use absolute value?)
RUN_METRICS = {
    "Dice": ("Dice", True, False),
    "Oberflächen-Dice": ("Oberflächen-Dice", True, False),
    "HD95 (mm)": ("HD95 (mm)", False, False),
    "ASSD (mm)": ("ASSD (mm)", False, False),
    "Volumendifferenz (%)": ("|Volumendifferenz| (%)", False, True),
}


def read_run(csv_path: Path) -> Dict[tuple, Dict[str, float]]:
    """ergebnisse.csv -> {(case, structure): {heading: value}}."""
    def num(text: str) -> float:
        text = (text or "").strip()
        return float(text.replace(",", ".")) if text and text != "–" else float("nan")

    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        return {(r["Fall"], r["Struktur"]): {k: num(r.get(k, "")) for k in RUN_METRICS}
                for r in csv.DictReader(fh, delimiter=";")}


def compare_runs(a: Dict[tuple, Dict[str, float]], b: Dict[tuple, Dict[str, float]]) -> List[Dict]:
    """Paired Wilcoxon per structure and metric; Holm over the whole table."""
    from .stats import holm, wilcoxon
    pairs = sorted(set(a) & set(b))
    structures = list(dict.fromkeys(s for _, s in pairs))
    results = []
    for structure in structures:
        keys = [k for k in pairs if k[1] == structure]
        for heading, (name, higher_better, absolute) in RUN_METRICS.items():
            va = np.array([a[k][heading] for k in keys], float)
            vb = np.array([b[k][heading] for k in keys], float)
            if absolute:
                va, vb = np.abs(va), np.abs(vb)
            ok = ~(np.isnan(va) | np.isnan(vb))
            va, vb, cases = va[ok], vb[ok], [k[0] for k, o in zip(keys, ok) if o]
            diff = vb - va
            wx = wilcoxon(diff)
            better = int(((diff > 0) if higher_better else (diff < 0)).sum())
            results.append({"structure": structure, "metric": name, "n": int(va.size), "cases": cases,
                            "a": va.tolist(), "b": vb.tolist(), "higher_better": higher_better,
                            "median_a": float(np.median(va)) if va.size else float("nan"),
                            "median_b": float(np.median(vb)) if vb.size else float("nan"),
                            "median_diff": float(np.median(diff)) if diff.size else float("nan"),
                            "b_better": better, "p": wx["p"], "p_min": wx["p_min"]})
    for r, ph in zip(results, holm([r["p"] for r in results])):
        r["p_holm"] = ph
        r["verdict"] = "identisch" if r["n"] and not any(x != y for x, y in zip(r["a"], r["b"])) \
            else verdict(ph, r["p_min"])
    return results


def _slope_plot(results: List[Dict], metric: str, name_a: str, name_b: str) -> str:
    plt = _pyplot()
    sel = [r for r in results if r["metric"] == metric]
    fig, axes = plt.subplots(1, len(sel), figsize=(1.9 * len(sel) + 1, 3.0), dpi=130, squeeze=False, sharey=True)
    for ax, r in zip(axes[0], sel):
        for va, vb in zip(r["a"], r["b"]):
            color = "#9e9e9e" if vb == va else "#2e7d32" if (vb > va) == r["higher_better"] else "#c62828"
            ax.plot([0, 1], [va, vb], marker="o", ms=4, lw=1.2, color=color, alpha=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([name_a, name_b], fontsize=7)
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(r["structure"], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"{metric} je Fall (grün = B besser, rot = B schlechter, grau = gleich)", fontsize=9)
    fig.tight_layout()
    return png(fig)


def write_comparison(results: List[Dict], out: Path, name_a: str, name_b: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "vergleich.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["Struktur", "Messgröße", "n", f"Median {name_a}", f"Median {name_b}", "Median Differenz (B − A)",
                    "B besser in", "Wilcoxon p", "p (Holm-korrigiert)", "kleinstmögliches p", "Bewertung"])
        for r in results:
            w.writerow([r["structure"], r["metric"], r["n"], de(r["median_a"], 3), de(r["median_b"], 3),
                        de(r["median_diff"], 3), f"{r['b_better']}/{r['n']}", p_text(r["p"]), p_text(r["p_holm"]),
                        p_text(r["p_min"]), r["verdict"]])

    n_max = max((r["n"] for r in results), default=0)
    warn = (f'<p class="warn">⚠️ Nur {n_max} gepaarte Fälle: Unter 6 Paaren kann kein Wilcoxon-Test signifikant werden. '
            f'Die Richtung („B besser in …“) und die Verlaufslinien sind trotzdem aussagekräftig.</p>') if n_max < 6 else ""
    rows_html = "".join(
        f"<tr><td>{html.escape(r['structure'])}</td><td>{html.escape(r['metric'])}</td><td>{r['n']}</td>"
        f"<td>{de(r['median_a'], 3)}</td><td>{de(r['median_b'], 3)}</td><td>{de(r['median_diff'], 3, True)}</td>"
        f"<td>{r['b_better']}/{r['n']}</td><td>{p_text(r['p'])}</td><td>{p_text(r['p_holm'])}</td>"
        f"<td class=\"{'sig' if r['verdict'] == 'signifikant' else ''}\">{r['verdict']}</td></tr>" for r in results)
    plots = "".join(f'<img alt="{html.escape(m)}" src="{_slope_plot(results, m, "A", "B")}">'
                    for m in dict.fromkeys(r["metric"] for r in results))
    (out / "vergleich.html").write_text(f"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8">
<title>Vergleich {html.escape(name_a)} vs. {html.escape(name_b)}</title><style>
body{{font:14px/1.5 -apple-system,system-ui,sans-serif;margin:32px auto;max-width:1150px;padding:0 16px;color:#1d1d1f}}
table{{border-collapse:collapse;width:100%;margin:12px 0 28px}} th,td{{border-bottom:1px solid #e3e3e8;padding:6px 8px;text-align:right}}
th:first-child,td:first-child,td:nth-child(2){{text-align:left}} thead th{{background:#f5f5f7}}
.box{{background:#f5f5f7;border-radius:10px;padding:12px 16px}} .warn{{background:#fff4e5;border-radius:10px;padding:10px 16px}}
.sig{{color:#1a7f37;font-weight:600}} .plots img{{max-width:100%;display:block;margin:10px 0}}
</style></head><body>
<h1>Vergleich zweier Auswertungen</h1>
<p><b>A</b> = {html.escape(name_a)} · <b>B</b> = {html.escape(name_b)} · gepaart über Fall und Struktur</p>
<div class="box"><b>Lesehilfe:</b> Für jede Struktur und Messgröße prüft der <b>Wilcoxon-Vorzeichen-Rang-Test</b>,
ob sich B von A unterscheidet (gepaart: dieselben CTs). Weil viele Tests auf einmal laufen, wird p nach
<b>Holm</b> korrigiert – sonst wäre ein „zufälliger Treffer“ unter p &lt; 0,05 wahrscheinlich. Signifikant heißt
korrigiertes p &lt; {de(ALPHA, 2)}. „B besser in“ zählt die Fälle, in denen B besser war (höherer Dice,
kleinerer HD95/ASSD/Volumenfehler).</div>
{warn}
<table><thead><tr><th>Struktur</th><th>Messgröße</th><th>n</th><th>Median A</th><th>Median B</th><th>Differenz</th>
<th>B besser in</th><th>p</th><th>p (Holm)</th><th>Bewertung</th></tr></thead><tbody>{rows_html}</tbody></table>
<div class="plots">{plots}</div>
</body></html>""", encoding="utf-8")
