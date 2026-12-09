"""Statistics: Bland-Altman agreement and Wilcoxon signed-rank tests.

Bland-Altman (volumes): how well do AI and manual volumes agree?
    bias  = mean of (AI - manual), with 95 % confidence interval
    limits of agreement = bias ± 1.96 SD: 95 % of the differences lie in here
    proportional bias = does the difference grow with the size of the bone?

Wilcoxon signed-rank (paired data): is a difference systematic or chance?
    one run:   are the AI volumes systematically larger/smaller than the manual ones?
    two runs:  is run B better than run A (same cases, e.g. two AI tools)?

With very few cases no test can become significant: the exact two-sided
Wilcoxon test needs at least 6 pairs for p < 0.05. This is reported, not hidden.
"""
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats as st

ALPHA = 0.05


def min_wilcoxon_p(n: int) -> float:
    """Smallest two-sided p-value the exact signed-rank test can reach with n pairs."""
    return min(1.0, 2.0 / 2 ** n) if n > 0 else 1.0


def wilcoxon(diff: Sequence[float]) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank test of 'median difference = 0'.

    Zero differences are dropped (they carry no direction). Returns n, p and
    the smallest p reachable with this n, so a reader sees when n is too small.
    """
    d = np.asarray(diff, float)
    d = d[~np.isnan(d)]
    d = d[d != 0]
    n = int(d.size)
    out = {"n": n, "p": float("nan"), "p_min": min_wilcoxon_p(n),
           "median": float(np.median(d)) if n else float("nan"),
           "positive": int((d > 0).sum()), "negative": int((d < 0).sum())}
    if n >= 1:
        # exact distribution for small n (no ties approximation needed there)
        method = "exact" if n <= 25 else "approx"
        out["p"] = float(st.wilcoxon(d, method=method).pvalue) if n > 1 else 1.0
    return out


def bland_altman(ref: Sequence[float], test: Sequence[float], relative: bool = False) -> Dict[str, float]:
    """Agreement of two measurement methods on the same cases (e.g. volumes in ml).

    relative=True uses the difference in % of the pair's mean instead of ml;
    the right choice when the error grows with the size of the bone.
    """
    a, b = np.asarray(ref, float), np.asarray(test, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    n = int(a.size)
    nan = float("nan")
    out = {"n": n, "bias": nan, "sd": nan, "loa_low": nan, "loa_high": nan, "bias_ci_low": nan,
           "bias_ci_high": nan, "bias_pct": nan, "slope": nan, "slope_p": nan}
    if n == 0:
        return out
    mean = (a + b) / 2
    diff = (b - a) / np.where(mean > 0, mean, np.nan) * 100 if relative else b - a
    out["mean"], out["diff"] = mean.tolist(), diff.tolist()
    out["bias"] = float(diff.mean())
    out["bias_pct"] = float(((b - a) / a).mean() * 100) if (a > 0).all() else nan
    if n >= 2:
        sd = float(diff.std(ddof=1))
        t = float(st.t.ppf(0.975, n - 1))
        out.update(sd=sd, loa_low=out["bias"] - 1.96 * sd, loa_high=out["bias"] + 1.96 * sd,
                   bias_ci_low=out["bias"] - t * sd / math.sqrt(n),
                   bias_ci_high=out["bias"] + t * sd / math.sqrt(n))
    if n >= 3 and np.ptp(mean) > 0:
        reg = st.linregress(mean, diff)
        out.update(slope=float(reg.slope), slope_p=float(reg.pvalue))
    out["wilcoxon"] = wilcoxon(diff)
    return out


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm correction for several tests at once (NaN stays NaN).

    Testing many metrics makes a 'lucky' p < 0.05 likely; Holm adjusts for that
    and is never less strict than needed (unlike Bonferroni, not overly strict).
    """
    p = np.asarray(pvalues, float)
    idx = [i for i in np.argsort(p) if not math.isnan(p[i])]
    m, adjusted, running = len(idx), np.full(p.shape, np.nan), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def verdict(p: float, p_min: float, alpha: float = ALPHA) -> str:
    """Plain-language reading of a p-value."""
    if math.isnan(p):
        return "nicht berechenbar"
    if p_min >= alpha:
        return "zu wenige Fälle für einen Test"
    return "signifikant" if p < alpha else "nicht signifikant"


def _de(x: float, digits: int = 1, sign: bool = False) -> str:
    return f"{x:{'+' if sign else ''}.{digits}f}".replace(".", ",").replace("-", "−")


def interpret_ba(ba: Dict[str, float], unit: str = "ml") -> Optional[str]:
    """One German sentence that reads a Bland-Altman result."""
    if ba["n"] < 2:
        return None
    side = "größer" if ba["bias"] > 0 else "kleiner"
    pct = f" ({_de(abs(ba['bias_pct']))} %)" if not math.isnan(ba["bias_pct"]) else ""
    text = (f"Die KI-Segmentierung ist im Mittel {_de(abs(ba['bias']))} {unit}{pct} {side}; 95 % der Fälle liegen "
            f"zwischen {_de(ba['loa_low'], sign=True)} und {_de(ba['loa_high'], sign=True)} {unit}.")
    if ba["bias_ci_low"] > 0 or ba["bias_ci_high"] < 0:
        text += " Das 95-%-Konfidenzintervall der mittleren Differenz schließt 0 aus → systematische Abweichung."
    else:
        text += " Das 95-%-Konfidenzintervall der mittleren Differenz schließt 0 ein → keine gesicherte systematische Abweichung."
    if not math.isnan(ba["slope_p"]) and ba["slope_p"] < ALPHA:
        text += " Achtung: Die Abweichung hängt von der Knochengröße ab (proportionaler Fehler)."
    return text
