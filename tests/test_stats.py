"""Statistics checked against values that can be worked out by hand."""
import math

import numpy as np
import pytest

from segcompare.stats import bland_altman, holm, interpret_ba, min_wilcoxon_p, verdict, wilcoxon
from segcompare.stats_report import compare_runs


def test_constant_offset_is_pure_bias():
    ba = bland_altman([10, 20, 30, 40], [15, 25, 35, 45])
    assert ba["bias"] == pytest.approx(5)
    assert ba["sd"] == pytest.approx(0)
    assert ba["loa_low"] == pytest.approx(5) and ba["loa_high"] == pytest.approx(5)
    assert ba["slope"] == pytest.approx(0, abs=1e-12)          # no proportional error


def test_limits_of_agreement_by_hand():
    ref = np.array([100.0, 120, 90, 110, 105])
    test = ref + np.array([4.0, -2, 6, 0, 2])                   # differences: mean 2, SD sqrt(10)
    ba = bland_altman(ref, test)
    sd = math.sqrt(10)
    assert ba["bias"] == pytest.approx(2)
    assert ba["sd"] == pytest.approx(sd)
    assert ba["loa_low"] == pytest.approx(2 - 1.96 * sd)
    assert ba["loa_high"] == pytest.approx(2 + 1.96 * sd)
    half_ci = 2.7764451 * sd / math.sqrt(5)                     # t(0.975, df=4)
    assert ba["bias_ci_low"] == pytest.approx(2 - half_ci, rel=1e-6)
    assert ba["bias_ci_low"] < 0 < ba["bias_ci_high"]           # 0 inside: not systematic
    assert "schließt 0 ein" in interpret_ba(ba)


def test_ten_percent_larger_shows_as_proportional_error():
    ref = np.array([100.0, 200, 300, 400, 500, 600])
    test = ref * 1.10
    assert bland_altman(ref, test)["slope_p"] < 0.05            # in ml the error grows with size
    rel = bland_altman(ref, test, relative=True)
    assert rel["bias"] == pytest.approx(10 / 1.05 * 1, rel=1e-9)  # (1.1 - 1) / 1.05 = 9.52 %
    assert rel["sd"] == pytest.approx(0, abs=1e-9)
    assert rel["bias_pct"] == pytest.approx(10)


def test_wilcoxon_smallest_p_and_too_few_cases():
    assert min_wilcoxon_p(5) == pytest.approx(0.0625)          # 5 pairs: never below 0.05
    assert min_wilcoxon_p(6) == pytest.approx(0.03125)
    few = wilcoxon([1, 2, 3])
    assert few["p"] == pytest.approx(0.25) and verdict(few["p"], few["p_min"]) == "zu wenige Fälle für einen Test"
    six = wilcoxon([1, 2, 3, 4, 5, 6])
    assert six["p"] == pytest.approx(0.03125) and verdict(six["p"], six["p_min"]) == "signifikant"
    mixed = wilcoxon([1, -2, 3, -4, 5, -6, 0])                   # zero is dropped
    assert mixed["n"] == 6 and mixed["p"] > 0.5


def test_holm_correction():
    assert holm([0.01, 0.04, 0.03, float("nan")])[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert math.isnan(holm([0.01, float("nan")])[1])


def test_paired_comparison_of_two_runs():
    cases = [f"{i:03d}" for i in range(8)]
    base = {"Dice": 0.90, "Oberflächen-Dice": 0.80, "HD95 (mm)": 2.0, "ASSD (mm)": 0.6, "Volumendifferenz (%)": 5.0}
    a = {(c, "Knochen"): dict(base) for c in cases}
    b = {(c, "Knochen"): {**base, "Dice": 0.92 + i / 1000, "HD95 (mm)": 2.0 + (i % 2) * 0.1}
         for i, c in enumerate(cases)}
    res = {r["metric"]: r for r in compare_runs(a, b)}
    assert res["Dice"]["b_better"] == 8 and res["Dice"]["verdict"] == "signifikant"
    assert res["Dice"]["p_holm"] == pytest.approx(2 / 2 ** 8 * 2)   # two real tests -> Holm ×2 for the smallest
    assert res["HD95 (mm)"]["b_better"] == 0                       # larger HD95 is worse
    assert math.isnan(res["ASSD (mm)"]["p"])                       # identical: nothing to test
