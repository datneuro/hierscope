"""Predicted false-positive rates: published tables, closed forms and simulation."""

import numpy as np
import pandas as pd
from scipy import stats

from hierscope import Design, icc_interval, predict_error_rates
from hierscope.fpr import corrected_wald, fpr_glmm, fpr_lmm_without_unit_by_group, fpr_paired, fpr_ttest, imhof


def layout(n, f, m):
    unit = np.repeat(np.arange(2 * n), f)
    return unit, (unit >= n).astype(int), np.full(len(unit), m)


def test_hedges_2009_table_2():
    for m, p, n, s, c, expected in ((2, 2, 30, 0.25, 0.15, 0.690), (5, 3, 30, 0.25, 0.15, 0.718),
                                    (20, 5, 30, 0.25, 0.25, 0.773), (10, 2, 30, 0.15, 0.25, 0.640)):
        u, g, k = layout(m, p, n)
        assert abs(fpr_ttest(u, g, k, s, c, 1 - s - c, level="row") - expected) < 0.002


def test_scariano_davenport_1987_table_2():
    for n, rho, expected in ((3, 0.1, 0.0740), (10, 0.3, 0.3729), (100, 0.5, 0.8446)):
        nu = 2 * (n - 1)
        t2 = stats.t.isf(0.025, nu) ** 2
        assert abs(imhof([1 + (n - 1) * rho, -t2 * (1 - rho) / nu], [1, nu]) - expected) < 1e-4


def test_valid_analyses_have_the_nominal_rate():
    u, g, k = layout(6, 4, 10)
    assert abs(fpr_ttest(u, g, k, 0.3, 0.1, 0.6, level="unit") - 0.05) < 1e-4
    u = np.repeat(np.arange(6), 8)
    g = np.tile(np.repeat([0, 1], 4), 6)
    assert abs(fpr_paired(u, g, np.full(48, 10), 0.3, 0.1, 0.5, vug=0.1) - 0.05) < 1e-4


def test_lmm_without_unit_by_group_matches_expected_mean_squares():
    n, f, m, vug = 6, 4, 10, 0.1
    u = np.repeat(np.arange(n), 2 * f)
    g = np.tile(np.repeat([0, 1], f), n)
    F = 0.6 + m * 0.1
    L = F + m * f * vug
    nu = (n - 1) + 2 * n * (f - 1)
    t2 = stats.t.isf(0.025, nu) ** 2
    expected = imhof([L, -t2 * L / nu, -t2 * F / nu], [1, n - 1, 2 * n * (f - 1)])
    got = fpr_lmm_without_unit_by_group(u, g, np.full(len(u), m), 0.2, 0.1, 0.6, vug)
    assert abs(got - expected) < 2e-3


def test_glmm_rules():
    for n in (10, 20, 50):
        assert abs(fpr_glmm(n, n) - (0.05 + 0.2532 / n)) < 0.6 / n**2
        assert abs(fpr_glmm(n, n, "between-within") - (0.05 + 0.1146 / n)) < 0.1 / n**2
        assert fpr_glmm(n, n, floor=0.95) < fpr_glmm(n, n)


def test_corrected_wald_is_calibrated_in_the_normal_model():
    rng = np.random.default_rng(0)
    n, B = 4, 20000
    x = rng.normal(size=(B, 2, n))
    ml = ((x - x.mean(2, keepdims=True)) ** 2).sum((1, 2)) / (2 * n)
    z = (x[:, 1].mean(1) - x[:, 0].mean(1)) / np.sqrt(2 * ml / n)
    p = 2 * stats.t.sf(np.abs(z) * np.sqrt(6 / 8), 6)
    assert abs((p < 0.05).mean() - 0.05) < 0.006
    assert abs(corrected_wald(2.0, n, n)["p"] - 2 * stats.t.sf(2 * np.sqrt(6 / 8), 6)) < 1e-12


def make(n, within, rng, vu=0.3, vug=0.1):
    rows = []
    for i in range(n):
        a = rng.normal(0, vu**0.5)
        for g in ("A", "B") if within else ("A" if i < n // 2 else "B",):
            b = rng.normal(0, vug**0.5) if within else 0.0
            for j in range(4):
                c = rng.normal(0, 0.1**0.5)
                for y in rng.normal(a + b + c, 0.6**0.5, 8):
                    rows.append((f"u{i}", g, f"{g}{j}", y))
    return pd.DataFrame(rows, columns=["unit", "group", "image", "y"])


def test_predict_error_rates():
    d = Design(unit="unit", group="group", subunit="image")
    for within in (False, True):
        r = predict_error_rates(make(10, within, np.random.default_rng(4), vug=0.2), d, "y", B=40).set_index("analysis")
        assert (r["lo"] <= r["hi"] + 1e-9).all() and r["fpr"].between(0, 1).all()
        assert r.loc["t-test on rows", "fpr"] > r.loc["t-test on subunit means", "fpr"]
        valid = "paired t-test on units" if within else "t-test on units"
        assert abs(r.loc[valid, "fpr"] - 0.05) < 2e-3
        assert ("LMM without unit x group" in r.index) is within


def test_predict_error_rates_without_subunit():
    d = Design(unit="unit", group="group")
    r = predict_error_rates(make(10, False, np.random.default_rng(5)), d, "y", B=20).set_index("analysis")
    assert r.loc["t-test on rows", "fpr"] > 0.1


def test_icc_interval_covers_with_three_units_per_group():
    rng, d, hit = np.random.default_rng(2), Design(unit="unit", group="group", subunit="image"), 0
    for _ in range(60):
        c = icc_interval(make(6, False, rng), d, "y", B=400)
        hit += c["icc_unit_lo"] <= 0.3 <= c["icc_unit_hi"]
    assert hit >= 52


def test_mann_whitney_prediction_matches_frozen_values():
    from hierscope.fpr import fpr_mann_whitney
    u, g, m = np.repeat(np.arange(8), 3), np.repeat([0, 1], 12), np.full(24, 5)
    assert abs(fpr_mann_whitney(u, g, m, 0.0, 0.0) - 0.05) < 1e-9          # independent rows: nominal level
    assert abs(fpr_mann_whitney(u, g, m, 0.5, 0.0) - 0.482) < 0.002         # frozen validation value (n=4, f=3, m=5)
    assert fpr_mann_whitney(u, g, m, 0.2, 0.1) > fpr_mann_whitney(u, g, m, 0.2, 0.0)


def test_lmm_without_unit_by_group_without_subunit():
    # Regression: with no subunit declared, the LMM without the unit x group effect is (1|unit) on rows.
    # 8 units x 2 groups x 20 rows, variances 0.3 (unit), 0.2 (unit x group), 0.5 (rows): about 48%
    # (lmerTest simulation: 245/500).
    from hierscope.fpr import fpr_lmm_unit_only
    u, g, m = np.repeat(np.arange(8), 2), np.tile([0, 1], 8), np.full(16, 20.0)
    assert 0.44 < fpr_lmm_unit_only(u, g, m, 0.3, 0.5, 0.2) < 0.52
    assert abs(fpr_lmm_unit_only(u, g, m, 0.3, 0.5, 0.0) - 0.05) < 2e-3
    rng, rows = np.random.default_rng(7), []
    for i in range(8):
        a = rng.normal(0, 0.3 ** 0.5)
        for gg in "AB":
            b = rng.normal(0, 0.2 ** 0.5)
            rows += [(f"u{i}", gg, y) for y in rng.normal(a + b, 0.5 ** 0.5, 20)]
    r = predict_error_rates(pd.DataFrame(rows, columns=["unit", "group", "y"]), Design(unit="unit", group="group"), "y", B=60)
    assert r.set_index("analysis").loc["LMM without unit x group", "fpr"] > 0.15


def test_mann_whitney_row_is_rank_invariant():
    # The Mann-Whitney row uses ICCs of rank-normal scores, so increasing transformations do not change it
    # (same definition as the browser application: pooled ranks, average ties, unweighted means).
    rng, rows = np.random.default_rng(11), []
    for gg in "AB":
        for a in range(4):
            ua = rng.normal(0, 0.2 ** 0.5)
            for f in range(3):
                us = rng.normal(0, 0.1 ** 0.5)
                rows += [(f"{gg}{a}", gg, f"{gg}{a}f{f}", y) for y in rng.normal(ua + us, 0.7 ** 0.5, 20)]
    df = pd.DataFrame(rows, columns=["unit", "group", "image", "y"])
    d = Design(unit="unit", group="group", subunit="image")
    a = predict_error_rates(df, d, "y", B=30).set_index("analysis")
    b = predict_error_rates(df.assign(y=np.exp(2 * df.y)), d, "y", B=30).set_index("analysis")
    assert a.loc["Mann-Whitney on rows", "fpr"] == b.loc["Mann-Whitney on rows", "fpr"]
    assert abs(a.loc["t-test on rows", "fpr"] - b.loc["t-test on rows", "fpr"]) > 0.01


def test_non_finite_variance_gives_an_error_not_a_crash():
    # fpr._rate checks the matrix before LAPACK (numpy 2.2.6/OpenBLAS on Windows crashed inside eigvalsh)
    unit, group, m = np.repeat(np.arange(6), 2), np.repeat([0, 1], 6), np.full(12, 10)
    try:
        fpr_ttest(unit, group, m, np.nan, 1.0, 1.0)
    except (FloatingPointError, np.linalg.LinAlgError):
        pass
    else:
        raise AssertionError("a non-finite variance should raise an error")
    assert 0.0 < fpr_ttest(unit, group, m, 1.0, 1.0, 1.0) < 1.0
