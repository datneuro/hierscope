import numpy as np
import pandas as pd
import pytest

from hierscope import Design, audit
from hierscope.design import SUBUNIT
from hierscope.simulate import simulate_continuous, simulate_counts
from hierscope.stats import (
    RError,
    bootstrap_test,
    check_r,
    fit,
    infer_kind,
    naive_row_test,
    permutation_test,
    recommend,
    subunit_level_test,
    unit_level_test,
)

D = Design(unit="unit", group="group", subunit="subunit")


def test_unit_level_and_naive():
    df = simulate_continuous(5, 4, 10, effect=2.0, icc_unit=0.2, rng=0)
    u = unit_level_test(df, D, "y")
    assert u["n_units"] == 10 and u["estimate"] > 0 and u["p"] < 0.05
    n = naive_row_test(df, D, "y")
    assert n["n"] == len(df)
    s = subunit_level_test(df, D, "y")
    assert s["n"] == 40


def test_permutation_exact_and_min_p():
    df = simulate_continuous(3, 2, 3, effect=10.0, icc_unit=0.0, icc_subunit=0.0, rng=1)
    r = permutation_test(df, D, "y")
    assert r["exact"] and r["n_perm"] == 20
    assert r["p"] == pytest.approx(0.1)  # best attainable two-sided p with 3 vs 3
    one = Design(unit="unit", subunit="subunit")
    r1 = permutation_test(df.assign(y=df.y + 100), one, "y")
    assert r1["exact"] and r1["min_p"] == pytest.approx(2 / 64)


def test_permutation_min_p_unequal_groups():
    # 2 vs 3 units: 10 relabellings and no mirror image, so the floor is 1/10, not 2/10
    df = simulate_continuous(3, 2, 3, effect=10.0, icc_unit=0.0, icc_subunit=0.0, rng=1)
    df = df[df["unit"] != df.loc[df["group"] == "A", "unit"].iloc[0]]
    r = permutation_test(df, D, "y")
    assert r["n_perm"] == 10 and r["min_p"] == pytest.approx(0.1)
    assert r["p"] >= r["min_p"] - 1e-12
    assert audit(df, D, "y").min_permutation_p == pytest.approx(r["min_p"])


def test_recommend_and_kind():
    assert infer_kind([0, 1, 5, 2]) == "count"
    assert infer_kind([0.1, 0.5, 0.9]) == "proportion"
    assert infer_kind(np.exp(np.random.default_rng(0).normal(0, 1.5, 500))) == "positive_skewed"
    rec = recommend(simulate_counts(3, 4, rng=0), D, "count")
    assert rec.kind == "count" and rec.primary["method"] == "unit_level_test"
    assert any("Poisson GLMM" in a["label"] for a in rec.alternatives)
    assert any("fewer than 4 units" in n for n in rec.notes)
    assert any("between-within" in n for n in rec.notes)
    glmms = [a for a in rec.alternatives if "GLMM" in a["label"]]
    assert glmms and all(a.get("bootstrap") == 1000 and "bootstrap" in a["label"] for a in glmms)
    rec = recommend(simulate_counts(12, 4, rng=0), D, "count")
    assert "Poisson GLMM" in rec.primary["label"] and not rec.primary.get("bootstrap")


def test_between_within_df():
    from hierscope.stats.rbridge import between_within_df, term_levels

    df = simulate_counts(3, 4, rng=0)  # 6 units, 4 fields each, group between units
    p = D.prepare(df)
    p["batch"] = np.where(p[SUBUNIT].str.endswith(("0", "1")), "a", "b")  # varies within units
    d_cov = Design(unit="unit", group="group", subunit="subunit", covariates=("batch",))
    terms = ["(Intercept)", "hs_groupB", "batchb"]
    lev = term_levels(p, d_cov, terms)
    assert lev == {"(Intercept)": "unit", "hs_groupB": "unit", "batchb": "subunit"}
    dfs = between_within_df(p, D, ["(Intercept)", "hs_groupB"], subunit_in_model=True)
    assert dfs["hs_groupB"] == 6 - 2
    dfs = between_within_df(p, d_cov, terms, subunit_in_model=True)
    assert dfs["batchb"] == 24 - 6 - 1 and dfs["hs_groupB"] == 4


def _r_available():
    try:
        df = simulate_continuous(4, 3, 5, rng=0)
        out = fit(df, D, "y")
        return bool(out["term"].notna().any())
    except (RError, FileNotFoundError, OSError):
        return False


R_OK = _r_available()
needs_r = pytest.mark.skipif(not R_OK, reason="R with lme4 not available")


@needs_r
def test_r_lmer_and_batch():
    df = simulate_continuous(6, 4, 8, effect=1.5, icc_unit=0.2, rng=4)
    out = fit(df, D, "y")
    row = out[out.term.str.startswith("hs_group")].iloc[0]
    assert row.estimate > 0 and row.df < 20  # Satterthwaite df near unit level, not row level
    reps = pd.concat([simulate_continuous(3, 3, 5, rng=k).assign(rep=k) for k in range(3)])
    out = fit(reps, D, "y", rep="rep")
    assert sorted(out.rep.unique().tolist()) == [0, 1, 2]


@needs_r
def test_r_poisson_and_glmmtmb():
    df = simulate_counts(6, 5, mu=6, log_rr=0.8, rng=2)
    out = fit(df, D, "count", family="poisson")
    row = out[out.term.str.startswith("hs_group")].iloc[0]
    assert row.family == "poisson" and row.link == "log" and row.estimand == "log rate ratio"
    assert row.ratio == pytest.approx(np.exp(row.estimate))
    assert 0.0 < row.estimate < 2.0
    # default: Wald z referred to t with between-within df (12 units - 2)
    assert row.df_method == "between-within" and row.df == 10 and row.p > row.p_wald
    wald = fit(df, D, "count", family="poisson", df_method="wald")
    w = wald[wald.term.str.startswith("hs_group")].iloc[0]
    assert np.isclose(w.p, row.p_wald) and np.isnan(w.df)
    # parametric bootstrap LRT of the group factor (small B for speed)
    pb = bootstrap_test(df, D, "count", family="poisson", nsim=19, seed=3)
    assert pb["n_boot"] >= 15 and 1 / 20 <= pb["p"] <= 1 and pb["statistic"] >= 0 and pb["df"] == 1
    assert pb == bootstrap_test(df, D, "count", family="poisson", nsim=19, seed=3)  # reproducible
    if not check_r().get("ready_glmmtmb"):
        pytest.skip("glmmTMB not installed")
    nb = fit(df, Design(unit="unit", group="group"), "count", family="nbinom2", engine="glmmTMB")
    assert nb.term.notna().any()


def test_paired_min_p_counts_complete_units_only():
    # 5 units seen in both conditions, 1 unit seen in one condition only: 5 sign flips
    rng = np.random.default_rng(0)
    rows = [dict(unit=f"u{u}", cond=c, y=rng.normal()) for u in range(5) for c in ("A", "B")]
    rows.append(dict(unit="u5", cond="A", y=0.3))
    df = pd.DataFrame(rows)
    d = Design(unit="unit", group="cond", reference="A")
    r = permutation_test(df, d, "y")
    assert r["n_units"] == 5 and r["min_p"] == pytest.approx(2 / 32)
    assert audit(df, d, "y").min_permutation_p == pytest.approx(r["min_p"])
