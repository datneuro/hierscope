"""Audit intervals, unit x group effects, HTML report."""

import numpy as np
import pandas as pd
import pytest

from hierscope import Design, audit
from hierscope.audit import audit_intervals
from hierscope.simulate import simulate_continuous
from hierscope.stats import check_r, find_rscript
from hierscope.stats.rbridge import between_within_df

D = Design(unit="unit", group="group", subunit="subunit")


def _r_ok():
    return find_rscript() is not None and bool(check_r().get("ready_lme4"))


needs_r = pytest.mark.skipif(not _r_ok(), reason="R with lme4 and lmerTest not available")


def test_audit_intervals_contain_estimate_and_are_wider_with_few_units():
    few = simulate_continuous(n_units_per_group=3, n_subunits=6, icc_unit=0.3, rng=1)
    many = simulate_continuous(n_units_per_group=20, n_subunits=6, icc_unit=0.3, rng=1)
    a_few = audit(few, D, "y", intervals=100)
    a_many = audit(many, D, "y", intervals=100)
    lo, hi = a_few.intervals["icc_unit"]
    assert 0 <= lo <= hi <= 1
    w_few = np.subtract(*a_few.intervals["icc_unit"][::-1])
    w_many = np.subtract(*a_many.intervals["icc_unit"][::-1])
    assert w_few > w_many
    assert a_many.intervals["n_effective"][0] <= a_many.n_effective <= a_many.intervals["n_effective"][1] * 1.5
    assert "cluster-bootstrap" in str(a_few)


def test_audit_warns_with_few_units_and_intervals_default_off():
    df = simulate_continuous(n_units_per_group=3, n_subunits=4, rng=2)
    rep = audit(df, D, "y")
    assert rep.intervals is None
    assert any("imprecise" in m for m in rep.messages)


def test_audit_intervals_one_sample_layout():
    df = simulate_continuous(n_units_per_group=6, n_subunits=4, n_groups=1, rng=3).drop(columns="group")
    iv = audit_intervals(df, Design(unit="unit", subunit="subunit"), "y", n_boot=50)
    assert iv["n_boot"] == 50 and np.isfinite(iv["icc_unit"][0])


def _within_data(seed=0, n=8, slope_sd=1.0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n):
        b = rng.normal(0, slope_sd)  # unit-specific group effect, mean zero
        for g in ("A", "B"):
            for s in range(2):
                v = rng.normal(0, 0.2)
                for _ in range(30):
                    rows.append({"unit": f"u{u}", "group": g, "subunit": f"{g}{s}",
                                 "y": rng.normal(0, 1) + (b if g == "B" else 0) + v})
    return pd.DataFrame(rows)


def test_between_within_df_with_unit_by_group():
    df = _within_data()
    p = D.prepare(df)
    terms = ["(Intercept)", "hs_groupB"]
    old = between_within_df(p, D, terms, True)
    new = between_within_df(p, D, terms, True, unit_by_group=True)
    assert new["hs_groupB"] == 16 - 8 - 1  # unit x group cells - units - group terms
    assert old["hs_groupB"] > new["hs_groupB"]


@needs_r
def test_fit_within_design_adds_unit_by_group_and_widens_interval():
    from hierscope.stats import fit

    df = _within_data(seed=4)
    new = fit(df, D, "y")
    old = fit(df, D, "y", unit_by_group=False)
    gn = new[new.term.str.startswith("hs_group")].iloc[0]
    go = old[old.term.str.startswith("hs_group")].iloc[0]
    assert bool(gn["unit_by_group"]) and not bool(go["unit_by_group"])
    assert gn["df"] < go["df"]
    assert (gn["hi"] - gn["lo"]) > (go["hi"] - go["lo"])


def test_html_report_without_r(tmp_path):
    pytest.importorskip("matplotlib")
    from hierscope.html_report import html_report

    df = simulate_continuous(n_units_per_group=4, n_subunits=4, effect=0.5, rng=5)
    out = tmp_path / "r.html"
    doc = html_report(df, D, "y", out=out, models=False, intervals=30)
    assert out.exists() and doc.startswith("<!doctype html>")
    assert doc.count("data:image/png") >= 3
    for s in ("Design audit", "Recommended analysis", "unit-level t", "Sample-size planning", "95% GPQ ICC interval where supported"):
        assert s in doc


def test_report_cli(tmp_path):
    pytest.importorskip("matplotlib")
    from hierscope.cli import main

    df = simulate_continuous(n_units_per_group=3, n_subunits=3, rng=6)
    csv = tmp_path / "t.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / "rep.html"
    assert main(["report", str(csv), "--response", "y", "--unit", "unit", "--group", "group", "--subunit", "subunit",
                 "--no-models", "--intervals", "20", "-o", str(out)]) == 0
    assert out.exists()


@needs_r
def test_within_design_one_subunit_per_cell_drops_the_duplicate_effect():
    from hierscope.stats import fit, recommend

    df = _within_data(seed=2)
    df = df[df.subunit.str.endswith("0")]  # one field per unit and group
    g = fit(df, D, "y").query("term.str.startswith('hs_group')").iloc[0]
    assert bool(g["unit_by_group"]) and not bool(g["subunit_in_model"]) and bool(g["converged"])
    assert "(1|subunit)" not in recommend(df, D, "y").primary["label"]


@needs_r
def test_within_design_one_row_per_cell_equals_the_paired_test():
    from hierscope.stats import fit, unit_level_test

    df = _within_data(seed=3).groupby(["unit", "group"], as_index=False)["y"].mean()
    df["y"] += 3.0 * df["unit"].str[1:].astype(int)  # large unit effect: no variance at the boundary
    d = Design(unit="unit", group="group")
    g = fit(df, d, "y").query("term.str.startswith('hs_group')").iloc[0]
    assert not bool(g["unit_by_group"])
    assert g["p"] == pytest.approx(unit_level_test(df, d, "y")["p"], rel=1e-3)


@needs_r
def test_within_design_random_effects_are_chosen_per_replicate():
    from hierscope.stats import fit

    a = _within_data(seed=4)
    b = a.groupby(["unit", "group"], as_index=False)["y"].mean().assign(subunit="m")
    b["subunit"] = b["group"] + "0"
    out = fit(pd.concat([a.assign(rep=0), b.assign(rep=1)]), D, "y", rep="rep")
    g = out[out.term.astype(str).str.startswith("hs_group")].set_index("rep")
    assert bool(g.loc[0, "unit_by_group"]) and bool(g.loc[0, "subunit_in_model"])
    assert not bool(g.loc[1, "unit_by_group"]) and not bool(g.loc[1, "subunit_in_model"])


def test_shared_subunit_labels_warn():
    from hierscope.stats.rbridge import warn_shared_subunits

    df = _within_data(seed=5)
    df["subunit"] = df["subunit"].str[1:]
    with pytest.warns(UserWarning, match="more than one level"):
        warn_shared_subunits(D.prepare(df), D)


def test_contrast_variance_ratio():
    from hierscope import audit
    from hierscope.stats import unit_level_test

    df = _within_data(seed=6)
    a = audit(df, D, "y")
    r = unit_level_test(df, D, "y")
    se2_unit = (r["estimate"] / r["statistic"]) ** 2
    se2_row = sum(g.var(ddof=1) / len(g) for _, g in df.groupby("group")["y"])
    assert a.contrast_variance_ratio == pytest.approx(se2_unit / se2_row)
    assert any("unit effect cancels" in m for m in a.messages)
    assert audit(simulate_continuous(4, 4, rng=1), D, "y").contrast_variance_ratio is None


@needs_r
def test_wrong_lme4_standard_errors_are_replaced():
    """Poisson GLMMs whose finite-difference Hessian is wrong (SE about 100 times too small) are refitted."""
    from hierscope import Design
    from hierscope.simulate import simulate_counts
    from hierscope.stats import fit

    rng = np.random.default_rng(3)
    big = pd.concat([simulate_counts(16, 4, mu=5.0, sd_unit=0.3, sd_subunit=0.5, rng=rng).assign(rep=r) for r in range(60)],
                    ignore_index=True)
    d = Design(unit="unit", group="group", subunit="subunit")
    kw = dict(family="poisson", df_method="wald", rep="rep")
    off = fit(big, d, "count", se_check=False, retry=False, **kw)
    on = fit(big, d, "count", **kw)
    off, on = (o[o["term"].str.startswith("hs_group")].set_index("rep") for o in (off, on))
    wrong = off["se"] < 0.02
    assert on["se"].min() > 0.05
    assert (on.loc[wrong, "se_check"] != "").all()
    assert (on.loc[~wrong, "se"] / off.loc[~wrong, "se"]).between(0.95, 1.05).all()
