import numpy as np
import pandas as pd
import pytest

from hierscope import Design, audit, power_table, variance_components
from hierscope.audit import design_effect
from hierscope.design import GROUP, SUBUNIT, UNIT, DesignError, unit_means
from hierscope.plan import optimal_subunits, power
from hierscope.simulate import simulate_continuous


def test_prepare_and_layout():
    df = simulate_continuous(3, 4, 5, rng=1)
    d = Design(unit="unit", group="group", subunit="subunit")
    p = d.prepare(df)
    assert {GROUP, UNIT, SUBUNIT} <= set(p.columns)
    assert d.group_layout(p) == "between"
    # subunit labels repeat across units but composite ids are unique per unit
    assert p.groupby(SUBUNIT)[UNIT].nunique().max() == 1
    s = d.summary(p)
    assert s.units_per_group == {"A": 3, "B": 3}
    assert s.subunits_per_unit["min"] == 4


def test_within_layout_and_missing_column():
    df = pd.DataFrame({"u": [1, 1, 2, 2], "g": ["a", "b", "a", "b"], "y": [1.0, 2, 3, 4]})
    d = Design(unit="u", group="g")
    assert d.group_layout(d.prepare(df)) == "within"
    with pytest.raises(DesignError):
        Design(unit="donor").prepare(df)


def test_unit_means_two_stage():
    df = pd.DataFrame({"u": ["a"] * 4, "s": [1, 1, 1, 2], "y": [0.0, 0.0, 0.0, 4.0]})
    d = Design(unit="u", subunit="s")
    um = unit_means(df, d, "y")
    # subunit means 0 and 4 -> unit mean 2 (not the row mean 1)
    assert um["y"].iloc[0] == pytest.approx(2.0)


def test_variance_components_recover_truth():
    df = simulate_continuous(40, 8, 15, icc_unit=0.3, icc_subunit=0.15, effect=0.5, rng=7)
    d = Design(unit="unit", group="group", subunit="subunit")
    vc = variance_components(df, d, "y")
    assert vc.levels == "unit/subunit/row"
    assert vc.icc_unit == pytest.approx(0.3, abs=0.08)
    assert vc.icc_subunit == pytest.approx(0.15, abs=0.04)
    assert vc.sigma2_resid == pytest.approx(0.55, abs=0.03)


def test_design_effect_balanced_formula():
    rows = []
    rng = np.random.default_rng(0)
    for u in range(30):
        for s in range(5):
            for r in range(10):
                rows.append({"unit": u, "sub": s, "y": rng.normal()})
    df = pd.DataFrame(rows)
    d = Design(unit="unit", subunit="sub")
    from hierscope.audit import VarianceComponents

    vc = VarianceComponents(0.2, 0.1, 0.7, "unit/subunit/row")
    de = design_effect(df, d, vc)
    assert de == pytest.approx(1 + (50 - 1) * 0.2 + (10 - 1) * 0.1)


def test_audit_messages_and_min_p():
    df = simulate_continuous(3, 4, 10, icc_unit=0.3, rng=3)
    rep = audit(df, Design(unit="unit", group="group", subunit="subunit"), "y")
    assert rep.n_units == 6
    assert rep.min_permutation_p == pytest.approx(0.1)
    assert any("cannot reach p < 0.05" in m for m in rep.messages)
    assert rep.n_effective < rep.n_rows
    assert "ICC" in str(rep)


def test_counts_one_row_per_subunit():
    from hierscope.simulate import simulate_counts

    df = simulate_counts(10, 6, rng=2)
    rep = audit(df, Design(unit="unit", group="group", subunit="subunit"), "count")
    assert rep.variance["levels"] == "unit/subunit(=row)"


def test_power_behaviour():
    assert power(5, 4, 10, 0.2, 0.1, 0.0) == pytest.approx(0.05, abs=1e-6)
    t = power_table(0.2, 0.1, 1.0, units=(3, 6, 10), subunits=(2, 8))
    p3 = t[(t.units == 3) & (t.subunits_per_unit == 8)].power.item()
    p10 = t[(t.units == 10) & (t.subunits_per_unit == 8)].power.item()
    assert p10 > p3
    # more subunits help, but with diminishing returns when ICC_unit dominates
    assert power(6, 16, 10, 0.4, 0.05, 1.0) - power(6, 8, 10, 0.4, 0.05, 1.0) < 0.05
    assert optimal_subunits(0.2, 0.1, 10, cost_unit=10, cost_subunit=1) > 1
