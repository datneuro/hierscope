"""Scope status of recommend() for designs the validation did not cover (16 Dec 2026)."""
import warnings

import numpy as np
import pandas as pd

from hierscope import Design
from hierscope.stats import recommend


def _within(units_both=4, only_a=2, only_b=2, shared_fields=False, seed=1):
    r = np.random.default_rng(seed)
    rows = []
    for u in range(units_both + only_a + only_b):
        gs = ("A", "B") if u < units_both else (("A",) if u < units_both + only_a else ("B",))
        for g in gs:
            for s in range(3):
                for _ in range(5):
                    rows.append(dict(unit=f"u{u}", group=g, field=str(s) if shared_fields else f"{g}{s}",
                                     y=r.normal() + 5, c=int(r.poisson(5))))
    return pd.DataFrame(rows)


def _rec(df, response="y", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return recommend(df, Design(unit="unit", group="group", subunit="field", **kw), response)


def test_incomplete_pairing_is_extrapolated():
    rec = _rec(_within())
    assert rec.scope_status == "extrapolated"
    assert any("incomplete pairing: 4 of 8 units" in x for x in rec.scope_reasons)


def test_complete_pairing_stays_validated():
    rec = _rec(_within(units_both=6, only_a=0, only_b=0))
    assert rec.scope_status == "validated" and not rec.scope_reasons


def test_group_crossed_with_subunits_is_outside_scope():
    rec = _rec(_within(units_both=6, only_a=0, only_b=0, shared_fields=True))
    assert rec.scope_status == "outside validated scope" and "crossed" in rec.scope_reasons[0]


def test_covariates_are_flagged():
    df = _within(units_both=6, only_a=0, only_b=0).assign(age=1.0)
    rec = _rec(df, covariates=("age",))
    assert rec.scope_status == "extrapolated" and any("covariates" in x for x in rec.scope_reasons)


def test_negative_binomial_label_names_the_unit_by_group_effect():
    rec = _rec(_within(units_both=6, only_a=0, only_b=0), response="c")
    nb = next(a for a in [rec.primary, *rec.alternatives] if a.get("family") == "nbinom2")
    assert "(1|unit:group)" in nb["label"]


def test_few_complete_pairs_make_the_paired_unit_test_primary():
    # two complete pairs plus four units observed in one group only: the marginal count (6 per group) must not
    # decide the below-four rule; the paired test on the two complete pairs is primary
    rec = _rec(_within(units_both=2, only_a=4, only_b=4))
    assert rec.primary.get("method") == "unit_level_test"
    assert rec.scope_status == "extrapolated"


def test_report_does_not_call_a_missing_prediction_acceptable():
    from hierscope import html_report as hr
    from hierscope.html_report import collect

    df = _within(units_both=6, only_a=0, only_b=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = collect(df, Design(unit="unit", group="group", subunit="field"), "y", models=False)
    fr = res["fpr"].copy()
    fr["fpr"] = np.nan
    res["fpr"] = fr
    out = hr._key_result(res, res.get("transform"))
    assert "not assessed" in out and "predicted rate &lt;= 6.5%" not in out and "predicted rate <= 6.5%" not in out
