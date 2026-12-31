import numpy as np
import pandas as pd
import pytest

from hierscope import Design, audit
from hierscope.report import report
from hierscope.simulate import simulate_continuous
from hierscope.stats import adjust_pvalues, permutation_test, compare_by, unit_level_test

D = Design(unit="unit", group="group", subunit="subunit", reference="A")


def test_adjust_pvalues_matches_textbook():
    p = [0.01, 0.04, 0.03, 0.20, np.nan]
    holm = adjust_pvalues(p, "holm")
    assert holm[:4] == pytest.approx([0.04, 0.09, 0.09, 0.20])
    assert np.isnan(holm[4])
    bh = adjust_pvalues(p, "fdr_bh")
    assert bh[:4] == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20])
    assert adjust_pvalues(p, "bonferroni")[:4] == pytest.approx([0.04, 0.16, 0.12, 0.80])


def test_compare_by_adjusts_across_strata():
    parts = [simulate_continuous(4, 3, 5, icc_unit=0.3, rng=s).assign(region=r) for s, r in enumerate("xyz")]
    df = pd.concat(parts, ignore_index=True)
    t = compare_by(df, D, "y", by="region")
    assert list(t["region"]) == ["x", "y", "z"]
    assert (t["p_adj"] >= t["p"] - 1e-12).all()
    tp = compare_by(df, D, "y", by="region", test=permutation_test, method="fdr_bh")
    assert "min_p" in tp and (tp["adjust"] == "fdr_bh").all()


def test_report_paragraph():
    df = simulate_continuous(3, 4, 10, icc_unit=0.3, rng=3)
    rep = audit(df, D, "y")
    txt = report(rep, unit_level_test(df, D, "y"))
    assert "design effect" in txt and "6 experimental units (unit)" in txt and "nested subunits" in txt
    assert "smallest two-sided p attainable" in txt and "unit-level Welch t on 6 units" in txt
    assert report(rep).endswith(".")
    txt = report(rep, permutation_test(df, D, "y"))
    assert "0.1" in txt


def test_report_states_log_scale_and_ratio():
    from hierscope.report import report_sections
    df = simulate_continuous(3, 4, 10, icc_unit=0.3, rng=4)
    df = df.assign(y=np.exp(df["y"]))
    s = report_sections(audit(df, D, "y", transform=np.log), unit_level_test(df, D, "y", transform=np.log))
    assert "natural logarithm" in s["methods"]
    assert "on the log scale" in s["results"] and "ratio of geometric means" in s["results"]
    assert "log" not in report_sections(audit(df, D, "y"), unit_level_test(df, D, "y"))["results"]


def test_html_report_leads_with_key_result():
    from hierscope.html_report import html_report
    df = simulate_continuous(3, 4, 10, icc_unit=0.3, rng=5)
    h = html_report(df, D, "y", models=False, intervals=0)
    top = h[:h.index("1. Design audit")]
    assert "Main result" in top and ("p = " in top or "p &lt; 0.001" in top)
    assert "data:image/svg+xml;base64," in top  # logo embedded
    assert "Experimental unit" in top
    assert "<b>Methods.</b>" in h and "<b>Results.</b>" in h
