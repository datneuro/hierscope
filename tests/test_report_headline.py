"""The HTML report leads with the recommended analysis, with and without R (fix of December 2026).

With few units per group, counts are recommended a unit-level t on mean log(1 + count); the count GLMM is only an
alternative. The report used to headline the GLMM Wald p-value whenever R was installed.
"""

import numpy as np
import pytest

from hierscope import Design
from hierscope.html_report import _group_row, collect, headline, html_report
from hierscope.report import _p
from hierscope.simulate import simulate_counts
from hierscope.stats import unit_level_test
from hierscope.stats.rbridge import check_r, find_rscript

D = Design(unit="unit", group="group", subunit="subunit")


def _r_ok():
    return find_rscript() is not None and bool(check_r().get("ready_lme4"))


def _few_unit_counts():
    df = simulate_counts(n_units_per_group=4, n_subunits=5, mu=6.0, log_rr=0.4, rng=np.random.default_rng(3))
    df["count"] = df["count"].astype(int)
    return df


def _check_headline(res, df):
    kind, obj, scale = headline(res)
    assert kind == "primary" and scale == "log1p"
    assert obj["label"].startswith("unit-level t on mean log(1 + count)")
    ref = unit_level_test(df, D, "count", transform=np.log1p)
    assert obj["p"] == pytest.approx(ref["p"])
    assert obj["transform"] == "log1p"


def test_headline_without_r(monkeypatch):
    import hierscope.stats as st

    monkeypatch.setattr(st, "find_rscript", lambda: None)
    df = _few_unit_counts()
    res = collect(df, D, "count", models=True, intervals=0)
    assert res["model"] is None
    _check_headline(res, df)


@pytest.mark.skipif(not _r_ok(), reason="R with lme4 not available")
def test_headline_with_r_is_not_the_alternative_glmm(tmp_path):
    df = _few_unit_counts()
    res = collect(df, D, "count", models=True, bootstrap=0, intervals=0)
    assert not res["model_is_primary"]  # the GLMM was fitted as an alternative ...
    alt = _group_row(res["model"])
    assert alt is not None and np.isfinite(alt["p"])  # ... and the fit succeeded
    _check_headline(res, df)
    ref = unit_level_test(df, D, "count", transform=np.log1p)
    assert not np.isclose(alt["p"], ref["p"])  # the two p-values differ, so the headline test below is meaningful
    doc = html_report(df, D, "count", out=tmp_path / "r.html", models=True, bootstrap=0, intervals=0)
    main = doc.split("<h2>Main result</h2>", 1)[1].split("</div>", 1)[0]
    assert "Unit-level t on mean log(1 + count)" in main
    assert f'<p class="p">{_p(ref["p"]).replace("<", "&lt;")}</p>' in main
    assert "GLMM" not in main.split('<p class="muted">')[0]
    # the methods/results paragraph reports the same test
    assert "log(1 + x) scale" in doc.split("<b>Results.</b>", 1)[1]


@pytest.mark.skipif(not _r_ok(), reason="R with lme4 not available")
def test_headline_is_the_model_when_the_model_is_primary():
    df = simulate_counts(n_units_per_group=10, n_subunits=3, mu=6.0, rng=np.random.default_rng(4))
    res = collect(df, D, "count", models=True, intervals=0)
    assert res["model_is_primary"]
    kind, _, _ = headline(res)
    assert kind == "model"


def test_headline_scale_follows_the_recommended_test():
    # binary outcome, few units: the recommended unit-level test is on raw proportions even if the caller asks log1p
    r = np.random.default_rng(2)
    import pandas as pd

    df = pd.DataFrame([{"group": g, "unit": f"{g}{u}", "subunit": f"{g}{u}s{s}", "y": int(r.random() < 0.3 + 0.2 * (g == "B"))}
                       for g in ("A", "B") for u in range(4) for s in range(3) for _ in range(6)])
    res = collect(df, D, "y", kind="binary", transform="log1p", models=False, intervals=0)
    kind, obj, scale = headline(res)
    assert kind == "primary" and scale is None
    doc = html_report(df, D, "y", kind="binary", transform="log1p", models=False, intervals=0)
    results = doc.split("<b>Results.</b>", 1)[1].split("</p>", 1)[0]
    assert "Group comparison: difference" in results and "log(1 + x) scale" not in results.split("Group comparison")[1]
