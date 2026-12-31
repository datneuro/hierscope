"""HTML report: p-values labelled by the test that produced them, and no independent-group power for paired
designs."""

import numpy as np
import pandas as pd
import pytest

from hierscope import Design
from hierscope.html_report import collect, html_report, model_label
from hierscope.simulate import simulate_counts

D = Design(unit="unit", group="group", subunit="subunit")


def test_model_label_names_the_test_actually_run():
    boot = "Poisson GLMM (1|unit), parametric bootstrap LRT (B = 1000)"
    assert model_label(boot, "between-within") == "Poisson GLMM (1|unit), between-within df"
    assert model_label(boot, "wald") == "Poisson GLMM (1|unit), Wald z test"
    assert model_label("binomial GLMM (1|unit), between-within df", "between-within") == \
        "binomial GLMM (1|unit), between-within df"
    assert model_label("LMM (1|unit) + (1|unit:subunit)", "satterthwaite") == \
        "LMM (1|unit) + (1|unit:subunit), Satterthwaite df"
    assert "bootstrap" not in model_label(boot, None)


def _few_unit_counts():
    df = simulate_counts(n_units_per_group=4, n_subunits=5, mu=6.0, log_rr=0.4, rng=np.random.default_rng(3))
    df["count"] = df["count"].astype(int)
    return df


def _fake_fit(p_boot):
    """Stand-in for hierscope.stats.fit: coefficient p 0.0123 (between-within df), bootstrap p 0.234 (or none)."""

    def fit(df, design, response, bootstrap=0, **kw):
        return pd.DataFrame([{"term": "hs_grouptreated", "estimate": 0.4, "se": 0.1, "lo": 0.1, "hi": 0.7,
                              "p": 0.0123, "statistic": 4.0, "df": 6.0, "df_method": "between-within",
                              "n_obs": len(df), "p_boot": p_boot if bootstrap else np.nan}])
    return fit


@pytest.mark.parametrize("bootstrap", [0, 99])
def test_comparison_rows_are_labelled_by_their_test(monkeypatch, bootstrap):
    import hierscope.stats as st

    monkeypatch.setattr(st, "find_rscript", lambda: "/usr/bin/false")
    monkeypatch.setattr(st, "fit", _fake_fit(0.234))
    res = collect(_few_unit_counts(), D, "count", models=True, bootstrap=bootstrap, intervals=0)
    c = res["comparison"].set_index("label")
    coef = [lab for lab in c.index if "GLMM" in lab]
    assert len(coef) == 1 and "bootstrap" not in coef[0] and coef[0].endswith("between-within df")
    assert c.loc[coef[0], "p"] == pytest.approx(0.0123)
    boot = [lab for lab in c.index if "bootstrap" in lab]
    if bootstrap:
        assert boot == [f"same model, parametric bootstrap LRT (B = {bootstrap})"]
        assert c.loc[boot[0], "p"] == pytest.approx(0.234)
    else:
        assert boot == []  # no bootstrap was run, so no row may carry its name


def _within_design(seed=5, n_units=6):
    r = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        a = r.normal(0, 1)
        for g in ("ctrl", "treated"):
            ag = r.normal(0, 0.3)
            for s in range(3):
                b = r.normal(0, 0.5)
                for _ in range(8):
                    rows.append({"unit": f"m{u}", "group": g, "subunit": f"m{u}_{g}_{s}", "y": a + ag + b + r.normal()})
    return pd.DataFrame(rows)


def test_paired_design_has_no_independent_group_power(tmp_path):
    df = _within_design()
    res = collect(df, D, "y", models=False, intervals=0)
    assert res["audit"].summary.get("group_layout") == "within"
    assert res["power"] is None and "paired" in res["power_note"]
    doc = html_report(df, D, "y", out=tmp_path / "w.html", models=False, intervals=0)
    plan = doc.split("<h2>4. Sample-size planning</h2>", 1)[1]
    assert "units / group" not in plan and "paired design" in plan


def test_between_design_keeps_the_power_table(tmp_path):
    df = _few_unit_counts()
    res = collect(df, D, "count", models=False, intervals=0)
    assert res["power"] is not None and res["power_note"] is None
    doc = html_report(df, D, "count", out=tmp_path / "b.html", models=False, intervals=0)
    assert "units / group" in doc.split("<h2>4. Sample-size planning</h2>", 1)[1]


def test_methods_text_names_the_wald_test():
    """report_sections: a Wald fit is described as a Wald z test, not 'wald degrees of freedom (NA)' (16 Dec 2026)."""
    from hierscope.audit import audit
    from hierscope.report import report_sections

    r = np.random.default_rng(3)
    df = pd.DataFrame([{"unit": f"{g}{u}", "group": g, "subunit": f"{g}{u}s{s}", "y": r.normal()}
                       for g in ("a", "b") for u in range(4) for s in range(3) for _ in range(5)])
    d = Design(unit="unit", group="group", subunit="subunit")
    fit = pd.DataFrame([{"term": "hs_groupb", "estimate": 0.1, "lo": -0.2, "hi": 0.4, "p": 0.5, "df": np.nan,
                         "df_method": "wald", "family": "poisson", "engine": "glmmTMB"}])
    text = " ".join(report_sections(audit(df, d, "y"), fit).values())
    assert "Wald z test" in text and "degrees of freedom (NA)" not in text and "wald degrees" not in text
