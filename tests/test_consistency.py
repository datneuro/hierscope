"""Regression tests of the referee-driven 0.1.3 workflow changes."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hierscope import Design
from hierscope.audit import audit
from hierscope.fpr import icc_interval, predict_error_rates
from hierscope.html_report import _group_row, _key_result, collect, headline, html_report
from hierscope.report import effect_text, report_sections
from hierscope.stats import recommend, unit_level_test

D = Design(unit="unit", group="group", subunit="sub")


def table(n=4, within=False, groups=2):
    rng = np.random.default_rng(7)
    return pd.DataFrame([dict(unit=str(u) if within else f"{g}_{u}", group=str(g), sub=f"{g}_{u}_{s}",
                              y=float(20 + u + rng.normal() + g), exposure=float(1 + 9*g))
                         for g in range(groups) for u in range(n) for s in range(2) for _ in range(3)])


def test_offset_headline_compares_rates_and_preserves_exposure_in_models():
    df = table()
    df["y"] = (np.tile([8, 10, 12, 8, 10, 12], 8) + df.unit.str[-1].astype(int)) * df.exposure
    res = collect(df, D, "y", kind="count", offset="exposure", models=False, intervals=30)
    _, obj, scale = headline(res)
    assert obj["p"] == pytest.approx(1.)
    assert scale is None and "count/exposure" in obj["label"]
    assert res["recommendation"].scope_status == "extrapolated"
    assert all(a.get("offset") == "exposure" for a in res["recommendation"].alternatives if a["engine"] in ("lme4", "glmmTMB", "brms"))
    direct = unit_level_test(df, D, "y", offset="exposure")
    assert direct["p"] == obj["p"]
    assert "count/exposure" in report_sections(res["audit"], obj)["results"]


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_invalid_exposure_rejected(bad):
    df = table(); df.loc[0, "exposure"] = bad
    with pytest.raises(ValueError, match="exposure"):
        recommend(df, D, "y", kind="count", offset="exposure")


def test_paired_three_units_primary_and_label():
    df = table(3, within=True)
    r = recommend(df, D, "y", kind="continuous")
    assert r.primary["method"] == "unit_level_test"
    assert "paired t" in r.primary["label"] and "Welch" not in str(r)
    res = collect(df, D, "y", kind="continuous", models=False, intervals=30)
    assert headline(res)[0] == "primary"
    assert headline(res)[1]["p"] == pytest.approx(unit_level_test(df, D, "y")["p"])


@pytest.mark.parametrize("kind,n,within,groups,status", [
    ("continuous",4,False,2,"validated"), ("continuous",4,False,3,"outside validated scope"),
    ("binary",4,False,2,"extrapolated"), ("count",9,False,2,"extrapolated"),
    ("count",10,False,2,"extrapolated"), ("count",11,False,2,"extrapolated"),
    ("count",12,True,2,"extrapolated")])
def test_explicit_scope(kind,n,within,groups,status):
    rec = recommend(table(n, within, groups), D, "y", kind=kind)
    assert rec.scope_status == status
    assert f"scope: {status}" in str(rec)


@pytest.mark.parametrize("family,label,ratio", [("poisson","log rate ratio","rate ratio 2"),
    ("nbinom2","log rate ratio","rate ratio 2"), ("binomial","log odds ratio","odds ratio 2")])
def test_model_scale_labels_and_ratio(family,label,ratio):
    assert label in effect_text(np.log(2), .1, 1.2, family=family)
    assert ratio in effect_text(np.log(2), .1, 1.2, family=family)
    from hierscope.stats.engines import effect_metadata
    meta=effect_metadata(family)
    assert meta["family"]==family and meta["link"] == ("logit" if family=="binomial" else "log")
    assert meta["estimand"]==label


def test_gpq_audit_matches_predictor_decomposition():
    df = table(4, True)
    a = audit(df, D, "y", interval_method="gpq", intervals=200, seed=3)
    ic = icc_interval(df, D, "y", B=200, seed=3)
    assert a.variance["icc_unit"] == pytest.approx(ic["icc_unit"])
    assert a.intervals["icc_unit"] == pytest.approx((ic["icc_unit_lo"],ic["icc_unit_hi"]))
    assert a.variance["icc_unit_by_group"] == pytest.approx(ic["icc_unit_by_group"])
    assert a.intervals["method"] == "gpq"
    assert "GPQ" in str(a)
    boot = audit(df, D, "y", intervals=10)
    assert any("undercoverage" in m for m in boot.messages)
    assert "Undercoverage" in boot.intervals["warning"]
    with pytest.raises(ValueError,match="zero estimated total variance"):
        icc_interval(df.assign(y=1.),D,"y",B=20)


def test_nonconverged_finite_model_cannot_headline_and_diagnostics_visible(monkeypatch):
    import hierscope.stats as st
    fit = pd.DataFrame([dict(term="hs_group1", estimate=.693, lo=.1, hi=1.2, p=.02, converged=False,
                            singular=False, message="fallback optimizer failed", n_boot=97, n_boot_attempted=100,
                            n_boot_failed=3, n_boot_conv_warn=9, p_boot_converged=.08, n_obs=48)])
    monkeypatch.setattr(st, "find_rscript", lambda: "/fake/Rscript")
    monkeypatch.setattr(st, "fit", lambda *a, **k: fit.copy())
    res = collect(table(12), D, "y", kind="count", models=True, intervals=20)
    assert _group_row(res["model"]) is None
    assert headline(res)[0] == "unit"
    doc = html_report(table(12), D, "y", kind="count", models=True, intervals=20)
    for word in ("fallback optimizer failed", "n_boot_conv_warn: 9", "n_boot_failed: 3", "p_boot_converged: 0.08", "nonconverged"):
        assert word in doc
    assert "log rate ratio" in doc and "difference on log1p scale" in doc
    assert "forest plot: incompatible" not in doc
    assert "Valid</" not in doc and "valid</" not in doc


def test_questionable_converged_headline_is_flagged():
    res = collect(table(12), D, "y", kind="count", models=False, intervals=20)
    res["model_is_primary"] = True
    res["model"] = pd.DataFrame([dict(term="hs_group1", estimate=.2, lo=.1, hi=.3, p=.02,
                                          converged=True, singular=True, family="poisson")])
    assert "QUESTIONABLE FIT" in _key_result(res, None)


def test_outside_scope_html_does_not_crash():
    doc = html_report(table(groups=3), D, "y", kind="continuous", models=False, intervals=20)
    assert "outside validated scope" in doc


def test_plugin_and_python_default_scale_predictions_and_offsets_agree():
    path = Path(__file__).resolve().parents[1] / "apps/napari/src/napari_hierscope/_core.py"
    spec = importlib.util.spec_from_file_location("plugin_core", path)
    core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    df = table()
    df["y"] = np.exp(df.y)
    plugin = core.analyse_table(df, "y", "unit", "group", "sub")
    report = collect(df, D, "y", models=False, intervals=200)
    assert plugin["scale"] == report["transform"] == "log"
    pd.testing.assert_frame_equal(plugin["rates"], report["fpr"])
    df["y"] = np.round(df.y / 10000)
    plugin = core.analyse_table(df, "y", "unit", "group", "sub", offset="exposure", kind="count")
    report = collect(df, D, "y", kind="count", offset="exposure", models=False, intervals=200)
    assert plugin["test"]["p"] == report["primary_test"]["p"]
    pd.testing.assert_frame_equal(plugin["rates"], report["fpr"])


def test_bootstrap_p_is_headline_when_requested_and_diagnostics_label_quality():
    from hierscope.html_report import questionable_fit
    res = collect(table(12), D, "y", kind="count", models=False, intervals=20)
    res["model_is_primary"] = True
    res["model"] = pd.DataFrame([dict(term="hs_group1", estimate=.3, lo=.1, hi=.5, p=.01, p_boot=.12,
                                          converged=True, singular=False, message=np.nan, family="poisson",
                                          df_method="between-within", n_boot_conv_warn=0)])
    doc = _key_result(res, None)
    assert 'p = 0.12' in doc and "parametric bootstrap LRT" in doc
    assert 'QUESTIONABLE' not in doc
    assert not questionable_fit(res["model"].iloc[0])
    res["model"].loc[0,"n_boot_conv_warn"] = 2
    assert "QUESTIONABLE" in _key_result(res, None)


def test_convergence_summary_excludes_missing_p_and_preserves_denominators():
    path = Path(__file__).resolve().parents[1] / "benchmarks/fpr_validation/three_units/small_n_real.py"
    if not path.exists():
        pytest.skip("benchmarks are not included")
    spec = importlib.util.spec_from_file_location("small_n_revision", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    summary = module.convergence_summary(pd.DataFrame({"p_wald":[.01,.01,.6,np.nan],
        "p_corrected":[.02,.6,.6,np.nan],"converged":[False,True,True,False]}))
    assert summary["finite_p"] == 3 and summary["converged"] == 2
    assert summary["wald"] == pytest.approx(2/3)
    assert summary["wald_converged"] == .5 and summary["corrected_converged"] == 0


def test_gpq_variance_plot_contains_interaction_and_normalized_shares():
    matplotlib = pytest.importorskip("matplotlib"); matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hierscope.plot import audit_plot
    a = audit(table(4,True),D,"y",interval_method="gpq",intervals=20)
    ax = audit_plot(a)
    assert sum(bar.get_width() for bar in ax.patches) == pytest.approx(1)
    assert "Unit x group" in [t.get_text() for t in ax.get_legend().get_texts()]
    plt.close(ax.figure)


def benchmark(name, monkeypatch, *needed):
    """A script of benchmarks/ as a module; skips when the result tables it needs are not there."""
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    if not root.is_dir():
        pytest.skip("benchmarks are not included")
    monkeypatch.syspath_prepend(str(root))
    from _common import DEFAULT_OUT
    for f in needed:
        if not (DEFAULT_OUT/f).exists():
            pytest.skip(f"{f} is not in the results folder")
    spec = importlib.util.spec_from_file_location(Path(name).stem+"_revision",root/name)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module, DEFAULT_OUT


def test_table3_public_rows_are_reproduced(tmp_path, monkeypatch):
    import shutil
    tables = ("cellcoloc_cells.csv","idr0173_neuron_images.csv")
    module, results = benchmark("tab3_gpq.py",monkeypatch,"table3_gpq.csv",*tables)
    for name in tables:
        shutil.copyfile(results/name,tmp_path/name)
    module.main(tmp_path)
    saved = pd.read_csv(results/"table3_gpq.csv")
    saved = saved[saved.dataset!="NET"].reset_index(drop=True)
    assert len(saved) == 9
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"table3_gpq_without_net.csv"),saved[list(pd.read_csv(tmp_path/"table3_gpq_without_net.csv"))])


def test_table3_net_row_is_reproduced(monkeypatch):
    nets = "nets_image_entry/fov_comparison.csv"  # per-field table, available on request only
    module, results = benchmark("tab3_gpq.py",monkeypatch,"table3_gpq.csv",nets)
    saved = pd.read_csv(results/"table3_gpq.csv").set_index("dataset").loc["NET"]
    for key, value in module.net_row(results/nets).items():
        assert value == "NET" if key == "dataset" else saved[key] == (value if isinstance(value,str) else pytest.approx(value))


def test_oligomer_rates_of_the_abstract(monkeypatch):
    module, results = benchmark("fpr_validation/audit_comparisons.py",monkeypatch,"idr0173_neuron_images.csv","fpr_real_between.csv")
    t = module.oligomer_splits(results)  # stops if the image-level rates differ from the saved ones
    assert len(t) == 14
    assert [100*t.donor_rate.min(),100*t.donor_rate.max()] == pytest.approx([.95,5.4])
    assert [100*t.image_rate.min(),100*t.image_rate.max()] == pytest.approx([47.25,76.45])


def test_public_forest_rejects_mixed_estimands():
    from hierscope.plot import compare_methods
    with pytest.raises(ValueError,match="incompatible estimands"):
        compare_methods([dict(label="raw",estimate=1.,lo=0.,hi=2.,estimand="difference"),
                         dict(label="GLMM",estimate=.2,lo=.1,hi=.4,estimand="log rate ratio")])


def test_cli_report_defaults_to_recommended_scale_and_passes_offset(tmp_path,monkeypatch):
    from hierscope.cli import main
    import hierscope.html_report as hr
    # The package exports html_report as a function; import its module explicitly.
    import importlib
    module = importlib.import_module("hierscope.html_report")
    df=table();f=tmp_path/"data.csv";df.to_csv(f,index=False)
    called=[]
    monkeypatch.setattr(module,"html_report",lambda *a,**k: called.append(k) or "")
    args=["report",str(f),"--unit","unit","--group","group","--subunit","sub","--response","y","--offset","exposure","--no-models"]
    assert main(args)==0
    assert called[-1]["transform"]=="recommended" and called[-1]["offset"]=="exposure"
    main(args+["--transform","none"])
    assert called[-1]["transform"] is None


def test_permutation_offset_and_transformed_rate_metadata():
    from hierscope.stats import permutation_test
    from hierscope.stats.engines import rate_data
    df=table()
    a=permutation_test(df,D,"y",offset="exposure",n_perm=100,seed=8)
    b=permutation_test(rate_data(df,"y","exposure"),D,"y",n_perm=100,seed=8)
    assert a["p"]==b["p"] and "count/exposure" in a["estimand"]
    c=unit_level_test(df,D,"y",offset="exposure",transform=np.log)
    assert "log(count/exposure)" in c["estimand"]


def test_all_parts_have_the_same_version():
    """Package, plugin, browser application, installers and citation file are released under one number."""
    import re
    root = Path(__file__).resolve().parents[1]
    where = {"pyproject.toml": r'^version = "(.+)"', "src/hierscope/__init__.py": r'^__version__ = "(.+)"', "CITATION.cff": r"^version: (.+)",
             "apps/napari/pyproject.toml": r'^version = "(.+)"', "apps/napari/src/napari_hierscope/__init__.py": r'^__version__ = "(.+)"',
             "webapp/app.js": r'^var VERSION="([^"]+)"', "webapp/hierscope_fpr.html": r'^var VERSION="([^"]+)"',
             "apps/installer/construct.yaml": r"^version: (.+)", "apps/installer/windows/construct.yaml": r"^version: (.+)",
             "CHANGELOG.md": r"\A# Changelog\s+## (\S+)"}
    found = {f: re.search(p, (root / f).read_text(encoding="utf-8"), re.M).group(1) for f, p in where.items()}
    assert len(set(found.values())) == 1, found
    v = found["pyproject.toml"]
    for f in ("apps/installer/construct.yaml", "apps/installer/windows/construct.yaml"):
        text = (root / f).read_text(encoding="utf-8")
        assert f"wheels/hierscope-{v}-py3-none-any.whl:" in text and f"wheels/napari_hierscope-{v}-py3-none-any.whl:" in text
