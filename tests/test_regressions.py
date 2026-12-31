"""Regression checks for behaviour corrected during development."""

import warnings

import numpy as np
import pandas as pd
import pytest

from hierscope import Design
from hierscope.design import UNIT
from hierscope.acquisition import AcquisitionProfile, apply_profile, suggest_sequential_mode
from hierscope.coloc import block_shuffle, costes_test, effective_block
from hierscope.objects import build_objects, min_voxels, physical_footprint
from hierscope.preprocess import normalize
from hierscope.simulate import simulate_counts
from hierscope.spatial import sample_in_mask
from hierscope.stats import infer_kind, recommend
from hierscope.stats.rbridge import find_rscript, model_rows

D = Design(unit="unit", group="group", subunit="subunit")
def _r_ok():
    if find_rscript() is None:
        return False
    from hierscope.stats.rbridge import check_r

    return bool(check_r().get("ready_lme4"))


needs_r = pytest.mark.skipif(not _r_ok(), reason="R with lme4 and lmerTest not available")


def test_physical_footprint_is_anisotropic():
    fp = physical_footprint(1.0, (0.42, 0.284, 0.284))
    assert fp.shape == (5, 7, 7)  # half-widths 2 voxels in z (0.84 um), 3 in-plane (0.85 um)
    fp2 = physical_footprint(1.0, (2.0, 0.25, 0.25))
    assert fp2.shape[0] == 1  # z-step larger than the radius: closing within planes only


def test_min_volume_rounds_up():
    assert min_voxels(5.0, 2.0) == 3  # 4 um^3 (2 voxels) must not pass a 5 um^3 threshold
    assert min_voxels(4.0, 2.0) == 2
    m = np.zeros((1, 10, 10), bool)
    m[0, 1:3, 1] = True  # 2 voxels = 4 um^3
    vox = (1.0, 1.0, 2.0)
    assert build_objects("a", {"a": m}, vox, min_volume_um3=5.0).max() == 0
    assert build_objects("a", {"a": m}, vox, min_volume_um3=5.0, morphology_mode="voxel").max() == 1


def test_closing_stays_within_mask():
    m = np.zeros((1, 20, 20), bool)
    m[0, 5:15, 5] = True
    m[0, 5:15, 8] = True
    within = np.zeros_like(m)
    within[0, :, :7] = True
    within[0, :, 8:] = True  # column 7 (the gap) is outside the tissue mask
    lab = build_objects("a", {"a": m}, (1.0, 1.0, 1.0), closing_radius_um=2.0, within=within)
    assert not (lab[0, :, 7] > 0).any()


def test_bit_depth_guess_warns():
    with pytest.warns(UserWarning, match="bit depth not given"):
        normalize(np.full((2, 4, 4), 100, np.uint16))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        normalize(np.full((2, 4, 4), 100, np.uint16), bit_depth=12)


def test_auto_sequential_uncertain_keeps_stack():
    rng = np.random.default_rng(0)
    arr = rng.normal(size=(2, 4, 16, 16)).astype(np.float32)  # no z-structure: scores similar
    assert suggest_sequential_mode(arr)["uncertain"]
    info = {}
    with pytest.warns(UserWarning, match="uncertain"):
        out = apply_profile(arr, AcquisitionProfile(channels=["a", "b"], sequential_mode="auto"), info)
    assert np.array_equal(out, arr) and info["sequential_mode_used"] == "none" and info["sequential_uncertain"]
    const = np.ones((2, 4, 8, 8), np.float32)  # correlations not computable
    assert suggest_sequential_mode(const)["uncertain"]


def test_block_shuffle_keeps_blocks_on_short_axes():
    arr = np.arange(3 * 12 * 12).reshape(3, 12, 12)
    assert effective_block(arr.shape, (5, 4, 4)) == (3, 4, 4)
    out = block_shuffle(arr, (5, 4, 4), np.random.default_rng(1))
    # every 3x4x4 block is moved intact (not shuffled voxel-wise)
    blocks = {out[:, y:y + 4, x:x + 4].tobytes() for y in range(0, 12, 4) for x in range(0, 12, 4)}
    orig = {arr[:, y:y + 4, x:x + 4].tobytes() for y in range(0, 12, 4) for x in range(0, 12, 4)}
    assert blocks == orig


def test_costes_reports_too_few_blocks():
    rng = np.random.default_rng(0)
    a = rng.random((2, 20, 20))
    b = a + rng.random((2, 20, 20))
    res = costes_test(a, b, np.ones_like(a, bool), (1.0, 1.0, 1.0), block_um=(2, 10, 10), n_perm=10)
    assert np.isnan(res["p_costes"]) and res["n_blocks"] == 4 and "no Costes null" in res["null_note"]


def test_zero_null_weights_raise_clear_error():
    mask = np.ones((2, 5, 5), bool)
    with pytest.raises(ValueError, match="null weights are zero"):
        sample_in_mask(mask, 10, (1, 1, 1), np.random.default_rng(0), weights=np.zeros(mask.shape))


def test_binary_kind_and_offset_note():
    assert infer_kind([0, 1, 1, 0]) == "binary"
    df = simulate_counts(3, 4, rng=0)
    df["pos"] = (df["count"] > df["count"].median()).astype(int)
    rec = recommend(df, D, "pos")
    assert rec.kind == "binary" and rec.primary["method"] == "unit_level_test"
    assert any("treated as binary" in n for n in rec.notes)
    assert recommend(df, D, "pos", kind="count").kind == "count"
    df["area"] = 1.0
    rec = recommend(df, D, "count", offset="area")
    assert rec.primary["offset"] == "area"
    assert "count/exposure" in rec.primary["label"]
    assert any("average count/area" in n for n in rec.notes)


def test_model_rows_drops_unusable_rows():
    p = D.prepare(simulate_counts(3, 4, rng=0))
    p.loc[p.index[:2], "count"] = np.nan
    p.loc[p.index[2], "count"] = 0
    with pytest.warns(UserWarning, match="3 of"):
        kept = model_rows(p, "count", ["count"], transform="log")
    assert len(kept) == len(p) - 3


@needs_r
def test_fit_uses_filtered_rows_for_df_and_n_obs():
    from hierscope.stats import fit

    df = simulate_counts(4, 3, rng=1)
    p = D.prepare(df)
    # remove all rows of one unit by making the response missing
    p.loc[p[UNIT] == p[UNIT].iloc[0], "count"] = np.nan
    with pytest.warns(UserWarning, match="rows dropped"):
        out = fit(p, D, "count", family="poisson")
    g = out[out.term.str.startswith("hs_group")].iloc[0]
    assert g.n_obs == len(p) - 3 and g.n_dropped == 3
    assert g.df == 8 - 1 - 2  # 7 units remain, 2 unit-level fixed effects


@needs_r
def test_bootstrap_reports_refit_counts():
    from hierscope.stats import bootstrap_test

    df = simulate_counts(4, 4, mu=6, rng=2)
    pb = bootstrap_test(df, D, "count", family="poisson", nsim=19, seed=3)
    assert pb["n_boot_attempted"] == 19
    assert pb["n_boot"] + pb["n_boot_failed"] == 19
    assert 0 <= pb["n_boot_conv_warn"] <= pb["n_boot"]
    assert np.isfinite(pb["p_converged"]) or pb["n_boot"] == pb["n_boot_conv_warn"]


# ---- second review round


def test_no_small_objects_after_closing_and_mask_cut():
    rng = np.random.default_rng(3)
    for _ in range(20):
        m = rng.random((4, 24, 24)) > 0.55
        within = rng.random((4, 24, 24)) > 0.2
        lab = build_objects("a", {"a": m}, (1.0, 1.0, 1.0), min_volume_um3=4.0, closing_radius_um=1.0, within=within)
        sizes = np.bincount(lab.ravel())[1:]
        assert sizes.size == 0 or sizes.min() >= 4


def test_costes_without_finite_null_returns_no_p(monkeypatch):
    import hierscope.coloc as coloc

    rng = np.random.default_rng(0)
    a = rng.random((4, 30, 30))
    b = a + rng.random((4, 30, 30))
    monkeypatch.setattr(coloc, "block_shuffle", lambda arr, blk, r: np.ones_like(arr))
    res = coloc.costes_test(a, b, np.ones_like(a, bool), (1.0, 1.0, 1.0), block_um=(1, 3, 3), n_perm=5)
    assert np.isnan(res["p_costes"]) and res["n_perm"] == 0 and "no finite null" in res["null_note"]


@needs_r
def test_subunit_effect_decided_after_filtering_and_n_dropped_per_rep():
    from hierscope.simulate import simulate_continuous
    from hierscope.stats import fit

    df = simulate_continuous(3, 4, 1, effect=0.0, rng=4)  # one row per subunit
    extra = df.iloc[[0]].copy()
    extra["y"] = np.nan  # a second row in one subunit, but without a response
    df2 = pd.concat([df, extra], ignore_index=True)
    with pytest.warns(UserWarning, match="rows dropped"):
        out = fit(df2, D, "y")
    assert out["sd_subunit"].isna().all() and (out["n_dropped"] == 1).all()

    reps = pd.concat([df.assign(rep=0), df.assign(rep=1)], ignore_index=True)
    reps.loc[reps.index[-2:], "y"] = np.nan  # two rows of replicate 1
    reps.loc[reps.index[0], "unit"] = np.nan  # one row of replicate 0, removed by Design.prepare
    with pytest.warns(UserWarning, match="rows dropped"):
        out = fit(reps, D, "y", rep="rep")
    by_rep = out.groupby(out["rep"].astype(str))["n_dropped"].first().to_dict()
    assert by_rep == {"0": 1, "1": 2}


# ---- third review round


@needs_r
def test_singular_fit_is_converged_and_flagged_singular():
    from hierscope.stats import fit

    rng = np.random.default_rng(1)
    df = pd.DataFrame({"unit": np.repeat([f"u{i}" for i in range(6)], 5),
                       "group": np.repeat(["A", "B"], 15)})
    df["subunit"] = [f"s{i}" for i in range(30)]
    df["count"] = rng.poisson(3, len(df))  # no unit variance: singular fit
    out = fit(df, Design(unit="unit", group="group"), "count", family="poisson")
    g = out[out.term.str.startswith("hs_group")].iloc[0]
    assert bool(g.singular) and bool(g.converged)  # singular, but not a convergence failure


@needs_r
def test_subunit_effect_chosen_per_replicate():
    from hierscope.simulate import simulate_continuous
    from hierscope.stats import fit

    one = simulate_continuous(3, 4, 1, rng=5).assign(rep=0)  # one row per subunit
    many = simulate_continuous(3, 4, 5, rng=6).assign(rep=1)  # several rows per subunit
    out = fit(pd.concat([one, many], ignore_index=True), D, "y", rep="rep")
    by_rep = out.groupby(out["rep"].astype(str))["subunit_in_model"].first().to_dict()
    assert by_rep == {"0": False, "1": True}
    assert out[out["rep"].astype(str) == "0"]["sd_subunit"].isna().all()


@needs_r
def test_bootstrap_without_retry_runs():
    from hierscope.stats import bootstrap_test

    df = simulate_counts(3, 4, mu=3, rng=7)
    a = bootstrap_test(df, D, "count", family="poisson", nsim=19, seed=1, boot_retry=False)
    assert a["n_boot_retried"] == 0 and np.isfinite(a["p_first_attempt"])


# ---- fourth review round


@needs_r
def test_main_fit_rescued_when_first_optimizer_fails():
    from hierscope.stats import fit

    df = simulate_counts(4, 4, mu=4, rng=8)
    out = fit(df, D, "count", family="poisson", optimizer="no_such_optimizer")
    g = out[out.term.str.startswith("hs_group")].iloc[0]
    assert np.isfinite(g.estimate) and g.optimizer in ("Nelder_Mead", "nloptwrap")
    assert "refitted with other optimizers" in str(g.message)
    ref = fit(df, D, "count", family="poisson")
    r = ref[ref.term.str.startswith("hs_group")].iloc[0]
    assert abs(g.estimate - r.estimate) < 1e-3 and r.optimizer == "default"
    bad = fit(df, D, "count", family="poisson", optimizer="no_such_optimizer", retry=False)
    assert bad.term.isna().all() and str(bad.message.iloc[0]).startswith("ERROR")  # failure reported


# ---- fifth review round


@needs_r
def test_batch_with_one_failed_replicate():
    from hierscope.stats import fit

    ok = simulate_counts(3, 4, mu=4, rng=9).assign(rep=0)
    bad = simulate_counts(3, 4, mu=4, rng=10)
    bad = bad[bad["unit"] == bad["unit"].iloc[0]].assign(rep=1)  # one unit and one group: cannot be fitted
    for boot in (0, 9):
        out = fit(pd.concat([ok, bad], ignore_index=True), D, "count", family="poisson", rep="rep", bootstrap=boot)
        r0 = out[out["rep"].astype(str) == "0"]
        r1 = out[out["rep"].astype(str) == "1"]
        assert r0["term"].notna().all() and (r0["optimizer"] == "default").any()
        assert r1["term"].isna().all() and r1["optimizer"].isna().all()
        assert str(r1["message"].iloc[0]).startswith("ERROR")


# ---- Gemini review


def test_log_of_zero_is_missing_not_infinite():
    from hierscope import audit
    from hierscope.stats import unit_level_test

    df = simulate_counts(3, 4, mu=4, rng=11).assign(y=lambda d: d["count"] + 1.0)
    df.loc[df.index[0], "y"] = 0.0
    with pytest.warns(UserWarning, match="not finite after the transform"):
        rep = audit(df, D, "y", transform=np.log)
    assert all(np.isfinite(v) for v in rep.variance.values() if isinstance(v, float)) and rep.n_rows == len(df) - 1
    with pytest.warns(UserWarning):
        r = unit_level_test(df, D, "y", transform=np.log)
    assert np.isfinite(r["estimate"]) and np.isfinite(r["p"])


def test_model_rows_family_ranges():
    p = D.prepare(simulate_counts(3, 4, rng=12))
    p["b"] = [0, 1, 2, 1] * (len(p) // 4)
    with pytest.warns(UserWarning):
        assert set(model_rows(p, "b", ["b"], family="binomial")["b"]) == {0, 1}
    p["r"] = np.linspace(0, 1, len(p))
    with pytest.warns(UserWarning):
        kept = model_rows(p, "r", ["r"], family="beta")
    assert kept["r"].between(0, 1, inclusive="neither").all()


def test_fit_brms_points_to_bayes_test():
    from hierscope.stats import fit

    with pytest.raises(ValueError, match="bayes_test"):
        fit(simulate_counts(3, 4, rng=13), D, "count", family="poisson", engine="brms")


def test_bayes_test_rejects_invalid_prior():
    from hierscope.stats import bayes_test

    with pytest.raises(ValueError, match="prior must be"):
        bayes_test(simulate_counts(3, 4, rng=14), D, "count", family="poisson", prior="normal(0,1)")


def test_cli_by_requires_unit_or_permutation(tmp_path):
    from hierscope.cli import main

    f = tmp_path / "t.csv"
    simulate_counts(3, 4, rng=15).assign(region="r1").to_csv(f, index=False)
    with pytest.raises(SystemExit, match="--by is available"):
        main(["fit", str(f), "--unit", "unit", "--group", "group", "--response", "count", "--by", "region"])


def test_cli_output_outside_the_code_page_is_escaped(tmp_path, monkeypatch, capsys):
    import io
    import sys

    from hierscope.cli import main

    f = tmp_path / "t.csv"
    df = simulate_counts(3, 4, rng=16)
    df["group"] = df["group"].map({"A": "wt", "B": "\u03b1-syn"})
    df.to_csv(f, index=False, encoding="utf-8")
    args = ["fit", str(f), "--unit", "unit", "--group", "group", "--reference", "wt", "--response", "count",
            "--engine", "unit"]
    assert main(args) == 0
    assert "\u03b1-syn" in capsys.readouterr().out  # unchanged where the output can show it
    raw = io.BytesIO()  # Windows: output sent to a file or a pipe
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    assert main(args) == 0
    sys.stdout.flush()
    assert b"\\u03b1-syn" in raw.getvalue()


@needs_r
def test_bootstrap_test_failure_has_all_keys():
    from hierscope.stats import bootstrap_test

    df = simulate_counts(3, 4, rng=16)
    df = df[df["unit"] == df["unit"].iloc[0]]  # one unit: cannot be fitted
    r = bootstrap_test(df, Design(unit="unit", group="group"), "count", family="poisson", nsim=5)
    for k in ("n_boot_retried", "p_first_attempt", "observed_conv_warn", "estimates", "p_t", "p"):
        assert k in r
