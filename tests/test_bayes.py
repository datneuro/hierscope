"""Bayesian engine (brms). Skipped unless HIERSCOPE_RSCRIPT_BAYES points to an R with brms and a Stan backend."""

import os
import subprocess

import numpy as np
import pytest

from hierscope import Design
from hierscope.simulate import simulate_continuous, simulate_counts
from hierscope.stats import bayes_test
from hierscope.stats.rbridge import find_rscript

RS = os.environ.get("HIERSCOPE_RSCRIPT_BAYES") or find_rscript()


def _has_brms() -> bool:
    if not RS or not os.path.exists(RS):
        return False
    r = subprocess.run([RS, "-e", "cat(requireNamespace('brms', quietly=TRUE))"], capture_output=True, text=True, encoding="utf-8")
    return r.stdout.strip().endswith("TRUE")


pytestmark = pytest.mark.skipif(not _has_brms(), reason="no R with brms (set HIERSCOPE_RSCRIPT_BAYES)")
D = Design(unit="unit", group="group", subunit="subunit", reference="A")


def test_bayes_counts_recovers_effect_and_reports():
    df = simulate_counts(n_units_per_group=5, n_subunits=6, log_rr=1.0, sd_unit=0.2, sd_subunit=0.2, rng=7)
    r = bayes_test(df, D, "count", family="poisson", iter=1000, chains=2, sensitivity=True, seed=3)
    assert r["term"].startswith("hs_group")
    assert r["lo"] < 1.0 < r["hi"] and r["pd"] > 0.95
    assert r["ratio"]["estimate"] == pytest.approx(np.exp(r["estimate"]))
    assert len(r["draws"]) == 1000
    assert {"rhat_max", "ess_bulk_min", "divergences"} <= set(r["diagnostics"])
    assert {c["statistic"] for c in r["ppc"]} >= {"mean", "sd", "sd of unit means", "share of zeros"}
    assert len(r["sensitivity"]) == 3
    assert r["prior_b"]["dist"] == "flat"


def test_bayes_gaussian_weakly_prior():
    df = simulate_continuous(n_units_per_group=4, n_subunits=4, effect=0.0, rng=8)
    r = bayes_test(df, D, "y", family="gaussian", prior="weakly", iter=1000, chains=2, sensitivity=False, seed=4)
    assert r["prior_b"]["dist"] == "normal" and r["prior_b"]["scale"] > 0
    assert r["lo"] < 0 < r["hi"]
    assert r["ratio"] is None
