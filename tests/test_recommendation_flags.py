"""Explicit spatial null, binary recommendations flagged extrapolated."""

import numpy as np
import pandas as pd
import pytest

from hierscope import Design
from hierscope.pipeline import spatial_null
from hierscope.stats import recommend

D = Design(unit="unit", group="group", subunit="subunit")


def test_spatial_null_has_no_default_without_reference():
    assert spatial_null({"null_weight_channel": "dna"}) == "weighted"
    assert spatial_null({"null": "uniform"}) == "uniform"
    assert spatial_null({"null": "displacement", "shift_radius_um": 2.0}) == "displacement"
    assert spatial_null({"shift_radius_um": 2.0}) == "displacement"  # R only makes sense for D(R)
    assert spatial_null({"density_channel": "dna"}) == "displacement"
    with pytest.raises(ValueError, match="no null chosen"):
        spatial_null({"events": "a", "targets": "b"})


def _binary(units_per_group, rng=0):
    r = np.random.default_rng(rng)
    rows = []
    for g in ("A", "B"):
        for u in range(units_per_group):
            for s in range(4):
                for k in range(5):
                    rows.append({"group": g, "unit": f"{g}{u}", "subunit": f"{g}{u}s{s}", "y": int(r.random() < 0.4)})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("n", [4, 12])
def test_every_binary_recommendation_is_extrapolated(n):
    rec = recommend(_binary(n), D, "y", kind="binary")
    assert rec.primary.get("calibration") == "extrapolated"
    assert any(a.get("calibration") == "extrapolated" for a in rec.alternatives if a.get("family") == "binomial"
               or a.get("method") == "unit_level_test")
    assert any(nt.startswith("EXTRAPOLATED") for nt in rec.notes)
    assert "[extrapolated" in str(rec)


def test_count_recommendation_is_not_flagged():
    from hierscope.simulate import simulate_counts

    df = simulate_counts(n_units_per_group=4, n_subunits=4, rng=np.random.default_rng(1))
    rec = recommend(df, D, "count")
    assert rec.primary.get("calibration") is None and not any(n.startswith("EXTRAPOLATED") for n in rec.notes)


def test_html_report_shows_binary_flag():
    from hierscope.html_report import html_report

    h = html_report(_binary(4), D, "y", kind="binary", models=False, intervals=0)
    main = h.split("<h2>Main result</h2>", 1)[1].split("<h2>", 1)[0]
    assert "Extrapolated" in main
    assert "(extrapolated: checked only in the calibration study)" in h
    assert "not calibrated by simulation" not in h


@pytest.mark.parametrize("n,checked", [(2, False), (3, True), (8, True), (11, True), (12, False)])
def test_binary_wording_follows_the_calibration_study(n, checked):
    """Only the designs simulated in the study change wording; analysis and scope status stay the same."""
    from hierscope.stats.recommend import recommend as fixed

    df = _binary(n)
    new, old = recommend(df, D, "y", kind="binary"), fixed(df, D, "y", kind="binary")
    assert (new.primary, new.alternatives, new.scope_status) == (old.primary, old.alternatives, old.scope_status)
    assert new.scope_status == "extrapolated" and len(new.notes) == len(old.notes)
    text = str(new) + "; ".join(new.scope_reasons)
    assert ("calibration study" in text) is checked and ("not calibrated by simulation" in text) is not checked


def test_within_unit_binary_outcomes_stay_uncalibrated():
    df = _binary(4)
    df["unit"] = df["unit"].str[1:]  # the same units in both groups
    rec = recommend(df, D, "y", kind="binary")
    assert "binary outcomes were not calibrated by simulation" in rec.scope_reasons


def test_mann_whitney_prediction_needs_untied_values():
    """The Mann-Whitney expression assumes no ties: no prediction for binary values, with the reason (16 Dec 2026)."""
    import pandas as pd

    from hierscope.fpr import predict_error_rates, tied_share

    r = np.random.default_rng(11)
    rows = [{"unit": f"{g}{u}", "group": g, "subunit": f"{g}{u}s{s}", "y": r.normal()}
            for g in ("a", "b") for u in range(4) for s in range(3) for _ in range(6)]
    df = pd.DataFrame(rows)
    d = Design(unit="unit", group="group", subunit="subunit")
    cont = predict_error_rates(df, d, "y", B=20)
    assert "Mann-Whitney on rows" in set(cont.analysis) and "mann_whitney" not in cont.attrs
    binary = df.assign(y=(df.y > 0.3).astype(float))
    assert tied_share(binary.y) > 0.9
    b = predict_error_rates(binary, d, "y", B=20)
    assert "Mann-Whitney on rows" not in set(b.analysis)
    assert "tied" in b.attrs["mann_whitney"]
    assert "t-test on rows" in set(b.analysis)  # the t-test predictions are still given


def test_tied_share_counts_every_tied_value():
    """All members of a group of equal values count as tied (16 Dec 2026, review): one tied pair in 20 values is 10%."""
    from hierscope.fpr import tied_share

    assert tied_share(np.arange(20.0)) == 0.0
    assert tied_share(np.r_[np.arange(19.0), 0.0]) == pytest.approx(0.10)
    assert tied_share([0, 1, 0, 1]) == 1.0
