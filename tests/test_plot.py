import numpy as np
import pandas as pd
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hierscope import Design, audit, power_table  # noqa: E402
from hierscope.plot import (  # noqa: E402
    audit_plot, compare_methods, posterior_plot, power_plot, ppc_plot, superplot, use_times,
)
from hierscope.simulate import simulate_continuous  # noqa: E402

D = Design(unit="unit", group="group", subunit="subunit", reference="A")


def _big(ax):
    from matplotlib.collections import PathCollection
    return [c for c in ax.collections if isinstance(c, PathCollection) and c.get_sizes()[0] == 42][0]


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_superplot_between_and_rows():
    df = simulate_continuous(n_units_per_group=4, n_subunits=5, effect=0.8, rng=1)
    use_times()
    ax = superplot(df, D, "y")
    # 8 unit means drawn as the large-marker collection
    big = _big(ax)
    assert len(big.get_offsets()) == 8
    superplot(df, D, "y", show="rows")


def test_superplot_within_and_one_sample():
    df = simulate_continuous(n_units_per_group=3, n_subunits=4, rng=2)
    df["unit"] = df["unit"].str[1:].astype(int).mod(3).astype(str)  # every unit in both groups
    ax = superplot(df, D, "y")
    assert len(ax.lines) >= 3  # one line per unit joins its two means
    superplot(df, Design(unit="unit", subunit="subunit"), "y")


def test_superplot_many_units_uses_group_colours():
    df = simulate_continuous(n_units_per_group=12, n_subunits=2, rng=3)
    ax = superplot(df, D, "y")
    big = _big(ax)
    assert len({tuple(f) for f in big.get_facecolors()}) == 2


def test_forest_audit_power():
    res = pd.DataFrame({"label": ["rows independent", "unit-level t", "LMM"], "estimate": [0.5, 0.5, 0.48],
                        "lo": [0.4, -0.1, -0.05], "hi": [0.6, 1.1, 1.0], "p": [1e-6, 0.09, 0.07],
                        "kind": ["naive", "unit", "model"]})
    ax = compare_methods(res)
    pos = {t.get_text(): y for t, y in zip(ax.get_yticklabels(), ax.get_yticks())}
    assert pos["rows independent"] > pos["LMM"]  # first row on top
    df = simulate_continuous(rng=4)
    audit_plot([audit(df, D, "y")], labels=["y"])
    power_plot(power_table(0.3, 0.1, 1.0, units=(3, 5, 8), subunits=(2, 8)))


def test_posterior_and_ppc():
    rng = np.random.default_rng(0)
    d = rng.normal(0.4, 0.2, 4000)
    res = {"draws": d, "estimate": float(np.median(d)), "lo": float(np.quantile(d, 0.025)),
           "hi": float(np.quantile(d, 0.975)), "pd": float(np.mean(d > 0)), "level": 0.95,
           "prior_b": {"dist": "normal", "scale": 2.5}, "term": "group",
           "ppc": [{"statistic": "mean", "observed": 5.0, "pred_lo": 4.0, "pred_hi": 6.2, "ppp": 0.48},
                   {"statistic": "sd", "observed": 2.0, "pred_lo": 1.5, "pred_hi": 2.8, "ppp": 0.40}]}
    posterior_plot(res, rope=(-0.1, 0.1))
    res["prior_b"] = {"dist": "flat"}
    posterior_plot(res)
    ppc_plot(res)
