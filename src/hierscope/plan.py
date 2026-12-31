"""Sample-size planning for nested imaging designs.

For a unit-level comparison the variance of one unit's mean is

    Var(unit mean) = s2_unit + s2_subunit / f + s2_resid / (f * m)

with ``f`` subunits per unit and ``m`` rows per subunit. Power then follows
from a (non-central) t distribution with unit-level degrees of freedom.
"""

from __future__ import annotations

import itertools
from math import sqrt

import numpy as np
import pandas as pd
from scipy import stats


def _components(icc_unit: float, icc_subunit: float, total_var: float = 1.0):
    if icc_unit < 0 or icc_subunit < 0 or icc_unit + icc_subunit > 1:
        raise ValueError("ICCs must be non-negative and sum to at most 1")
    su = icc_unit * total_var
    ss = icc_subunit * total_var
    se = total_var - su - ss
    return su, ss, se


def unit_mean_variance(icc_unit, icc_subunit, n_subunits, n_rows, total_var=1.0) -> float:
    su, ss, se = _components(icc_unit, icc_subunit, total_var)
    return su + ss / n_subunits + se / (n_subunits * n_rows)


def power(
    n_units: int,
    n_subunits: int,
    n_rows: int,
    icc_unit: float,
    icc_subunit: float,
    effect_sd: float,
    alpha: float = 0.05,
    design: str = "two-group",
) -> float:
    """Power of a unit-level test.

    ``effect_sd`` is the group difference (two-group) or the mean (one-sample)
    in units of the total standard deviation. ``n_units`` is per group for the
    two-group design.
    """
    v = unit_mean_variance(icc_unit, icc_subunit, n_subunits, n_rows)
    if design == "two-group":
        se = sqrt(2.0 * v / n_units)
        df = 2 * n_units - 2
    elif design == "one-sample":
        se = sqrt(v / n_units)
        df = n_units - 1
    else:
        raise ValueError("design must be 'two-group' or 'one-sample'")
    if df < 1:
        return float("nan")
    ncp = effect_sd / se
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    return float(1 - stats.nct.cdf(tcrit, df, ncp) + stats.nct.cdf(-tcrit, df, ncp))


def power_table(
    icc_unit: float,
    icc_subunit: float,
    effect_sd: float,
    units=(3, 4, 5, 6, 8, 10),
    subunits=(2, 4, 8, 16),
    rows=(10,),
    alpha: float = 0.05,
    design: str = "two-group",
) -> pd.DataFrame:
    """Power over a grid of units x subunits x rows."""
    recs = []
    for n_u, n_s, n_r in itertools.product(units, subunits, rows):
        recs.append(
            {
                "units": n_u,
                "subunits_per_unit": n_s,
                "rows_per_subunit": n_r,
                "power": power(n_u, n_s, n_r, icc_unit, icc_subunit, effect_sd, alpha, design),
            }
        )
    return pd.DataFrame(recs)


def optimal_subunits(
    icc_unit: float,
    icc_subunit: float,
    n_rows: int,
    cost_unit: float,
    cost_subunit: float,
    cost_row: float = 0.0,
) -> float:
    """Number of subunits per unit that minimises variance for a fixed budget.

    Cost per unit is ``cost_unit + f * (cost_subunit + n_rows * cost_row)``.
    """
    su, ss, se = _components(icc_unit, icc_subunit)
    if su <= 0:
        return float("inf")
    within = ss + se / n_rows
    return float(np.sqrt(cost_unit * within / ((cost_subunit + n_rows * cost_row) * su)))
