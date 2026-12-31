"""Measured accuracy of the predicted false-positive rates when the variance components are estimated.

Values from the calibration study of the hierscope paper (Supplementary Methods 6), tabulated by
``benchmarks/gd2_calibration/make_calibration_table.py`` from ``gd2/scenario_summary.csv``, by outcome type, layout
(groups between or within units), analysis and number of units per group: mean signed deviation of the point prediction
from the reference rate (predicted minus reference, percentage points; negative = too low), mean absolute error, and
coverage (%) of the 90% interval. Continuous outcomes: primary scenarios (normal effects). Counts: analysed as
log(1 + count). Between-unit and within-unit designs are kept apart because their deviations can have opposite signs.
"""
from __future__ import annotations

from typing import Optional

MEASURED = {
    'continuous': {
        'between': {
            'Mann-Whitney on rows': {3: (-5.5, 10.7, 92), 4: (-4.2, 9.0, 91), 6: (-3.0, 7.6, 91), 8: (-2.1, 6.4, 90)},
            't-test on rows': {3: (-4.8, 11.0, 91), 4: (-3.3, 9.1, 90), 6: (-2.4, 7.7, 90), 8: (-1.6, 6.6, 89)},
            't-test on subunit means': {3: (-1.6, 7.2, 89), 4: (-1.4, 5.8, 89), 6: (-0.7, 4.7, 90), 8: (-0.5, 3.8, 89)},
            't-test on units': {3: (1.5, 1.5, 0), 4: (0.9, 0.9, 0), 6: (0.5, 0.5, 4), 8: (0.1, 0.1, 27)},
        },
        'within': {
            'LMM without unit x group': {3: (-3.8, 9.6, 90), 4: (-2.0, 8.1, 91), 6: (-1.7, 6.5, 90), 8: (-1.2, 5.2, 90)},
            'paired t-test on units': {3: (-0.2, 0.2, 0), 4: (0.0, 0.3, 0), 6: (0.1, 0.1, 0), 8: (0.1, 0.1, 0)},
            't-test on rows': {3: (-5.6, 14.2, 93), 4: (-4.0, 12.6, 93), 6: (-3.4, 10.3, 91), 8: (-2.4, 8.6, 92)},
            't-test on subunit means': {3: (0.8, 6.7, 92), 4: (0.8, 6.0, 91), 6: (1.0, 4.8, 89), 8: (0.8, 4.1, 90)},
        },
    },
    'binary': {
        'between': {
            't-test on rows': {3: (-3.8, 11.7, 90), 4: (-3.3, 9.7, 89), 6: (-2.0, 7.6, 88), 8: (-1.8, 6.5, 89), 9: (-1.6, 6.1, 89), 10: (-1.3, 5.8, 89), 11: (-0.8, 5.4, 88)},
            't-test on subunit means': {3: (-2.5, 6.9, 90), 4: (-2.1, 5.5, 89), 6: (-1.3, 4.1, 89), 8: (-1.1, 3.5, 89), 9: (-1.2, 3.2, 88), 10: (-0.7, 3.0, 90), 11: (-0.8, 2.8, 88)},
            't-test on units': {3: (1.3, 1.3, 0), 4: (0.9, 0.9, 0), 6: (0.5, 0.5, 0), 8: (0.2, 0.2, 0), 9: (0.1, 0.1, 0), 10: (0.2, 0.3, 0), 11: (0.2, 0.2, 0)},
        },
    },
    'count': {
        'between': {
            't-test on subunit means': {9: (-0.6, 4.1, 89), 10: (-0.6, 3.8, 88), 11: (-0.3, 3.7, 87)},
            't-test on units': {9: (0.1, 0.3, 0), 10: (0.1, 0.3, 0), 11: (0.1, 0.2, 0)},
        },
    },
}

_LABEL = {"continuous": "continuous outcomes", "binary": "0/1 outcomes", "count": "counts", "proportion": "proportions"}


def measured_accuracy(analysis: str, units_per_group: Optional[int], layout: str, kind: str = "continuous",
                      exposure: bool = False) -> Optional[str]:
    """Short text with the measured bias of a prediction, or None when the analysis was not in the study at all.

    ``layout``: ``"between"`` or ``"within"`` (units). ``kind``: outcome type as in ``recommend()``; positive skewed
    outcomes are analysed on the log scale and use the values for continuous outcomes. ``exposure``: counts analysed
    as count/exposure rates, which were not in the study. The nearest smaller simulated number of units is used.
    """
    analysis = str(analysis)
    if units_per_group is None or not any(analysis in t for lay in MEASURED.values() for t in lay.values()):
        return None
    kind = "continuous" if kind == "positive_skewed" else str(kind)
    label = f"{_LABEL.get(kind, kind)}, groups {layout} units"
    tab = {} if exposure else MEASURED.get(kind, {}).get(layout, {}).get(analysis)
    if not tab:
        what = f"exposure rates, groups {layout} units" if exposure else label
        return f"not in the calibration study ({what})"
    n = int(units_per_group)
    per = "units per group" if layout == "between" else "units"
    if n < min(tab):
        return f"not calibrated below {min(tab)} {per} ({label})"
    k = max(m for m in tab if m <= n)
    dev, mae, cover = tab[k]
    where = f"{label}, {k} {per}" + ("" if n == k else f", the nearest simulated number below {n}")
    if abs(dev) < 0.5:
        return f"calibration study: within 0.5 points on average (mean absolute error {mae:.1f}; {where})"
    side = "too low" if dev < 0 else "too high"
    # unit-level predictions are fixed at the nominal level, with an interval of zero width: no advice to use it
    advice = "; rely on the 90% interval" if cover >= 80 else ""
    return f"calibration study: {abs(dev):.1f} points {side} on average (mean absolute error {mae:.1f}; {where}){advice}"
