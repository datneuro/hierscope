"""``recommend()`` with the wording for 0/1 outcomes brought up to date with the calibration study.

:mod:`.recommend` is one of the files whose content the calibration study fixed before its simulations
(``benchmarks/gd2_calibration/SHA256SUMS.txt``), so it still says that binary outcomes were not simulated. The study
then simulated them (groups between units, 3-11 units per group). This wrapper replaces that text for the designs that
were simulated; the analyses, their order and the scope status ("extrapolated") are those of :mod:`.recommend`.
"""
from __future__ import annotations

from ..design import usable_rows
from .recommend import FEW_UNITS_COUNTS, Recommendation
from .recommend import recommend as _recommend

OLD_REASON = "binary outcomes were not calibrated by simulation"
REASON = ("binary outcomes: checked only in the calibration study (3-11 units per group), "
          "where the predicted rates did not meet all criteria")
NOTE_FEW = ("EXTRAPOLATED: in the calibration study the unit-level t-test on 0/1 outcomes rejected in 3.4-5.1% of "
            "datasets without a difference (3-8 units per group); the parametric-bootstrap GLMM was not simulated for "
            "0/1 outcomes")
NOTE_MORE = ("EXTRAPOLATED: in the calibration study of 0/1 outcomes the binomial GLMM with between-within df rejected in "
             "5.6-7.3% of datasets without a difference, the unit-level t-test in 4.5-5.2% (9-11 units per group)")


class CheckedRecommendation(Recommendation):
    """A recommendation for 0/1 outcomes within the designs of the calibration study."""

    flag = "checked only in the calibration study"

    def __str__(self) -> str:
        return super().__str__().replace("[extrapolated: not calibrated by simulation]", f"[extrapolated: {self.flag}]")


def binary_checked(kind: str, layout: str, units_per_group: int, n_groups: int = 2) -> bool:
    """True for the designs with 0/1 outcomes that the calibration study simulated."""
    return kind == "binary" and layout == "between" and n_groups == 2 and 3 <= units_per_group <= 11


def recommend(df, design, response, kind=None, offset=None) -> Recommendation:
    rec = _recommend(df, design, response, kind=kind, offset=offset)
    if rec.kind != "binary" or not design.group:
        return rec
    s = design.summary(usable_rows(df, design, response))
    upg = min(s.units_per_group.values())
    if not binary_checked(rec.kind, s.group_layout, upg, s.n_groups):
        return rec
    note = NOTE_FEW if upg <= FEW_UNITS_COUNTS else NOTE_MORE
    return CheckedRecommendation(
        rec.kind, rec.primary, rec.alternatives, [note if n.startswith("EXTRAPOLATED") else n for n in rec.notes],
        rec.scope_status, [REASON if r == OLD_REASON else r for r in rec.scope_reasons])


recommend.__doc__ = _recommend.__doc__
