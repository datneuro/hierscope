"""Model recommendation from outcome type and design."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..design import GROUP, SUBUNIT, UNIT, Design, usable_rows

KINDS = ("continuous", "positive_skewed", "count", "binary", "proportion")
# up to this many units per group, count GLMMs were anti-conservative in Simulation B
FEW_UNITS_COUNTS = 8
# whole numbers whose median is at least this large (and all positive) are read as measurements, e.g. volumes in voxels
LARGE_WHOLE = 1000
_COUNT_NAME = re.compile(r"count", re.I)
_MEASURE_NAME = re.compile(r"vol|area|size|length|diam|dist|intens|perim|surface|radius|width|height|depth|voxel|pixel", re.I)
_COUNT_WORD = re.compile(r"number|(^|_)n($|_)|(^|_)num($|_)", re.I)


def _whole_is_measure(x: np.ndarray, name: str | None) -> bool:
    """Whether non-negative whole numbers are a measurement rather than a count.

    Measurements stored as integers (volumes in voxels, areas in pixels) would otherwise be read as counts and get
    log(1 + x) and a Poisson GLMM. The column name decides when it says so ("count" -> count; volume, area, size,
    intensity, ... -> measurement; "number", "n_" -> count); otherwise all-positive values with median >= 1000 are
    measurements.
    """
    if name:
        if _COUNT_NAME.search(name):
            return False
        if _MEASURE_NAME.search(name):
            return True
        if _COUNT_WORD.search(name):
            return False
    return bool(np.all(x > 0) and np.median(x) >= LARGE_WHOLE)


def infer_kind(values, name: str | None = None) -> str:
    """Outcome type from the values: binary (only 0 and 1), count, proportion, positive_skewed or continuous.

    Values alone cannot tell presence/absence from sparse counts, so a column of
    0 and 1 is inferred as ``binary`` and :func:`recommend` adds a note; pass
    ``kind="count"`` when such values are counts. Non-negative whole numbers are
    counts unless the column ``name`` or their size marks them as a measurement
    (see :func:`_whole_is_measure`); they are then typed like other measurements.
    """
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if x.size == 0:
        raise ValueError("no numeric values")
    if np.all(np.isin(x, (0.0, 1.0))):
        return "binary"
    if np.all(x >= 0) and np.allclose(x, np.round(x)) and not _whole_is_measure(x, name):
        return "count"
    if np.all((x >= 0) & (x <= 1)):
        return "proportion"
    if np.all(x > 0):
        from scipy.stats import skew

        if skew(x) > 1.0:
            return "positive_skewed"
    return "continuous"


@dataclass
class Recommendation:
    kind: str
    primary: dict
    alternatives: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    scope_status: str = "validated"
    scope_reasons: list = field(default_factory=list)

    def __str__(self) -> str:
        flag = " [extrapolated: not calibrated by simulation]" if self.primary.get("calibration") == "extrapolated" else ""
        lines = [f"outcome type: {self.kind}", f"primary: {self.primary['label']}{flag}", f"scope: {self.scope_status}"]
        lines += [f"alternative: {a['label']}" for a in self.alternatives]
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


def recommend(df: pd.DataFrame, design: Design, response: str, kind: str | None = None, offset: str | None = None) -> Recommendation:
    """Primary model and alternatives for ``response``.

    ``kind`` declares the outcome type (see :data:`KINDS`); otherwise it is
    inferred with :func:`infer_kind`. With an exposure ``offset``, the primary
    estimand is the difference in unit means of row-level count/exposure rates
    (rows averaged within subunits, then equally across subunits per unit).
    Its calibration is extrapolated; offset GLMMs estimate a conditional rate ratio.
    Only rows with a finite ``response`` count towards the design.
    """
    p = usable_rows(df, design, response)
    inferred = kind is None
    kind = kind or ("count" if offset else infer_kind(p[response], name=response))
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    whole_measure = False
    if inferred and kind not in ("count", "binary"):
        x = pd.to_numeric(p[response], errors="coerce").dropna().to_numpy(float)
        whole_measure = bool(x.size and np.all(x >= 0) and np.allclose(x, np.round(x)))
    one_row_per_sub = bool(design.subunit) and int(p.groupby(SUBUNIT).size().max()) == 1
    within = bool(design.group) and design.group_layout(p) == "within"
    use_ug, use_sub = within, bool(design.subunit)
    if within:
        from .rbridge import within_unit_effects

        fam = "poisson" if kind == "count" else ("binomial" if kind == "binary" else "gaussian")
        use_ug, use_sub = within_unit_effects(p, fam, use_sub)[None]
    re_txt = "(1|unit)" + (" + (1|unit:group)" if use_ug else "") + (" + (1|subunit)" if use_sub else "")
    if design.group:
        upg = int(min(design.summary(p).units_per_group.values()))
        if within:  # paired comparisons rest on the units observed in both groups
            upg = min(upg, int((p.groupby(UNIT, observed=True)[GROUP].nunique() == 2).sum()))
    else:
        upg = int(p[UNIT].nunique())
    notes = []
    if whole_measure:
        notes.append("the values are whole numbers but were treated as a measurement, not a count (column name or values "
                     f"of {LARGE_WHOLE} and more, e.g. a volume in voxels); pass kind='count' if they are counts")
    alts = []
    if kind == "count":
        glmm = {"engine": "lme4", "family": "poisson", "transform": None, "offset": offset, "df_method": "auto",
                "label": f"Poisson GLMM {re_txt}" + (f" with offset log({offset})" if offset else "")
                + ", between-within df"}
        nb = {"engine": "glmmTMB", "family": "nbinom2", "transform": None, "offset": offset, "df_method": "auto",
              "label": f"negative-binomial GLMM {re_txt}" + (f" with offset log({offset})" if offset else "")
              + ", between-within df"}
        unit_t = {"engine": "python", "method": "unit_level_test", "transform": "log1p",
                  "label": "unit-level t on mean log(1 + count)"}
        if design.group and upg <= FEW_UNITS_COUNTS:
            # empirical cutoff, not derived: Simulation B covered 3-8 and 12+ units per group (9-11 were not simulated).
            # Simulation B: with 3-8 units per group, Wald 7-19% and between-within df 3-12% false positives,
            # parametric bootstrap LRT 3-7%; so GLMM group effects are tested with the bootstrap
            primary = unit_t
            for m in (glmm, nb):
                m["bootstrap"] = 1000
                m["label"] = m["label"].replace("between-within df", "parametric bootstrap LRT (B = 1000)")
            alts += [glmm, nb]
            notes.append(f"{upg} units per group: count GLMMs exceeded the nominal false-positive rate with up to "
                         f"{FEW_UNITS_COUNTS} units per group in simulation with the Wald test and with between-within df, "
                         "but not with the parametric bootstrap; report the unit-level test and, if a GLMM is needed "
                         "for a rate ratio or covariates, test its group effect with fit(..., bootstrap=1000) or bootstrap_test()")
        else:
            primary = glmm
            alts += [nb, unit_t]
        if one_row_per_sub:
            notes.append("one row per subunit: (1|subunit) is an observation-level random effect that absorbs over-dispersion")
    elif kind == "binary":
        # binary outcomes were not simulated: every binary recommendation is extrapolated from the count results
        glmm_b = {"engine": "lme4", "family": "binomial", "transform": None, "df_method": "auto",
                  "calibration": "extrapolated", "label": f"binomial GLMM {re_txt}, between-within df"}
        unit_p = {"engine": "python", "method": "unit_level_test", "transform": None, "calibration": "extrapolated",
                  "label": "unit-level t on the proportion of 1s per unit"}
        notes.append("EXTRAPOLATED: the analyses recommended for binary outcomes were not calibrated by simulation; "
                     "they follow the count results by analogy (Simulation B), so their false-positive rates are "
                     "unverified")
        if inferred:
            notes.append("values are only 0 and 1 and were treated as binary (presence/absence); "
                         "pass kind='count' if they are counts")
        if design.group and upg <= FEW_UNITS_COUNTS:
            # not simulated for binary outcomes; by analogy with counts the unit-level test is primary
            primary = unit_p
            glmm_b["bootstrap"] = 1000
            glmm_b["label"] = glmm_b["label"].replace("between-within df", "parametric bootstrap LRT (B = 1000)")
            alts.append(glmm_b)
            notes.append(f"{upg} units per group: the unit-level test is primary and the GLMM group effect is "
                         "tested with the parametric bootstrap, by analogy with the count results of Simulation B")
        else:
            primary = glmm_b
            alts.append(unit_p)
    elif kind == "positive_skewed":
        primary = {"engine": "lme4", "family": "gaussian", "transform": "log", "label": f"LMM on log(y) {re_txt}"}
        alts.append({"engine": "python", "method": "unit_level_test", "transform": "log",
                     "label": "unit-level Welch t on mean log(y)"})
    elif kind == "proportion":
        primary = {"engine": "lme4", "family": "gaussian", "transform": None, "label": f"LMM {re_txt} (check bounds)"}
        alts.append({"engine": "glmmTMB", "family": "beta", "transform": None, "label": "beta GLMM (values strictly in (0,1))"})
    else:
        primary = {"engine": "lme4", "family": "gaussian", "transform": None, "label": f"LMM {re_txt}"}
        alts.append({"engine": "python", "method": "unit_level_test", "transform": None, "label": "unit-level Welch t"})
    if within:
        for spec in [primary, *alts]:
            spec["label"] = spec["label"].replace("Welch t", "paired t").replace("unit-level t on", "unit-level paired t on")
        if upg < 4 and kind not in ("count", "binary"):
            paired = next((a for a in alts if a.get("method") == "unit_level_test"), None)
            if paired is None:
                paired = {"engine": "python", "method": "unit_level_test", "transform": primary.get("transform"),
                          "label": "unit-level paired t"}
            alts = [a for a in alts if a is not paired]
            alts.insert(0, primary)
            primary = paired
    if kind == "count" and offset:
        from .engines import rate_data
        rate_data(p, response, offset)  # fail early on invalid exposures
        old = primary
        primary = {"engine": "python", "method": "unit_level_test", "transform": None, "offset": offset,
                   "estimand": "difference in unit means of count/exposure",
                   "label": "unit-level " + ("paired t" if within else "Welch t") + " on mean count/exposure rate"}
        alts = [a for a in [old, *alts] if a.get("engine") != "python"]
        notes.append(f"Rate estimand: average count/{offset} within subunits, then average subunits equally within each "
                     "unit; compare unit means. Offset GLMM alternatives estimate conditional rate ratios. "
                     "Calibration of the unit-level rate test has not been simulated.")
    alts.append({"engine": "python", "method": "permutation_test", "offset": offset if kind == "count" else None,
                 "label": "unit-level permutation test"})
    if kind == "count":
        bayes_family, bayes_transform = "poisson", None
    elif kind == "binary":
        bayes_family, bayes_transform = "binomial", None
    else:
        bayes_family, bayes_transform = primary.get("family", "gaussian"), primary.get("transform")
    alts.append({"engine": "brms", "family": bayes_family, "transform": bayes_transform, "offset": offset,
                 "label": "Bayesian hierarchical model (brms; bayes_test: flat prior on the group effect, diagnostics, PPC, prior sensitivity)"})
    if within:
        notes.append("the group varies within units: the mixed models include (1|unit:group), so that the group "
                     "effect may differ between units (without it, the within-unit residual is used as the error term; "
                     "false-positive rates were then 13-28% with 2-4 subunits per unit and group in Simulation F)")
        if upg < 4 and kind not in ("count", "binary"):
            notes.append("with three units, the paired unit-level test was calibrated (4-5%) and the LMM slightly liberal "
                         "(up to 8%) in Simulation F: report the paired test")
    if design.group and upg < 4:
        notes.append("fewer than 4 units per group: prefer estimates with intervals (e.g. bayes_test) over p-values; "
                     "frequentist variance components are unreliable")
    scope, reasons = "validated", []
    ng = len(design.summary(p).units_per_group) if design.group else 0
    crossed = bool(design.subunit and design.group) and int(p.groupby(SUBUNIT, observed=True)[GROUP].nunique().max()) > 1
    if ng > 2:
        scope, reasons = "outside validated scope", ["more than two groups: no validated automatic recommendation"]
    elif crossed:
        scope, reasons = "outside validated scope", [
            f"'{design.subunit}' labels occur in more than one group within a unit: the group is crossed with the "
            "subunits, a design that was not simulated (make the labels unique within the unit if they are different "
            "fields)"]
    else:
        if within:
            per_unit = p.groupby(UNIT, observed=True)[GROUP].nunique()
            complete = int((per_unit == ng).sum())
            if complete < len(per_unit):
                reasons.append(f"incomplete pairing: {complete} of {len(per_unit)} units were observed in both groups; "
                               "the paired test uses the complete units only, and the predictions were checked for "
                               "complete pairs")
        if design.covariates:
            reasons.append("covariates: the predicted false-positive rates refer to the model without covariates")
        if kind in ("binary", "proportion"):
            reasons.append(f"{kind} outcomes were not calibrated by simulation")
        if kind == "count" and 9 <= upg <= 11:
            reasons.append("9-11 units: between-within calibration is incomplete (observed rates up to 8.0%)")
        if kind == "count" and within and upg > 8:
            reasons.append("within-unit counts above eight units were not simulated")
        if kind == "count" and offset:
            reasons.append("exposure-adjusted unit-level rate inference was not simulated")
        if upg < 3:
            reasons.append("fewer than three units: outside the simulated small-sample designs")
        if reasons:
            scope = "extrapolated"
    primary["scope_status"] = scope
    return Recommendation(kind, primary, alts, notes, scope, reasons)
