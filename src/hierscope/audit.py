"""Pseudoreplication audit: variance components, design effect, effective n.

Variance components are estimated with classical moment (nested ANOVA)
estimators for unbalanced data, truncated at zero. They need no mixed-model
software and are meant for auditing and planning; for inference use
:mod:`hierscope.stats`.

References: Searle, Casella & McCulloch (1992) *Variance Components*;
Kish (1965) design effect for unequal cluster sizes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Optional

import numpy as np
import pandas as pd

from .design import GROUP, SUBUNIT, UNIT, Design, transformed, unit_means, usable_rows


@dataclass
class VarianceComponents:
    sigma2_unit: float
    sigma2_subunit: Optional[float]
    sigma2_resid: float
    levels: str  # "unit/subunit/row", "unit/row" or "unit/subunit(=row)"
    sigma2_unit_by_group: float = 0.0

    @property
    def total(self) -> float:
        return self.sigma2_unit + self.sigma2_unit_by_group + (self.sigma2_subunit or 0.0) + self.sigma2_resid

    @property
    def icc_unit(self) -> float:
        t = self.total
        return self.sigma2_unit / t if t > 0 else float("nan")

    @property
    def icc_subunit(self) -> Optional[float]:
        if self.sigma2_subunit is None:
            return None
        t = self.total
        return self.sigma2_subunit / t if t > 0 else float("nan")

    def to_dict(self) -> dict:
        return {
            "levels": self.levels,
            "sigma2_unit_by_group": self.sigma2_unit_by_group,
            "icc_unit_by_group": self.sigma2_unit_by_group / self.total if self.total > 0 else np.nan,
            "sigma2_unit": self.sigma2_unit,
            "sigma2_subunit": self.sigma2_subunit,
            "sigma2_resid": self.sigma2_resid,
            "icc_unit": self.icc_unit,
            "icc_subunit": self.icc_subunit,
        }


def _strata(p: pd.DataFrame, design: Design, layout: str) -> pd.Series:
    if layout == "between":
        return p[GROUP].astype(str)
    return pd.Series("all", index=p.index)


def variance_components(df: pd.DataFrame, design: Design, response: str, transform=None) -> VarianceComponents:
    """Moment estimates of unit, subunit and residual variance.

    The group effect is removed first: for between-unit designs through the
    stratified sums of squares, for within-unit designs by centring on group
    means (an approximation that ignores unit-by-group interaction).
    """
    p = df if UNIT in df.columns else design.prepare(df)
    y = p[response].astype(float)
    y = transformed(y, transform)
    p = p.assign(_y=y.values).dropna(subset=["_y"])
    layout = design.group_layout(p)
    if layout == "within":
        p["_y"] = p["_y"] - p.groupby(GROUP, observed=True)["_y"].transform("mean")
    p["_s"] = _strata(p, design, layout)

    N = len(p)
    D = p[UNIT].nunique()
    G = p["_s"].nunique()
    if D - G < 1:
        raise ValueError("need more units than groups to estimate the unit variance")

    use_sub = design.subunit is not None and p.groupby(SUBUNIT).size().max() > 1
    sub_is_row = design.subunit is not None and not use_sub

    # unit level quantities
    unit_tab = p.groupby(UNIT).agg(n=("_y", "size"), mean=("_y", "mean"), s=("_s", "first"))
    strat_mean = p.groupby("_s")["_y"].mean()
    strat_n = p.groupby("_s").size()
    ss_unit = float((unit_tab["n"] * (unit_tab["mean"] - strat_mean.loc[unit_tab["s"]].values) ** 2).sum())
    df_unit = D - G
    sum_ni2_over_Ng = float(sum((unit_tab.loc[unit_tab["s"] == g, "n"] ** 2).sum() / strat_n[g] for g in strat_n.index))
    k3 = (N - sum_ni2_over_Ng) / df_unit

    if use_sub:
        sub_tab = p.groupby(SUBUNIT).agg(n=("_y", "size"), mean=("_y", "mean"), u=(UNIT, "first"), s=("_s", "first"))
        S = len(sub_tab)
        ss_resid = float(((p["_y"] - p.groupby(SUBUNIT)["_y"].transform("mean")) ** 2).sum())
        df_resid = N - S
        unit_mean = unit_tab["mean"]
        ss_sub = float((sub_tab["n"] * (sub_tab["mean"] - unit_mean.loc[sub_tab["u"]].values) ** 2).sum())
        df_sub = S - D
        if df_sub < 1 or df_resid < 1:
            use_sub = False
        else:
            sum_nij2_over_ni = float((sub_tab["n"] ** 2).groupby(sub_tab["u"]).sum().div(unit_tab["n"]).sum())
            sum_nij2_over_Ng = float(
                sum((sub_tab.loc[sub_tab["s"] == g, "n"] ** 2).sum() / strat_n[g] for g in strat_n.index)
            )
            k1 = (N - sum_nij2_over_ni) / df_sub
            k2 = (sum_nij2_over_ni - sum_nij2_over_Ng) / df_unit
            ms_resid = ss_resid / df_resid
            ms_sub = ss_sub / df_sub
            ms_unit = ss_unit / df_unit
            s2_resid = ms_resid
            s2_sub = max(0.0, (ms_sub - ms_resid) / k1)
            s2_unit = max(0.0, (ms_unit - ms_resid - k2 * s2_sub) / k3)
            return VarianceComponents(s2_unit, s2_sub, s2_resid, "unit/subunit/row")

    # two-level: rows (or subunits acting as rows) within units
    ss_resid = float(((p["_y"] - p.groupby(UNIT)["_y"].transform("mean")) ** 2).sum())
    df_resid = N - D
    if df_resid < 1:
        raise ValueError("need more than one row per unit to separate unit and residual variance")
    ms_resid = ss_resid / df_resid
    ms_unit = ss_unit / df_unit
    s2_unit = max(0.0, (ms_unit - ms_resid) / k3)
    levels = "unit/subunit(=row)" if sub_is_row else "unit/row"
    return VarianceComponents(s2_unit, None, ms_resid, levels)


def design_effect(df: pd.DataFrame, design: Design, vc: VarianceComponents) -> float:
    """Kish-type design effect of treating rows as independent observations."""
    p = df if UNIT in df.columns else design.prepare(df)
    N = len(p)
    n_w = float((p.groupby(UNIT).size() ** 2).sum() / N)
    de = 1.0 + (n_w - 1.0) * vc.icc_unit
    if vc.sigma2_subunit is not None:
        m_w = float((p.groupby(SUBUNIT).size() ** 2).sum() / N)
        de += (m_w - 1.0) * (vc.icc_subunit or 0.0)
    if vc.sigma2_unit_by_group and design.group:
        ng_w = float((p.groupby([UNIT, GROUP], observed=True).size() ** 2).sum() / N)
        de += (ng_w - 1.0) * vc.sigma2_unit_by_group / vc.total
    return de


def _resample_units(p: pd.DataFrame, strata: pd.Series, rng: np.random.Generator) -> pd.DataFrame:
    """One cluster-bootstrap sample: units drawn with replacement within strata, relabelled."""
    parts = []
    for s, units in p.groupby(strata, observed=True)[UNIT].unique().items():
        pick = rng.choice(units, size=len(units), replace=True)
        for k, u in enumerate(pick):
            q = p[p[UNIT] == u].copy()
            q[UNIT] = f"{u}#b{k}"
            if SUBUNIT in q.columns:
                q[SUBUNIT] = q[UNIT] + "/" + q[SUBUNIT].astype(str)
            parts.append(q)
    return pd.concat(parts, ignore_index=True)


def audit_intervals(df: pd.DataFrame, design: Design, response: str, transform=None, n_boot: int = 500,
                    level: float = 0.95, seed: Optional[int] = 0) -> dict:
    """Percentile cluster-bootstrap intervals for the ICCs, the design effect and the effective n.

    Units are resampled with replacement within groups (between-unit layout) or
    overall (within-unit and one-sample layouts), keeping all rows of a unit
    together. With few units the intervals are wide and their coverage is below
    the nominal level (see Simulation E in the article); they indicate how
    little the variance components are determined by the data rather than
    providing exact confidence statements.
    """
    p = usable_rows(design.prepare(df), design, response, transform)
    layout = design.group_layout(p)
    strata = _strata(p, design, layout).rename("_stratum")
    rng = np.random.default_rng(seed)
    keys = ("icc_unit", "icc_subunit", "design_effect", "n_effective")
    draws = {k: [] for k in keys}
    n_fail = 0
    for _ in range(n_boot):
        q = _resample_units(p.assign(_stratum=strata.values), p.assign(_stratum=strata.values)["_stratum"], rng)
        try:
            vc = variance_components(q, design, response, transform=transform)
        except ValueError:
            n_fail += 1
            continue
        de = design_effect(q, design, vc)
        draws["icc_unit"].append(vc.icc_unit)
        draws["icc_subunit"].append(vc.icc_subunit if vc.icc_subunit is not None else np.nan)
        draws["design_effect"].append(de)
        draws["n_effective"].append(len(q) / de if de > 0 else np.nan)
    a = (1 - level) / 2
    out = {"n_boot": n_boot, "n_failed": n_fail, "level": level, "method": "cluster-bootstrap",
           "warning": "Undercoverage warning: observed coverage 49-88% for nominal 95% intervals in Simulation E."}
    for k in keys:
        v = np.asarray(draws[k], float)
        v = v[np.isfinite(v)]
        out[k] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a))) if v.size else (np.nan, np.nan)
    return out


def min_p_two_groups(n_a: int, n_b: int) -> float:
    """Smallest two-sided p of an exact two-group permutation test on |mean difference|.

    With equal group sizes every relabelling has a mirror image (the two groups
    swapped) with the same |difference|, so the most extreme value occurs at least
    twice: p_min = 2 / C(n_a + n_b, n_a). With unequal sizes there is no mirror
    image and p_min = 1 / C(n_a + n_b, n_a) (e.g. 2 vs 3 units: 0.10, not 0.20).
    """
    total = comb(int(n_a + n_b), int(n_a))
    return min(1.0, (2.0 if n_a == n_b else 1.0) / total)


def min_permutation_p(design: Design, prepared: pd.DataFrame) -> Optional[float]:
    """Smallest two-sided p-value an exact unit-level permutation test can reach.

    Uses the same units as :func:`~hierscope.stats.permutation_test`: in within-unit
    (paired) designs only units observed in both groups enter the sign-flip test.
    """
    layout = design.group_layout(prepared)
    if layout == "between":
        sizes = prepared.groupby(GROUP, observed=True)[UNIT].nunique().values
        if len(sizes) != 2:
            return None
        return min_p_two_groups(int(sizes[0]), int(sizes[1]))
    if layout == "within":
        levels = prepared.groupby(UNIT, observed=True)[GROUP].nunique()
        n_units = int((levels >= 2).sum())
    else:
        n_units = prepared[UNIT].nunique()
    # one-sample or paired: sign flips of unit-level values (flipping all signs mirrors the statistic)
    return min(1.0, 2.0 / (2 ** n_units))


def contrast_variance_ratio(prepared: pd.DataFrame, design: Design, response: str, transform=None) -> Optional[float]:
    """Within-unit designs: squared SE of the paired unit-level contrast over that of a row-level Welch test.

    The design effect of :func:`design_effect` describes the precision of a mean. In a within-unit
    (paired) contrast the unit effect cancels, so the factor by which a row-level test understates
    the variance of the group difference is this ratio. It is estimated from the units observed in
    both groups and is imprecise when they are few. ``None`` for other layouts or fewer than 3 pairs.
    """
    if design.group_layout(prepared) != "within" or prepared[GROUP].nunique() != 2:
        return None
    um = unit_means(prepared, design, response, transform)
    wide = um.pivot_table(index=UNIT, columns=GROUP, values=response, observed=True).dropna()
    if len(wide) < 3:
        return None
    a, b = list(prepared[GROUP].cat.categories)
    var_unit = float((wide[b] - wide[a]).var(ddof=1) / len(wide))
    q = prepared[prepared[UNIT].isin(wide.index)]
    y = transformed(q[response], transform)
    g = pd.DataFrame({"y": y.values, "g": q[GROUP].astype(str).values}).dropna().groupby("g")["y"]
    var_row = float((g.var(ddof=1) / g.size()).sum())
    return var_unit / var_row if np.isfinite(var_row) and var_row > 0 else None


@dataclass
class AuditReport:
    response: str
    design: dict
    summary: dict
    variance: dict
    design_effect: float
    n_rows: int
    n_units: int
    n_effective: float
    min_permutation_p: Optional[float]
    messages: list = field(default_factory=list)
    intervals: Optional[dict] = None
    contrast_variance_ratio: Optional[float] = None
    transform: Optional[str] = None  # name of the scale analysed (e.g. "log"), None for the original scale

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    def __str__(self) -> str:
        v = self.variance
        lines = [
            f"Audit of '{self.response}'",
            f"  experimental unit: {self.design['unit']}  (n = {self.n_units})",
            f"  rows: {self.n_rows}   effective n if rows were treated as independent: {self.n_effective:.1f}",
            f"  ICC unit = {v['icc_unit']:.3f}"
            + (f", ICC subunit = {v['icc_subunit']:.3f}" if v["icc_subunit"] is not None else ""),
            f"  design effect = {self.design_effect:.2f}",
        ]
        if self.intervals:
            iv = self.intervals
            pct = int(round(100 * iv["level"]))
            if iv.get("method") == "gpq":
                lines.append(f"  {pct}% GPQ ICC interval: {iv['icc_unit'][0]:.2f}-{iv['icc_unit'][1]:.2f}")
            else:
                lines.append(f"  {pct}% cluster-bootstrap intervals: ICC unit {iv['icc_unit'][0]:.2f}-{iv['icc_unit'][1]:.2f}, "
                         f"design effect {iv['design_effect'][0]:.1f}-{iv['design_effect'][1]:.1f}, "
                         f"effective n {iv['n_effective'][0]:.0f}-{iv['n_effective'][1]:.0f}")
        if self.contrast_variance_ratio is not None:
            lines.append(f"  variance of the within-unit contrast, unit level / row level = {self.contrast_variance_ratio:.1f}")
        if self.min_permutation_p is not None:
            lines.append(f"  smallest attainable exact permutation p (two-sided) = {self.min_permutation_p:.3g}")
        lines += [f"  - {m}" for m in self.messages]
        return "\n".join(lines)


def rows_left_out(n: int, total: int) -> str:
    return (f"{n} of {total} rows were left out: no value in a design column, or no finite outcome on the scale analysed.")


def transform_name(transform) -> Optional[str]:
    """``"log"``, ``"log1p"`` or the function's name for a transform; ``None`` for none."""
    if transform is None or isinstance(transform, str):
        return transform
    for name, fn in (("log", np.log), ("log1p", np.log1p), ("sqrt", np.sqrt)):
        if transform is fn:
            return name
    return getattr(transform, "__name__", "transformed")


def audit(df: pd.DataFrame, design: Design, response: str, transform=None, intervals: int = 0,
          level: float = 0.95, seed: Optional[int] = 0, interval_method: str = "bootstrap") -> AuditReport:
    """Summarise the nesting of ``response`` and warn about pseudoreplication.

    ``intervals`` > 0 adds percentile cluster-bootstrap intervals with that many
    resamples for the ICCs, the design effect and the effective n
    (:func:`audit_intervals`); these can undercover. ``interval_method="gpq"``
    uses the FPR unweighted-means decomposition, including unit x group, and
    pivotal ICC intervals for supported two-group designs. Design effect and
    effective n then remain point estimates.
    """
    # rows, units and the design effect refer to the rows with a measurement (after the transform)
    p = usable_rows(design.prepare(df), design, response, transform)
    summ = design.summary(p)
    vc = variance_components(p, design, response, transform=transform)
    if interval_method not in ("bootstrap", "gpq"):
        raise ValueError("interval_method must be bootstrap or gpq")
    gpq_iv = None
    gpq_message = None
    if interval_method == "gpq":
        from .fpr import _summary, _draws, icc_interval
        try:
            scaled = p.assign(**{response: transformed(p[response], transform).values})
            components = _draws(_summary(scaled, design, response), max(int(intervals), 1), np.random.default_rng(seed))["est"]
            vu, vug, vs, ve = (float(x[0]) for x in components)
            vc = VarianceComponents(vu, vs if design.subunit else None, ve, "unweighted-means GPQ decomposition",
                                    sigma2_unit_by_group=vug)
            if intervals:
                ic = icc_interval(scaled, design, response, level=level, B=int(intervals), seed=seed)
                gpq_iv = {"method": "gpq", "level": level, **{k: (ic[k + "_lo"], ic[k + "_hi"])
                          for k in ("icc_unit", "icc_subunit", "icc_unit_by_group")}}
        except ValueError as exc:
            gpq_message = f"GPQ unsupported for this design: {exc}. Moment estimates shown; ICC intervals unavailable."
    de = design_effect(p, design, vc)
    n_rows = len(p)
    n_units = p[UNIT].nunique()
    n_eff = n_rows / de if de > 0 else float("nan")
    mpp = min_permutation_p(design, p)
    cvr = contrast_variance_ratio(p, design, response, transform)

    msgs = []
    if len(p) < len(df):
        msgs.append(rows_left_out(len(df) - len(p), len(df)))
    if interval_method == "gpq":
        msgs.append(gpq_message or "Unweighted-means decomposition (including unit x group) shared with the FPR predictor; ICC intervals use generalized pivotal quantities (GPQ).")
    elif intervals:
        msgs.append("Cluster-bootstrap intervals: undercoverage warning; simulation coverage was 49-88% at nominal 95%.")
    if design.group:
        per = ", ".join(f"{k}: {v}" for k, v in summ.units_per_group.items())
        msgs.append(
            f"Inference on '{design.group}' rests on {n_units} {design.unit} units ({per}), not on {n_rows} rows."
        )
    if summ.group_layout == "within":
        msgs.append("The design effect and effective n describe the precision of a mean; in the within-unit contrast the "
                    "unit effect cancels"
                    + (f", and a row-level test understates the variance of the contrast about {cvr:.1f}-fold."
                       if cvr is not None else "."))
    elif vc.icc_unit > 0.01 and n_rows > n_units:
        msgs.append(
            f"Rows from the same {design.unit} are correlated (ICC = {vc.icc_unit:.2f}); "
            f"a row-level test would overstate the information about {n_rows / max(n_eff, 1e-9):.1f}-fold."
        )
    if summ.group_layout == "between":
        small = [k for k, v in summ.units_per_group.items() if v < 3]
        if small:
            msgs.append(
                f"Fewer than 3 units in group(s) {small}: report effect sizes with intervals; "
                "frequentist p-values and variance estimates are unstable."
            )
    if summ.group_layout == "within":
        msgs.append("Group varies within units (paired/within design): include the unit and the unit x group random "
                    "effects. Power tables refer to independent groups, not to this contrast.")
    if design.subunit and vc.levels == "unit/subunit(=row)":
        msgs.append("One row per subunit: the subunit random effect acts as an observation-level effect "
                    "(it absorbs over-dispersion for counts).")
    few = min(summ.units_per_group.values()) if summ.units_per_group else n_units
    if few <= 5:
        msgs.append(f"With {few} or fewer units per group the variance components, and therefore the design "
                    "effect, the effective n and any power calculation based on them, are imprecise"
                    + ("" if intervals else "; use intervals=500 to show their uncertainty") + ".")
    if mpp is not None and mpp > 0.05:
        msgs.append(f"An exact unit-level permutation test cannot reach p < 0.05 with this many units (min p = {mpp:.3f}).")

    return AuditReport(
        response=response,
        design=design.to_dict(),
        summary=summ.to_dict(),
        variance=vc.to_dict(),
        design_effect=de,
        n_rows=n_rows,
        n_units=n_units,
        n_effective=n_eff,
        min_permutation_p=mpp,
        messages=msgs,
        intervals=(gpq_iv if interval_method == "gpq" else audit_intervals(df, design, response, transform=transform, n_boot=int(intervals), level=level,
                                   seed=seed) if intervals else None),
        contrast_variance_ratio=cvr,
        transform=transform_name(transform),
    )
