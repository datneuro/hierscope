"""Design-aware plots (optional dependency: ``pip install hierscope[plot]``).

* :func:`superplot` - rows, subunits and units on one axis (SuperPlot style):
  the eye sees which points are replicates and which are not.
* :func:`compare_methods` - forest plot of estimates and intervals from
  different analyses of the same question.
* :func:`audit_plot` - variance shares (unit / subunit / residual) with the
  design effect and effective n.
* :func:`power_plot` - power against the number of units, one line per
  number of subunits.
* :func:`posterior_plot` and :func:`ppc_plot` - posterior of the group effect
  and posterior predictive checks from :func:`hierscope.stats.bayes_test`.

Every function draws on a Matplotlib ``Axes`` (created if not given) and
returns it, so plots can be combined into multi-panel figures.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .design import GROUP, SUBUNIT, UNIT, Design, unit_means, transformed

#: colour-blind-safe categorical colours (Okabe & Ito), fixed order
UNIT_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]
#: group colours (reference first)
GROUP_COLORS = ["#4C72B0", "#C44E52", "#55A868", "#8172B2"]
INK, MUTED = "#222222", "#777777"
MEAN, BAND = "#6B7280", "#9CA3AF"  # SuperPlot mean line and interval band

TIMES = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional
        raise ImportError("plots need matplotlib (pip install hierscope[plot])") from exc
    return plt


def use_times(**extra) -> None:
    """Times New Roman text and STIX math with editable (TrueType) fonts in PDF."""
    _plt().rcParams.update({**TIMES, **extra})


def _ax(ax, figsize=(3.4, 3.0)):
    if ax is None:
        _, ax = _plt().subplots(figsize=figsize)
    return ax


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)


# ---------------------------------------------------------------------------- superplot
def superplot(
    df: pd.DataFrame,
    design: Design,
    response: str,
    transform=None,
    ax=None,
    show: str = "subunits",
    max_points: int = 2000,
    ci: float = 0.95,
    ylabel: Optional[str] = None,
    seed: int = 0,
):
    """SuperPlot of a nested outcome.

    Small points: rows (``show="rows"``) or subunit means (``show="subunits"``);
    large outlined markers: unit means (two-stage, as used by the unit-level
    test); grey line and shaded band: mean of unit means and its ``ci`` t-interval,
    i.e. the uncertainty at the level of the experimental unit. Units are
    coloured when there are at most eight per group, otherwise drawn in the
    group colour. In within-unit designs the unit means are joined by lines.
    """
    plt = _plt()
    ax = _ax(ax)
    rng = np.random.default_rng(seed)
    p = df if UNIT in df.columns else design.prepare(df)
    p = p.assign(_y=transformed(p[response], transform)).dropna(subset=["_y"])
    if design.group:
        levels = list(p[GROUP].cat.categories)
    else:
        p = p.assign(**{GROUP: pd.Categorical(["all"] * len(p))})
        levels = ["all"]
    layout = design.group_layout(p) if design.group else "none"
    units = sorted(p[UNIT].unique())
    per_group = p.groupby(GROUP, observed=True)[UNIT].nunique().max()
    colour_units = per_group <= len(UNIT_COLORS)
    ucol = {u: UNIT_COLORS[i % len(UNIT_COLORS)] for i, u in enumerate(units)}

    def colour(u, g):
        return ucol[u] if colour_units else GROUP_COLORS[levels.index(g) % len(GROUP_COLORS)]

    # small points
    if show == "subunits" and design.subunit:
        pts = p.groupby([GROUP, UNIT, SUBUNIT], observed=True)["_y"].mean().reset_index()
    elif show in ("rows", "subunits"):
        pts = p[[GROUP, UNIT, "_y"]]
    else:
        raise ValueError("show must be 'rows' or 'subunits'")
    if len(pts) > max_points:
        pts = pts.sample(max_points, random_state=seed)
    xs = pts[GROUP].astype(str).map({g: i for i, g in enumerate(levels)}).to_numpy(float)
    xs = xs + rng.uniform(-0.22, 0.22, len(xs))
    ax.scatter(xs, pts["_y"], s=6 if show == "rows" else 10, lw=0,
               c=[colour(u, g) for u, g in zip(pts[UNIT], pts[GROUP].astype(str))], alpha=0.35, zorder=1)

    # unit means
    um = unit_means(p, design, "_y").rename(columns={"_y": response})
    if GROUP not in um.columns:
        um[GROUP] = "all"
    um["x"] = um[GROUP].astype(str).map({g: i for i, g in enumerate(levels)}).astype(float)
    if layout != "within":
        offs = {}
        for g, sub in um.groupby(GROUP, observed=True):
            k = len(sub)
            offs.update(dict(zip(sub[UNIT], np.linspace(-0.12, 0.12, k) if k > 1 else [0.0])))
        um["x"] = um["x"] + um[UNIT].map(offs)
    else:
        for u, sub in um.groupby(UNIT):
            sub = sub.sort_values("x")
            ax.plot(sub["x"], sub[response], color=colour(u, str(sub[GROUP].iloc[0])), lw=0.8, alpha=0.7, zorder=2)
    ax.scatter(um["x"], um[response], s=42, c=[colour(u, str(g)) for u, g in zip(um[UNIT], um[GROUP])],
               edgecolors="white", linewidths=0.8, zorder=3)

    # mean of unit means and its t-interval
    for i, g in enumerate(levels):
        v = um.loc[um[GROUP].astype(str) == g, response].to_numpy(float)
        if len(v) == 0:
            continue
        m = v.mean()
        if len(v) > 1:  # interval as a light band behind the points
            h = stats.t.ppf(0.5 + ci / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ax.fill_between([i - 0.32, i + 0.32], m - h, m + h, color=BAND, alpha=0.15, lw=0, zorder=0.5)
        ax.hlines(m, i - 0.32, i + 0.32, color=MEAN, lw=1.5, zorder=2.5)
        ax.text(i, 1.0, f"n = {len(v)}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7, color=MUTED)
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(levels)
    ax.set_xlim(-0.6, len(levels) - 0.4)
    ax.set_ylabel(ylabel or response)
    _clean(ax)
    return ax


# ---------------------------------------------------------------------------- forest plot
def compare_methods(results, ax=None, ref: Optional[float] = 0.0, xlabel: str = "estimate",
                    annotate: bool = True, colors: Optional[dict] = None):
    """Forest plot of several analyses of one contrast.

    ``results``: DataFrame or list of dicts with ``label``, ``estimate``, ``lo``,
    ``hi`` and optionally ``p`` (frequentist), ``pd`` (Bayesian probability of
    direction) and ``kind`` (used for colour, e.g. ``"naive"``, ``"unit"``,
    ``"model"``, ``"bayes"``). Rows are drawn top to bottom in the given order.
    """
    r = pd.DataFrame(results).reset_index(drop=True)
    if "estimand" in r and r["estimand"].dropna().nunique() > 1:
        raise ValueError("incompatible estimands: split the forest plot by estimand and label each axis")
    ax = _ax(ax, figsize=(4.6, 0.32 * len(r) + 0.8))
    default = {"naive": "#999999", "unit": "#0072B2", "model": "#D55E00", "bootstrap": "#009E73",
               "bayes": "#CC79A7"}
    colors = {**default, **(colors or {})}
    ypos = np.arange(len(r))[::-1]
    for y, (_, row) in zip(ypos, r.iterrows()):
        c = colors.get(row.get("kind"), INK) if "kind" in r.columns else INK
        if np.isfinite(row.get("lo", np.nan)) and np.isfinite(row.get("hi", np.nan)):
            ax.hlines(y, row["lo"], row["hi"], color=c, lw=1.4)
        ax.plot(row["estimate"], y, "o", color=c, ms=4.5, mec="white", mew=0.6)
        if annotate:
            txt = ""
            if "p" in r.columns and pd.notna(row.get("p")):
                txt = f"p = {row['p']:.2g}" if row["p"] >= 0.001 else "p < 0.001"
            elif "pd" in r.columns and pd.notna(row.get("pd")):
                txt = "pd > 0.99" if row["pd"] >= 0.995 else f"pd = {row['pd']:.2f}"
            ax.text(1.02, y, txt, transform=ax.get_yaxis_transform(), va="center", fontsize=7, color=INK)
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=0.8, ls="--", zorder=0)
    ax.set_yticks(ypos)
    ax.set_yticklabels(r["label"])
    ax.set_xlabel(xlabel)
    _clean(ax)
    return ax


# ---------------------------------------------------------------------------- audit
def audit_plot(reports, labels: Optional[Sequence[str]] = None, ax=None):
    """Stacked bars of variance shares per outcome, annotated with design effect and effective n.

    ``reports``: one or several :class:`~hierscope.audit.AuditReport` (or their ``to_dict()``).
    """
    reports = [reports] if not isinstance(reports, (list, tuple)) else list(reports)
    reports = [r.to_dict() if hasattr(r, "to_dict") else r for r in reports]
    labels = list(labels) if labels is not None else [r["response"] for r in reports]
    ax = _ax(ax, figsize=(4.6, 0.42 * len(reports) + 0.9))
    parts = [("Unit", "#0072B2"), ("Unit x group", "#D55E00"), ("Subunit", "#56B4E9"), ("Residual", "#DDDDDD")]
    ypos = np.arange(len(reports))[::-1]
    for y, rep in zip(ypos, reports):
        v = rep["variance"]
        tot = v["sigma2_unit"] + v.get("sigma2_unit_by_group", 0.0) + (v["sigma2_subunit"] or 0.0) + v["sigma2_resid"]
        shares = [v["sigma2_unit"] / tot, v.get("sigma2_unit_by_group", 0.0) / tot, (v["sigma2_subunit"] or 0.0) / tot, v["sigma2_resid"] / tot]
        left = 0.0
        for (name, col), s in zip(parts, shares):
            ax.barh(y, s, left=left, color=col, height=0.6, edgecolor="white", linewidth=1.0,
                    label=name if y == ypos[0] else None)
            left += s
        ax.text(1.02, y, f"DE {rep['design_effect']:.1f}, n$_{{eff}}$ {rep['n_effective']:.0f} / {rep['n_rows']}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=7, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of variance")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    _clean(ax)
    return ax


# ---------------------------------------------------------------------------- power
def power_plot(table: pd.DataFrame, ax=None, target: float = 0.8):
    """Power against units per group, one line per number of subunits (from :func:`~hierscope.plan.power_table`)."""
    ax = _ax(ax)
    t = table.copy()
    if "rows_per_subunit" in t.columns and t["rows_per_subunit"].nunique() > 1:
        t = t[t["rows_per_subunit"] == t["rows_per_subunit"].max()]
    subs = sorted(t["subunits_per_unit"].unique())
    shades = np.linspace(0.35, 1.0, len(subs))
    for s, a in zip(subs, shades):
        d = t[t["subunits_per_unit"] == s].sort_values("units")
        ax.plot(d["units"], d["power"], "-o", ms=3, lw=1.3, color="#0072B2", alpha=a, label=f"{s}")
    ax.axhline(target, color=MUTED, lw=0.8, ls="--")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("units per group")
    ax.set_ylabel("power")
    ax.legend(title="subunits / unit", frameon=False, fontsize=7, title_fontsize=7)
    _clean(ax)
    return ax


# ---------------------------------------------------------------------------- Bayesian
def posterior_plot(result: dict, ax=None, rope: Optional[tuple] = None, xlabel: Optional[str] = None,
                   prior: bool = True):
    """Posterior density of the group effect with its credible interval.

    ``result`` is the dict returned by :func:`hierscope.stats.bayes_test`. The
    prior density is overlaid when it is proper (normal); a flat prior is noted
    in the legend instead. ``rope`` = (lo, hi) shades a region of practical
    equivalence and reports the posterior mass inside it.
    """
    ax = _ax(ax)
    d = np.asarray(result["draws"], float)
    kde = stats.gaussian_kde(d)
    lo_q, hi_q = result["lo"], result["hi"]
    q_lo, q_hi = np.quantile(d, [0.002, 0.998])  # long tails would otherwise dominate the x range
    span = q_hi - q_lo
    xs = np.linspace(q_lo - 0.1 * span, q_hi + 0.1 * span, 400)
    ys = kde(xs)
    ax.plot(xs, ys, color="#CC79A7", lw=1.5, label="Posterior")
    inside = (xs >= lo_q) & (xs <= hi_q)
    ax.fill_between(xs[inside], ys[inside], color="#CC79A7", alpha=0.25, lw=0,
                    label=f"{int(round(100 * result.get('level', 0.95)))}% CrI")
    pr = result.get("prior_b") or {}
    if prior and pr.get("dist") == "normal":
        ax.plot(xs, stats.norm.pdf(xs, 0, pr["scale"]), color=MUTED, lw=1.0, ls="--", label=f"prior N(0, {pr['scale']:.2g})")
    elif prior and pr.get("dist") == "flat":
        ax.plot([], [], color="none", label="Flat prior")
    ax.vlines(0, 0, ys.max() * 1.05, color=INK, lw=0.8)  # zero line up to the density only
    if rope is not None:
        ax.axvspan(*rope, color="#999999", alpha=0.15, lw=0)
        ax.text(0.02, 0.95, f"P(in ROPE) = {np.mean((d > rope[0]) & (d < rope[1])):.2f}",
                transform=ax.transAxes, fontsize=7, va="top")
    pd_txt = "pd > 0.99" if result["pd"] >= 0.995 else f"pd = {result['pd']:.2f}"
    ax.text(0.03, 0.66, f"Median {result['estimate']:.2f}\n95% CrI [{lo_q:.2f}, {hi_q:.2f}]\n{pd_txt}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7)
    ax.set_ylim(0, ys.max() * 2.1)  # head room for the legend and, below it, the summary
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel or f"{result.get('term', 'group effect')} ({result.get('scale', 'model scale')})")
    ax.legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.5)
    _clean(ax)
    return ax


def ppc_plot(result: dict, ax=None):
    """Posterior predictive checks: observed statistic against its predictive 95% interval."""
    ax = _ax(ax, figsize=(3.4, 0.35 * len(result["ppc"]) + 0.8))
    t = pd.DataFrame(result["ppc"]).reset_index(drop=True)
    ypos = np.arange(len(t))[::-1]
    for y, (_, row) in zip(ypos, t.iterrows()):
        rel = lambda v: v / row["observed"] if row["observed"] else v  # noqa: E731
        ax.hlines(y, rel(row["pred_lo"]), rel(row["pred_hi"]), color="#CC79A7", lw=2.5, alpha=0.6)
        ax.plot(rel(row["observed"]), y, "|", color=INK, ms=10, mew=1.6)
        ax.text(1.02, y, f"ppp = {row['ppp']:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax.set_yticks(ypos)
    ax.set_yticklabels(t["statistic"])
    ax.set_xlabel("predicted / observed")
    _clean(ax)
    return ax
