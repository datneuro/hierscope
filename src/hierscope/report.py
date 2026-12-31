"""Methods and results text from an audit and a test result.

The text states the experimental unit, the numbers of units and rows, the scale of the analysis, the variance
structure, the design effect, the smallest attainable permutation p-value and the test, so that a report contains the
items needed to judge pseudoreplication. :func:`report_sections` returns the methods and the results separately;
:func:`report` joins them into one paragraph. Edit the text to the house style of the journal; numbers are copied,
not interpreted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import __version__

_SCALE_TEXT = {"log": "natural logarithm", "log1p": "log(1 + x)", "sqrt": "square root"}


def _num(x, nd=3):
    return "NA" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}g}"


def _p(p):
    if p is None or not np.isfinite(p):
        return "p = NA"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3g}"


def _finite(x) -> bool:
    try:
        return x is not None and bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def effect_text(estimate, lo=None, hi=None, scale=None, contrast=None, family=None, link=None, estimand=None) -> str:
    """Estimate with its interval, on the analysed scale and, for a log scale, as a ratio of geometric means."""
    ci = f" (95% CI {_num(lo)} to {_num(hi)})" if _finite(lo) and _finite(hi) else ""
    what = f" ({contrast})" if contrast else ""
    if family in ("poisson", "nbinom1", "nbinom2", "binomial"):
        label = "log odds ratio" if family == "binomial" else "log rate ratio"
        ratio = "odds ratio" if family == "binomial" else "rate ratio"
        text = f"{label}{what} {_num(estimate)}{ci}"
        if _finite(estimate):
            text += f"; {ratio} {_num(np.exp(estimate))}"
            if ci:
                text += f" (95% CI {_num(np.exp(lo))} to {_num(np.exp(hi))})"
        return text
    if estimand and "count/exposure" in str(estimand):
        return f"{estimand}{what} {_num(estimate)}{ci}"
    if family == "beta":
        return f"log odds of mean proportion contrast{what} {_num(estimate)}{ci}"
    if scale == "log":
        r = f"; ratio of geometric means {_num(np.exp(estimate))}"
        if ci:
            r += f" (95% CI {_num(np.exp(lo))} to {_num(np.exp(hi))})"
        return f"difference{what} on the log scale {_num(estimate)}{ci}{r if _finite(estimate) else ''}"
    if scale:
        return f"difference{what} on the {_SCALE_TEXT.get(scale, scale)} scale {_num(estimate)}{ci}"
    return f"difference{what} {_num(estimate)}{ci}"


_AUDIT_SCALE = object()


def report_sections(audit_report, result=None, scale=_AUDIT_SCALE) -> dict:
    """Return ``{"methods": str, "results": str}`` for the design audit and, if given, the test result.

    ``result`` may be the dict of a unit-level or permutation test, the DataFrame of
    :func:`~hierscope.stats.fit` (the group term is used) or the dict of
    :func:`~hierscope.stats.bayes_test`. The scale of the analysis is taken from the audit (``transform``) unless
    ``scale`` names the transform of ``result`` (e.g. log1p for the unit-level test recommended for counts).
    """
    a = audit_report
    v = a.variance
    rscale = getattr(a, "transform", None) if scale is _AUDIT_SCALE else scale  # scale of the test result
    scale = getattr(a, "transform", None)  # scale of the audit
    unit = a.design.get("unit", "unit")
    sub = a.design.get("subunit")
    spu = a.summary.get("subunits_per_unit") or {}  # mean, min, max subunits per unit
    n_sub = int(round(spu["mean"] * a.n_units)) if isinstance(spu, dict) and "mean" in spu else None
    on_scale = f" after a {_SCALE_TEXT.get(scale, scale)} transform" if scale else ""
    methods = [f"Data were analysed with hierscope {__version__}. '{a.response}'{on_scale} comprised {a.n_rows} rows from "
               f"{a.n_units} experimental units ({unit})"
               + (f" and {n_sub} nested subunits ({sub})" if sub and n_sub else "") + "."]
    results = [f"Design audit: intraclass correlation of the unit level {_num(v.get('icc_unit'), 2)}"
               + (f", of the subunit level {_num(v.get('icc_subunit'), 2)}" if v.get("icc_subunit") is not None else "")
               + f"; design effect {_num(a.design_effect, 3)} (effective sample size {_num(a.n_effective, 3)} of "
               f"{a.n_rows} rows)"
               + (f"; variance of the within-unit contrast {_num(a.contrast_variance_ratio, 3)} times that of a "
                  "row-level test" if a.contrast_variance_ratio is not None else "")
               + (f"; smallest two-sided p attainable by an exact unit-level permutation test "
                  f"{_num(a.min_permutation_p, 2)}" if a.min_permutation_p is not None else "") + "."]
    if result is None:
        pass
    elif isinstance(result, pd.DataFrame):
        g = result[result["term"].astype(str).str.startswith("hs_group")]
        if len(g):
            r = g.iloc[0]
            dfm = r.get("df_method")
            if dfm is None or pd.isna(dfm) or str(dfm) == "wald":
                df_txt = "Wald z test"
            elif str(dfm) == "bayes":
                df_txt = "posterior distribution"
            else:
                df_txt = f"{dfm} degrees of freedom" + (f" ({_num(r['df'], 3)})" if _finite(r.get("df")) else "")
            methods.append(f"The group effect was estimated with a {r.get('family', '')} mixed model "
                           f"({r.get('engine', '')}) with random effects for every sampling level ({df_txt}"
                           + ("; parametric bootstrap" if "p_boot" in r and pd.notna(r.get("p_boot")) else "") + ").")
            if isinstance(r.get("offset"), str) and r["offset"]:
                methods.append(f"Exposure entered as log({r['offset']}) offset; the conditional effect uses the {r.get('link', 'log')} link.")
            results.append("Group effect: " + effect_text(r["estimate"], r["lo"], r["hi"], rscale, family=r.get("family"), link=r.get("link"), estimand=r.get("estimand")) + f"; {_p(r['p'])}"
                           + (f" (Wald {_p(r['p_wald'])})" if "p_wald" in r and pd.notna(r["p_wald"]) else "")
                           + (f"; parametric bootstrap {_p(r['p_boot'])}" if "p_boot" in r and pd.notna(r.get("p_boot"))
                              else "") + ".")
    elif isinstance(result, dict) and "pd" in result and "diagnostics" in result:
        d = result["diagnostics"]
        methods.append(f"The group effect was estimated with {result['method']}.")
        results.append(f"Posterior median {_num(result['estimate'])} ({result['scale']}), 95% credible interval "
                       f"{_num(result['lo'])} to {_num(result['hi'])}, probability of direction {result['pd']:.3f}; "
                       f"max R-hat {_num(d.get('rhat_max'), 4)}, minimum bulk/tail ESS "
                       f"{_num(d.get('ess_bulk_min'), 4)}/{_num(d.get('ess_tail_min'), 4)}, "
                       f"{int(d.get('divergences', 0))} divergent transitions; "
                       + ("checks flagged: " + "; ".join(result["flags"]) if result["flags"] else "no check was flagged")
                       + ".")
    elif isinstance(result, dict):
        n_units = result.get("n_units", result.get("n"))
        if result.get("offset"):
            methods.append(f"Row rates used count/exposure with exposure column {result['offset']}, averaged within subunits and then units.")
        methods.append(f"The group comparison used {result.get('method', 'a unit-level test')}"
                       + (f" on the {_SCALE_TEXT.get(rscale, rscale)} scale" if rscale and rscale != scale else "")
                       + f" on {n_units} units"
                       + (f" (smallest attainable p {_num(result['min_p'], 2)})" if "min_p" in result else "") + ".")
        results.append("Group comparison: "
                       + effect_text(result["estimate"], result.get("lo"), result.get("hi"), rscale,
                                     result.get("contrast"), family=result.get("family"), estimand=result.get("estimand"))
                       + f"; {_p(result['p'])}.")
    return {"methods": " ".join(methods), "results": " ".join(results)}


def report(audit_report, result=None) -> str:
    """One paragraph: the methods of :func:`report_sections` followed by its results."""
    s = report_sections(audit_report, result)
    return f"{s['methods']} {s['results']}"
