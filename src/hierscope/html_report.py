"""Self-contained HTML report for one outcome of a nested design.

``html_report()`` runs, for a tidy table and a design declaration:

1. the unweighted-means audit with GPQ ICC intervals where supported;
1b. the predicted false-positive rate of each candidate analysis with its 90% uncertainty interval
   (:func:`hierscope.fpr.predict_error_rates`; two groups);
2. the model recommendation;
3. the unit-level test and the unit-level permutation test (Python);
4. the recommended mixed model, when R is available (``models=True``), with
   the parametric bootstrap when the recommendation asks for it;
5. for comparison, the row-level and subunit-level tests that ignore the design;
6. a power table from the audited variance components;

and writes one HTML file with the figures embedded (SuperPlot, variance
shares, forest plot of the competing analyses, power curves), the warnings
of the audit, and a methods and results paragraph (:func:`hierscope.report.report`).
Nothing is sent anywhere; the file opens in any browser.
"""

from __future__ import annotations

import base64
import html
import io
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import __version__
from .audit import audit, rows_left_out
from .design import GROUP, UNIT, Design, transformed, usable_rows

TRANSFORM_FUNCS = {None: None, "log": np.log, "log1p": np.log1p}

CSS = """
:root{--bg:#ffffff;--fg:#1d1d1f;--muted:#5f6368;--line:#e3e3e3;--card:#f7f7f8;--warn:#8a5300;--warnbg:#fff4e0;
--accent:#0072B2}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#16171a;--fg:#ececec;--muted:#a0a4ab;
--line:#33353a;--card:#1f2125;--warn:#ffcf80;--warnbg:#3a2c12;--accent:#56B4E9}}
:root[data-theme="dark"]{--bg:#16171a;--fg:#ececec;--muted:#a0a4ab;--line:#33353a;--card:#1f2125;--warn:#ffcf80;
--warnbg:#3a2c12;--accent:#56B4E9}
body{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;margin:0}
main{max-width:980px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.5rem;margin:0 0 4px} h2{font-size:1.1rem;margin:32px 0 8px;border-bottom:1px solid var(--line);
padding-bottom:4px} .muted{color:var(--muted)} .card{background:var(--card);border:1px solid var(--line);
border-radius:8px;padding:12px 14px;margin:8px 0}
.warn{background:var(--warnbg);color:var(--warn);border-radius:8px;padding:8px 12px;margin:6px 0}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600} .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));
gap:12px} figure{margin:0;background:#fff;border-radius:8px;padding:6px} figure img{width:100%;height:auto}
figcaption{color:#333;font-size:.8rem;padding:4px 2px} code{font-size:.85em}
.wrap{overflow-x:auto}
.top{display:flex;align-items:center;justify-content:space-between;gap:16px;border-bottom:1px solid var(--line);
padding-bottom:10px;margin-bottom:14px} .top img{height:44px;width:auto} .logo-d{display:none}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]) .logo-l{display:none}
:root:not([data-theme="light"]) .logo-d{display:inline}}
:root[data-theme="dark"] .logo-l{display:none} :root[data-theme="dark"] .logo-d{display:inline}
.stamp{color:var(--muted);font-size:.85rem;text-align:right}
table.info{width:auto;font-size:1rem;margin:4px 0 8px} table.info th{color:var(--fg);font-weight:600;padding-right:28px;
white-space:nowrap} table.info td,table.info th{border-bottom:none;padding:3px 8px 3px 0}
.result{border:1px solid var(--line);border-radius:6px;padding:14px 18px;margin:8px 0 4px}
.result .an{font-size:1.05rem;margin:0} .result .p{font-size:1.9rem;font-weight:700;margin:6px 0 2px;
font-variant-numeric:tabular-nums} .result .eff{font-size:1rem;margin:0 0 6px}
.result table{width:auto;margin-top:8px} .ok{color:#00775a;font-weight:600} .bad{color:#b34d00;font-weight:600}
.warn2{color:#8a5300;font-weight:600}
.sec{margin:6px 0} .sec b{color:var(--accent)}
"""


def _fig_to_data_uri(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _fmt(x, nd=3):
    if x is None:
        return "NA"
    try:
        if not np.isfinite(float(x)):
            return "NA"
    except (TypeError, ValueError):
        return html.escape(str(x))
    x = float(x)
    if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
        return f"{x:.2e}"
    return f"{x:.{nd}g}"


def _p(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(p):
        return "NA"
    return "&lt; 0.001" if p < 0.001 else f"{p:.3g}"


def _table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    head = "".join(f"<th>{html.escape(t)}</th>" for _, t in cols)
    body = ""
    for r in rows:
        body += "<tr>" + "".join(f"<td>{r.get(k, '')}</td>" for k, _ in cols) + "</tr>"
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


_DF_TEXT = {"between-within": "between-within df", "satterthwaite": "Satterthwaite df", "wald": "Wald z test",
            "bayes": "posterior"}


def model_label(label: str, df_method) -> str:
    """Label of a fitted model's group-effect p-value, named by the test that produced it.

    The recommendation may name the test it asks for (e.g. "parametric bootstrap LRT (B = 1000)"); the fitted
    model's coefficient p-value is a Wald or between-within p-value, so that name is replaced by the reference
    distribution actually used (``df_method`` of :func:`hierscope.stats.fit`). The bootstrap p-value has a row of
    its own.
    """
    base = re.sub(r",?\s*(parametric bootstrap LRT \(B = \d+\)|between-within df|Satterthwaite df|Wald z test|posterior)$",
                  "", str(label)).strip().rstrip(",")
    base = re.sub(r",?\s*(parametric bootstrap LRT \(B = \d+\)|between-within df)", "", base).strip().rstrip(",")
    test = _DF_TEXT.get(str(df_method)) if df_method is not None and pd.notna(df_method) else None
    return f"{base}, {test}" if test else base


def collect(df: pd.DataFrame, design: Design, response: str, transform: Optional[str] = "recommended",
            kind: Optional[str] = None, offset: Optional[str] = None, models: bool = True,
            bootstrap: Optional[int] = None, intervals: int = 200, effect_sd: Optional[float] = None,
            seed: int = 0) -> dict:
    """Run every analysis of the report and return the results (no HTML)."""
    from .plan import power_table
    from .stats import naive_row_test, permutation_test, recommend, subunit_level_test, unit_level_test

    from .stats.engines import effect_metadata, rate_data
    # Rows with design values and a finite outcome. Each analysis then leaves out only the rows that have no value on
    # its own scale: a zero is lost on the log scale, but the recommended test on log(1 + count) must keep it.
    n_given = len(df)
    df = df.reset_index(drop=True)
    df = df.loc[usable_rows(df, design, response).index]
    rec = recommend(df, design, response, kind=kind, offset=offset)
    if transform == "recommended":
        transform = {"count": "log1p", "positive_skewed": "log"}.get(rec.kind)
        if offset and rec.kind == "count":
            transform = None
    tf = TRANSFORM_FUNCS[transform]
    analysis_df = rate_data(df, response, offset if rec.kind == "count" else None)
    out: dict = {"response": response, "transform": transform, "design": design.to_dict(), "errors": [],
                 "analysis_df": analysis_df, "offset": offset, "diagnostics": []}
    out["audit"] = audit(analysis_df, design, response, transform=tf, intervals=intervals, seed=seed, interval_method="gpq")
    n_used, msgs = out["audit"].n_rows, out["audit"].messages
    if n_used < n_given:  # one count, relative to the table that was given
        msgs[:] = [rows_left_out(n_given - n_used, n_given)] + [m for m in msgs if m != rows_left_out(len(df) - n_used, len(df))]
    out["recommendation"] = rec

    def on_scale(name):  # rows and groups that have values on a scale, which need not be the one chosen for the audit
        q = usable_rows(design.prepare(analysis_df), design, response, TRANSFORM_FUNCS[name])
        return len(q), (q[GROUP].nunique() if design.group else 0)

    out["fpr"] = None
    if design.group:
        from .fpr import predict_error_rates

        try:
            d_f = analysis_df.assign(**{response: tf(analysis_df[response])}) if tf is not None else analysis_df
            out["fpr"] = predict_error_rates(d_f, design, response, seed=seed)
        except Exception as exc:  # noqa: BLE001 - reported, not fatal (e.g. more than two groups)
            out["errors"].append(f"predicted false-positive rates: {exc}")
    comp = []
    if design.group:
        try:
            r = naive_row_test(analysis_df, design, response, transform=tf)
            comp.append({"label": "row-level t (ignores the design)", "kind": "naive", "n": r.get("n"), **_est(r)})
        except Exception as exc:  # noqa: BLE001 - a failed comparison is reported, not fatal
            out["errors"].append(f"row-level test: {exc}")
        if design.subunit:
            try:
                r = subunit_level_test(analysis_df, design, response, transform=tf)
                comp.append({"label": "subunit-level t (ignores the units)", "kind": "naive", "n": r.get("n"), **_est(r)})
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"subunit-level test: {exc}")
    try:
        r = unit_level_test(analysis_df, design, response, transform=tf)
    except ValueError as exc:
        out["errors"].append(f"unit-level test: {exc}")
        r = {"estimate": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "method": "no two-group test"}
    r.update(effect_metadata(transform=transform, offset=offset if rec.kind == "count" else None))
    out["unit_test"] = r
    comp.append({"label": "unit-level t", "kind": "unit", "n": r.get("n_units"), **_est(r)})
    # the recommended analysis, when it is a unit-level test (e.g. counts with few units per group): run it on the
    # scale the recommendation names, so that the headline is the recommended test and not an alternative model
    prim = out["recommendation"].primary
    out["primary_test"] = None
    if prim.get("engine") == "python" and prim.get("method") == "unit_level_test" and (not design.group or on_scale(prim.get("transform"))[1] == 2):
        ptf = prim.get("transform")
        if ptf == transform:
            out["primary_test"] = {**r, "transform": ptf, "label": prim["label"]}
        else:
            rp = unit_level_test(analysis_df, design, response, transform=TRANSFORM_FUNCS[ptf])
            rp.update(effect_metadata(transform=ptf, offset=prim.get("offset")))
            n_prim = on_scale(ptf)[0]
            if n_prim != n_used:
                msgs.insert(1, f"The main result is the recommended test on the {ptf or 'original'} scale, with {n_prim} rows. "
                               f"The audit and the other comparisons are on the {transform or 'original'} scale, with {n_used} rows.")
            out["primary_test"] = {**rp, "transform": ptf, "label": prim["label"]}
            comp.append({"label": prim["label"], "kind": "unit", "n": rp.get("n_units"), **_est(rp)})
    try:
        r = permutation_test(analysis_df, design, response, transform=tf, seed=seed)
    except ValueError as exc:
        out["errors"].append(f"permutation: {exc}")
        r = {"estimate": np.nan, "p": np.nan, "min_p": np.nan}
    out["permutation"] = r
    comp.append({"label": f"unit-level permutation (min p {r['min_p']:.2g})", "kind": "unit", "n": r.get("n_units"),
                 "estimate": r["estimate"], "lo": np.nan, "hi": np.nan, "p": r["p"]})
    out["model"] = None
    out["model_is_primary"] = False
    spec = prim if prim.get("engine") in ("lme4", "glmmTMB") else next(
        (a for a in out["recommendation"].alternatives if a.get("engine") in ("lme4", "glmmTMB")), None)
    out["model_status"] = "was not fitted (models=False)" if not models else "needs R"
    if models and spec is not None and design.group and on_scale(spec.get("transform"))[1] == 2:
        from .stats import RError, find_rscript, fit

        if find_rscript() is None:
            out["errors"].append("R not found: mixed model skipped (install R and lme4, see `hierscope check-r`)")
        else:
            b = spec.get("bootstrap", 0) if bootstrap is None else bootstrap
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    m = fit(df, design, response, family=spec.get("family", "gaussian"), engine=spec["engine"],
                            transform=spec.get("transform"), offset=spec.get("offset"), bootstrap=int(b or 0),
                            seed=seed + 1)
                out["errors"].extend(str(w.message) for w in caught)
                # Metadata also covers third-party fit providers returning the legacy schema.
                for key, value in effect_metadata(spec.get("family", "gaussian"), spec.get("transform"), spec.get("offset")).items():
                    if key not in m:
                        m[key] = value
                out["model"] = m
                out["model_is_primary"] = spec is prim
                g = m[m["term"].astype(str).str.startswith("hs_group")]
                if len(g):
                    row = g.iloc[0]
                    out["diagnostics"] = fit_diagnostics(row)
                    label = model_label(spec["label"], row.get("df_method"))
                    comp.append({"label": label, "kind": "model", "n": row.get("n_obs"), "estimate": row["estimate"],
                                 "lo": row["lo"], "hi": row["hi"], "p": row["p"]})
                    if b and pd.notna(row.get("p_boot")):
                        nb, na = row.get("n_boot"), row.get("n_boot_attempted")
                        used = (f"{int(nb)} of {int(na)} refits" if pd.notna(nb) and pd.notna(na) and int(nb) != int(na)
                                else f"B = {int(nb) if pd.notna(nb) else int(b)}")
                        comp.append({"label": f"same model, parametric bootstrap LRT ({used})", "kind": "bootstrap",
                                     "n": row.get("n_obs"), "estimate": row["estimate"], "lo": np.nan, "hi": np.nan,
                                     "p": row["p_boot"]})
                if _group_row(m) is None:
                    out["model_status"] = "could not be fitted (see the errors below the results table)"
                    out["errors"].append("mixed model: group effect is nonfinite, nonconverged or convergence unrecorded; headline falls back to unit-level analysis")
            except (RError, ValueError) as exc:
                out["model_status"] = "could not be fitted (see the errors below the results table)"
                out["errors"].append(f"mixed model: {str(exc)[:300]}")
    for row in comp:
        spec_meta = effect_metadata(transform=transform, offset=offset if rec.kind == "count" else None)
        if row["kind"] in ("model", "bootstrap"):
            spec_meta = effect_metadata(spec.get("family", "gaussian"), spec.get("transform"), spec.get("offset"))
        elif row["label"] == prim["label"]:
            spec_meta = effect_metadata(transform=prim.get("transform"), offset=prim.get("offset"))
        row.update(spec_meta)
    out["comparison"] = pd.DataFrame(comp)
    a = out["audit"]
    v = a.variance
    if effect_sd is None:
        tot = (v["sigma2_unit"] or 0) + (v["sigma2_subunit"] or 0) + (v["sigma2_resid"] or 0)
        est = out["unit_test"].get("estimate")
        effect_sd = abs(est) / np.sqrt(tot) if (tot > 0 and est is not None and np.isfinite(est) and est != 0) else 0.8
        effect_sd = float(np.clip(effect_sd, 0.2, 2.0))
    out["effect_sd"] = effect_sd
    # the power table is for groups of independent units (or one sample); when the group varies within units the
    # unit-level test is paired and its power depends on the unit x group variance, which the table does not use
    out["power_note"] = None
    if design.group and a.summary.get("group_layout") == "within":
        out["power"] = None
        out["power_note"] = ("The group varies within units (paired design). The power table of hierscope is for groups "
                             "of independent units and is not shown: the power of the paired unit-level test depends on "
                             "the variance of the within-unit difference (unit x group), which this table does not use.")
    else:
        out["power"] = power_table(v["icc_unit"], v["icc_subunit"] or 0.0, effect_sd,
                                   design="two-group" if design.group else "one-sample")
    return out


def _est(r: dict) -> dict:
    return {"estimate": r.get("estimate"), "lo": r.get("lo", np.nan), "hi": r.get("hi", np.nan), "p": r.get("p")}


def _figures(df, design, response, transform, res) -> dict:
    try:
        import matplotlib
    except ImportError:
        res["errors"].append("matplotlib is not installed: figures omitted (pip install \"hierscope[plot]\")")
        return {}
    from . import plot as hp

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = {}
    transform = res["transform"]
    df = res["analysis_df"]
    tf = TRANSFORM_FUNCS[transform]
    try:
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        hp.superplot(df, design, response, transform=tf, ax=ax,
                     ylabel=f"{transform}({response})" if transform else response)
        figs["superplot"] = _fig_to_data_uri(fig)
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"SuperPlot: {exc}")
    try:
        fig, ax = plt.subplots(figsize=(4.6, 1.5))
        hp.audit_plot(res["audit"], labels=[response], ax=ax)
        figs["audit"] = _fig_to_data_uri(fig)
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"variance plot: {exc}")
    if design.group and len(res["comparison"]):
        try:
            c = res["comparison"]
            groups = list(c.groupby("estimand", sort=False))
            fig, axes = plt.subplots(len(groups), 1, squeeze=False,
                                     figsize=(5.5, sum(0.4 * len(x) + 1.3 for _, x in groups)))
            for ax, (estimand, rows) in zip(axes[:, 0], groups):
                hp.compare_methods(rows, ax=ax, xlabel=estimand)
            fig.tight_layout()
            figs["forest"] = _fig_to_data_uri(fig)
        except Exception as exc:  # noqa: BLE001
            res["errors"].append(f"forest plot: {exc}")
    if res.get("power") is None:
        return figs
    try:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        hp.power_plot(res["power"], ax=ax)
        figs["power"] = _fig_to_data_uri(fig)
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"power plot: {exc}")
    return figs


def _logo_img(name: str, cls: str) -> str:
    path = Path(__file__).with_name("assets") / name
    if not path.exists():
        return ""
    uri = "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img class="{cls}" alt="hierscope" src="{uri}">'


def _header(res: dict, response: str, transform: Optional[str], title: str) -> str:
    """Logo, title and the declared design at body text size."""
    a, d = res["audit"], res["design"]
    scale = {"log": "log scale", "log1p": "log(1 + x) scale"}.get(transform, f"{transform} scale" if transform else "")
    upg = a.summary.get("units_per_group", {})
    layout = a.summary.get("group_layout")
    spu = a.summary.get("subunits_per_unit") or {}
    n_sub = int(round(spu["mean"] * a.n_units)) if isinstance(spu, dict) and "mean" in spu else None
    e = html.escape
    rows = [("Outcome", f"<code>{e(response)}</code>" + (f", analysed on the {e(scale)}" if scale else ""))]
    if res.get("offset"):
        rows.append(("Exposure / rate estimand", f"Row rate {e(response)}/{e(res['offset'])}; mean within subunits, then units"))
    rows.append(("Experimental unit", f"<code>{e(str(d['unit']))}</code>: {a.n_units} units"))
    if d.get("group"):
        g = ", ".join(f"{e(str(k))}: {v} units" for k, v in upg.items())
        ref = f"; reference {e(str(d['reference']))}" if d.get("reference") else ""
        lay = {"within": "; groups vary within units", "between": "; groups vary between units"}.get(layout, "")
        rows.append(("Groups", f"<code>{e(str(d['group']))}</code> ({g}){ref}{lay}"))
    if d.get("subunit"):
        rows.append(("Subunit", f"<code>{e(str(d['subunit']))}</code>" + (f": {n_sub} nested in the units" if n_sub else "")))
    rows.append(("Rows", f"{a.n_rows}"))
    info = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return (f'<header class="top"><div>{_logo_img("logo_light.svg", "logo-l")}{_logo_img("logo_on_dark.svg", "logo-d")}'
            f'</div><div class="stamp">hierscope {__version__}<br>{datetime.now():%Y-%m-%d %H:%M}</div></header>'
            f"<h1>{e(title)}</h1><table class=\"info\">{info}</table>")


def fit_diagnostics(row) -> list[str]:
    """Surface diagnostics even when a coefficient has a finite p-value."""
    keys = ("converged", "singular", "optimizer", "message", "fallback", "retried", "n_boot",
            "n_boot_attempted", "n_boot_failed", "n_boot_conv_warn", "n_boot_retried", "observed_conv_warn",
            "p_boot_converged", "p_boot_first_attempt")
    return [f"{key}: {row[key]}" for key in keys if key in row and pd.notna(row[key])]


def questionable_fit(row) -> bool:
    for key in ("singular", "observed_conv_warn", "n_boot_failed", "n_boot_conv_warn"):
        if pd.notna(row.get(key)) and bool(row.get(key)):
            return True
    return any(pd.notna(row.get(key)) and bool(str(row.get(key)).strip()) for key in ("message", "fallback"))


def _group_row(model):
    """Only a converged group coefficient with a finite p-value is headline eligible."""
    if model is None:
        return None
    g = model[model["term"].astype(str).str.startswith("hs_group")]
    if not len(g) or not np.isfinite(pd.to_numeric(g.iloc[0].get("p"), errors="coerce")):
        return None
    row = g.iloc[0]
    if "converged" not in row or pd.isna(row["converged"]) or not bool(row["converged"]):
        return None
    return row


def headline(res: dict) -> tuple[str, object, Optional[str]]:
    """Which result the report leads with, and its scale: ``("model", fit table, transform)``,
    ``("primary", test dict, transform)`` or ``("unit", test dict, transform)``.

    The mixed model leads only when it is the recommended (primary) analysis; a model fitted as an alternative (e.g.
    the count GLMM with few units per group) is shown in the comparison table, never as the main result.
    """
    model = res.get("model")
    if res.get("model_is_primary") and _group_row(model) is not None:
        return "model", model, res["recommendation"].primary.get("transform")
    if res.get("primary_test") is not None:
        return "primary", res["primary_test"], res["primary_test"].get("transform")
    return "unit", res["unit_test"], res.get("transform")


def _key_result(res: dict, transform: Optional[str]) -> str:
    """Main result: the recommended analysis (or the unit-level test when the model needs R) and its p-value."""
    from .report import _finite as _finite_num, _p as _ptext, effect_text

    rec = res["recommendation"]
    kind, obj, transform = headline(res)
    if kind == "model":
        row = _group_row(obj)
        name = model_label(rec.primary["label"], row.get("df_method"))
        if questionable_fit(row):
            name = "QUESTIONABLE FIT — " + name
        est, lo, hi, p = row["estimate"], row["lo"], row["hi"], row["p"]
        contrast, note = None, ""
        if pd.notna(row.get("p_boot")):
            p = float(row["p_boot"])
            name = re.sub(r", (between-within df|Wald z test|Satterthwaite df)$", "", name) + ", parametric bootstrap LRT"
            note = "Coefficient interval is on the fitted model scale. Parametric bootstrap " + _ptext(p) + "."
    elif kind == "primary":
        name = obj["label"]
        est, lo, hi, p = obj.get("estimate"), obj.get("lo"), obj.get("hi"), obj.get("p")
        contrast, note = obj.get("contrast"), ""
        if _group_row(res.get("model")) is not None:
            note = ("The mixed model in the results table is an alternative (e.g. for a rate ratio or covariates), "
                    "not the recommended analysis.")
    else:
        ut = obj
        name = ut.get("method", "unit-level test")
        est, lo, hi, p = ut.get("estimate"), ut.get("lo"), ut.get("hi"), ut.get("p")
        contrast, note = ut.get("contrast"), ""
        if rec.primary.get("engine") in ("lme4", "glmmTMB"):
            why = res.get("model_status", "needs R")
            note = (f"The recommended model, {rec.primary['label']}, {why}; the unit-level test shown here is available "
                    "without it.")
    if res.get("diagnostics"):
        note += " Fit diagnostics: " + "; ".join(res["diagnostics"]) + "."
    note += f" Scope: {rec.scope_status}. " + "; ".join(rec.scope_reasons)
    if rec.primary.get("calibration") == "extrapolated":
        flag = getattr(rec, "flag", None)
        why_x = (f"this analysis was {flag} for this outcome type" if flag else
                 "this analysis was not calibrated by simulation for this outcome type (binary outcomes follow the "
                 "count results by analogy)")
        note = (f"Extrapolated: {why_x}. " + note).strip()
    fpr_rows = ""
    fr = res.get("fpr")
    if fr is not None and len(fr):
        for _, r in fr.iterrows():
            lab = str(r["analysis"])
            if lab.endswith("on units") or lab == "t-test on rows":
                lo_, hi_ = r.get("lo"), r.get("hi")
                if not _finite_num(r["fpr"]):  # no prediction: never shown as acceptable (as in the browser application)
                    fpr_rows += (f"<tr><td>{html.escape(lab)}</td><td>NA</td>"
                                 '<td class="warn2">not assessed (no predicted rate)</td></tr>')
                    continue
                x = float(r["fpr"])  # same thresholds as the browser application
                has_iv = _finite_num(lo_) and _finite_num(hi_)
                cls, verdict = (("bad", "wrong too often") if x > 0.1 else ("warn2", "slightly too often") if x > 0.065
                                else ("ok", "predicted rate <= 6.5% (model-based)"))
                if has_iv and (min(float(lo_), x) <= 0.065 < max(float(hi_), x) or min(float(lo_), x) <= 0.1 < max(float(hi_), x)):
                    cls, verdict = "warn2", verdict + "; uncertain: the 90% interval crosses a threshold"
                iv = f" [{100 * float(lo_):.0f}, {100 * float(hi_):.0f}]" if has_iv else ""
                fpr_rows += (f"<tr><td>{html.escape(lab)}</td><td>{100 * x:.1f}%{iv}</td>"
                             f'<td class="{cls}">{verdict}</td></tr>')
    meta = row if kind == "model" else obj
    eff = effect_text(est, lo, hi, transform, contrast, family=meta.get("family"), link=meta.get("link"),
                      estimand=meta.get("estimand")) if est is not None else ""
    eff = eff[:1].upper() + eff[1:]
    ptxt = _ptext(float(p)) if _finite_num(p) else "p = NA"
    fpr_tab = ("<table><tr><th>Predicted false-positive rate at α = 0.05</th><th></th><th></th></tr>"
               + fpr_rows + "</table>") if fpr_rows else ""
    return ("<h2>Main result</h2>"
            f'<div class="result"><p class="an">{html.escape(str(name)[:1].upper() + str(name)[1:])}</p>'
            f'<p class="p">{html.escape(ptxt)}</p><p class="eff">{html.escape(eff)}.</p>'
            + (f'<p class="muted">{html.escape(note)}</p>' if note else "") + fpr_tab + "</div>")


def html_report(df: pd.DataFrame, design: Design, response: str, out: Optional[str | Path] = None,
                transform: Optional[str] = "recommended", kind: Optional[str] = None, offset: Optional[str] = None,
                models: bool = True, bootstrap: Optional[int] = None, intervals: int = 200,
                effect_sd: Optional[float] = None, title: Optional[str] = None, seed: int = 0) -> str:
    """Write (if ``out`` is given) and return a self-contained HTML report for ``response``.

    ``transform``: ``"recommended"`` (default), ``None``, ``"log"`` or ``"log1p"``. ``models=False`` skips R.
    ``bootstrap`` overrides the number of parametric bootstrap samples of the
    recommended model (default: as recommended, i.e. 1000 for counts with few
    units). ``effect_sd``: effect (in total-SD units) used for the power curves;
    by default the observed unit-level difference, limited to 0.2-2.
    """
    from .report import report_sections, effect_text

    res = collect(df, design, response, transform=transform, kind=kind, offset=offset, models=models,
                  bootstrap=bootstrap, intervals=intervals, effect_sd=effect_sd, seed=seed)
    transform = res["transform"]
    figs = _figures(df, design, response, transform, res)
    a, rec = res["audit"], res["recommendation"]
    v, iv = a.variance, a.intervals or {}
    t = title or f"Analysis report: {response}"
    d = res["design"]

    def rng(k, nd=2):
        if k not in iv or not all(np.isfinite(iv[k])):
            return ""
        return f" ({_fmt(iv[k][0], nd)} to {_fmt(iv[k][1], nd)})"

    audit_rows = [
        {"k": "Experimental unit", "v": f"{html.escape(str(d['unit']))}: {a.n_units} units"},
        {"k": "Groups", "v": html.escape(", ".join(f"{g}: {n}" for g, n in a.summary.get("units_per_group", {}).items()))
         or "one sample"},
        {"k": "Group layout", "v": html.escape(str(a.summary.get("group_layout", "")))},
        {"k": "Rows analysed", "v": str(a.n_rows)},
        {"k": "ICC, unit level", "v": _fmt(v["icc_unit"], 2) + rng("icc_unit")},
        {"k": "ICC, subunit level", "v": (_fmt(v["icc_subunit"], 2) + rng("icc_subunit")) if v["icc_subunit"] is not None else "–"},
        {"k": "Design effect", "v": _fmt(a.design_effect, 3) + rng("design_effect", 3)},
        {"k": "Effective sample size", "v": _fmt(a.n_effective, 3) + rng("n_effective", 3)},
        *([{"k": "Variance of the within-unit contrast, unit level / row level", "v": _fmt(a.contrast_variance_ratio, 3)}]
          if a.contrast_variance_ratio is not None else []),
        {"k": "Smallest attainable permutation p", "v": _fmt(a.min_permutation_p, 2)},
    ]
    comp_rows = []
    for _, r in res["comparison"].iterrows():
        ci = (f"{_fmt(r['lo'])} to {_fmt(r['hi'])}" if pd.notna(r.get("lo")) and pd.notna(r.get("hi")) else "–")
        comp_rows.append({"m": html.escape(str(r["label"])), "n": _fmt(r.get("n"), 6), "scale": html.escape(str(r["estimand"])), "e": html.escape(effect_text(r["estimate"], scale=r.get("transform"), family=r.get("family"), estimand=r.get("estimand"))),
                          "ci": ci, "p": _p(r["p"])})
    pw = res["power"]
    if pw is not None:
        pw_tab = pw.pivot_table(index="units", columns="subunits_per_unit", values="power")
        pw_rows = [{"u": str(int(u)), **{str(int(c)): _fmt(pw_tab.loc[u, c], 2) for c in pw_tab.columns}} for u in pw_tab.index]
        pw_cols = [("u", "units / group" if res["design"].get("group") else "units")] + [
            (str(int(c)), f"{int(c)} subunits") for c in pw_tab.columns]
        plan_block = (f'<p class="muted">Power of the unit-level test for a difference of {res["effect_sd"]:.2g} total SD, '
                      "from the ICCs above. With few units the ICCs are imprecise (see the intervals in section 1), so treat "
                      "these values as a rough guide.</p>\n" + _table(pw_rows, pw_cols))
    else:
        plan_block = f'<p class="muted">{html.escape(res.get("power_note") or "")}</p>'
    power_fig_text = f"Power for a difference of {res['effect_sd']:.2g} SD from the audited variance components."
    h_kind, h_obj, h_scale = headline(res)
    sections = report_sections(a, h_obj, scale=h_scale)
    key_block = _key_result(res, transform)

    fr = res.get("fpr")
    if fr is not None and len(fr):
        from .calibration import measured_accuracy
        _upg = a.summary.get("units_per_group", {})
        _n = int(min(_upg.values())) if _upg else None
        _cal = dict(layout=a.summary["group_layout"], kind=res["recommendation"].kind, exposure=bool(res.get("offset")))
        fpr_rows = [{"a": html.escape(str(r["analysis"])), "v": f"{100 * r['fpr']:.1f}%",
                     "ci": f"{100 * r['lo']:.1f}–{100 * r['hi']:.1f}%",
                     "m": html.escape(measured_accuracy(r["analysis"], _n, **_cal) or "not in the calibration study")}
                    for _, r in fr.iterrows()]
        fpr_block = ("<h3>Predicted false-positive rate at α = 0.05</h3>"
                     + _table(fpr_rows, [("a", "Analysis"), ("v", "Predicted rate"), ("ci", "90% uncertainty interval"),
                                         ("m", "Measured accuracy with estimated components")])
                     + '<p class="muted">How often each analysis would report a difference that does not exist, in this '
                       "design and with the variance components estimated from these data (Eq. 2 and 3 of the hierscope paper); "
                       "the interval is the uncertainty of this model-based rate due to the estimated components. "
                       "Use an analysis whose rate is close to 5%.</p>"
                     + (f'<p class="muted">{html.escape(fr.attrs["mann_whitney"])}.</p>' if fr.attrs.get("mann_whitney") else ""))
    else:
        fpr_block = ""

    def fig(key, cap):
        return (f'<figure><img alt="{html.escape(cap)}" src="{figs[key]}"><figcaption>{html.escape(cap)}</figcaption>'
                "</figure>") if key in figs else ""

    if offset:
        sections["methods"] += f" Exposure was declared as {offset}; Python unit-level analyses compare row-level count/exposure rates averaged within subunits then units; offset GLMMs use log({offset}) and estimate a conditional rate ratio."
    warn = "".join(f'<div class="warn">{html.escape(m)}</div>' for m in a.messages + rec.notes)
    errs = "".join(f'<div class="warn">{html.escape(e)}</div>' for e in res["errors"])
    alts = "".join(f"<li>{html.escape(x['label'])}</li>" for x in rec.alternatives)
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(t)}</title><style>{CSS}</style></head>
<body><main>
{_header(res, response, transform, t)}
{key_block}

<h2>1. Design audit</h2>
{_table(audit_rows, [("k", "Quantity"), ("v", "Value (95% GPQ ICC interval where supported)")])}
{warn}

{fpr_block}

<h2>2. Recommended analysis</h2>
<div class="card"><b>Outcome type:</b> {html.escape(rec.kind)}<br><b>Primary:</b> {html.escape(rec.primary['label'])}{f' <b>(extrapolated: {getattr(rec, "flag", "not calibrated by simulation")})</b>' if rec.primary.get('calibration') == 'extrapolated' else ''}
<br><b>Scope:</b> {html.escape(rec.scope_status)}; {html.escape("; ".join(rec.scope_reasons))}<br><b>Alternatives:</b><ul>{alts}</ul></div>

<h2>3. Results</h2>
{_table(comp_rows, [("m", "Analysis"), ("n", "n treated as independent"), ("scale", "Estimand / scale"), ("e", "Effect (ratio for log-link models)"), ("ci", "95% CI"), ("p", "p")])}
<p class="muted">Rows above the unit-level tests ignore the design and are shown only for comparison.</p>
{errs}
<div class="warn">{html.escape("; ".join(res["diagnostics"]))}</div>
<div class="grid">
{fig("superplot", "SuperPlot: small points subunit means, large points unit means, band: interval of the mean of unit means.")}
{fig("forest", "Competing analyses of the same contrast.")}
{fig("audit", "Shares of variance at each level, with design effect and effective n.")}
{fig("power", power_fig_text)}
</div>

<h2>4. Sample-size planning</h2>
{plan_block}

<h2>5. Methods and results text</h2>
<div class="card"><p class="sec"><b>Methods.</b> {html.escape(sections["methods"])}</p>
<p class="sec"><b>Results.</b> {html.escape(sections["results"])}</p></div>
<p class="muted">Generated by hierscope; edit the paragraph to the style of the journal. Numbers are copied, not interpreted.</p>
</main></body></html>"""
    if out is not None:
        Path(out).write_text(doc, encoding="utf-8")
    return doc
