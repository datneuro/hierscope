"""Command line: ``hierscope run|audit|recommend|fit|report|plan|verify-channels|check-r``."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd


def _design(a):
    from .design import Design

    return Design(unit=a.unit, group=a.group, subunit=a.subunit, covariates=tuple(a.covariate or ()), reference=a.reference)


def _add_design_args(p):
    p.add_argument("table", help="tidy CSV table")
    p.add_argument("--response", required=True)
    p.add_argument("--unit", required=True, help="experimental unit column (donor, animal)")
    p.add_argument("--group", default=None, help="group/condition column (omit for one-sample)")
    p.add_argument("--subunit", default=None, help="nested sampling column (FOV, image)")
    p.add_argument("--covariate", action="append", help="covariate column (repeatable)")
    p.add_argument("--reference", default=None, help="reference group level")


TRANSFORMS = {"none": None, "log": np.log, "log1p": np.log1p}


def _bayes_summary(r: dict) -> str:
    """Plain-text report of a bayes_test() result."""
    lines = [r["method"], f"formula: {r['formula']}   n = {r['n']}, units = {r['n_units']}",
             f"{r['term']} ({r['scale']}): median {r['estimate']:.4g}, {int(100 * r['level'])}% CrI "
             f"[{r['lo']:.4g}, {r['hi']:.4g}], pd = {r['pd']:.3f}"]
    if r.get("ratio"):
        q = r["ratio"]
        lines.append(f"ratio: {q['estimate']:.4g} [{q['lo']:.4g}, {q['hi']:.4g}]")
    dg = r["diagnostics"]
    lines.append(f"diagnostics: max R-hat {dg['rhat_max']:.3f}, min bulk/tail ESS {dg['ess_bulk_min']:.0f}/"
                 f"{dg['ess_tail_min']:.0f}, divergences {int(dg['divergences'])}")
    lines.append("posterior predictive checks (ppp): "
                 + ", ".join(f"{c['statistic']} {c['ppp']:.3f}" for c in r["ppc"]))
    sens = r.get("sensitivity")
    if sens is not None and len(sens):
        lines.append("prior sensitivity:")
        for _, row in sens.iterrows():
            lines.append(f"  {row['label']}: median {row['median']:.4g} [{row['lo']:.4g}, {row['hi']:.4g}], pd {row['pd']:.3f}")
    lines.append("flags: " + ("; ".join(r["flags"]) if r["flags"] else "none"))
    return "\n".join(lines)


def _scene_arg(v: str):
    """A scene given on the command line: an index if it is a number, else a name."""
    return int(v) if v.strip().lstrip("-").isdigit() else v


def main(argv=None) -> int:
    # A redirected or piped output on Windows uses the ANSI code page: escape what it cannot show instead of failing.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    ap = argparse.ArgumentParser(prog="hierscope", description="Design-aware 3D confocal quantification")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="process images from a YAML config")
    p.add_argument("config")
    p.add_argument("--limit", type=int, default=None)

    p = sub.add_parser("audit", help="pseudoreplication audit of a table")
    _add_design_args(p)
    p.add_argument("--transform", choices=list(TRANSFORMS), default="none")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("recommend", help="suggest a model")
    _add_design_args(p)
    p.add_argument("--kind", default=None)
    p.add_argument("--offset", default=None)

    p = sub.add_parser("fit", help="fit a mixed model in R or a Python unit-level test")
    _add_design_args(p)
    p.add_argument("--engine", default="lme4", choices=["lme4", "glmmTMB", "brms", "unit", "permutation"])
    p.add_argument("--family", default="gaussian")
    p.add_argument("--transform", choices=list(TRANSFORMS), default="none")
    p.add_argument("--offset", default=None)
    p.add_argument("--no-subunit-effect", action="store_true")
    p.add_argument("--df-method", default="auto", choices=["auto", "wald", "between-within"],
                   help="small-sample reference distribution for mixed-model tests")
    p.add_argument("--bootstrap", type=int, default=0,
                   help="parametric bootstrap samples for a likelihood-ratio test of the group factor (0 = off)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--prior", default="flat", help="brms engine: prior on the group effect (flat, weakly or an SD)")
    p.add_argument("--no-sensitivity", action="store_true", help="brms engine: skip the prior sensitivity refits")
    p.add_argument("--iter", type=int, default=4000, help="brms engine: iterations per chain")
    p.add_argument("--report", action="store_true", help="also print a methods/results paragraph")
    p.add_argument("--by", default=None, help="unit/permutation engines: test within each level of this column")
    p.add_argument("--padj", default="holm", choices=["holm", "bonferroni", "fdr_bh"],
                   help="multiple-testing adjustment across the levels of --by")

    p = sub.add_parser("report", help="write a self-contained HTML report (audit, recommended analysis, figures, power)")
    _add_design_args(p)
    p.add_argument("--transform", choices=["recommended", "none", "log", "log1p"], default="recommended")
    p.add_argument("--kind", default=None, help="declared outcome type (continuous, positive_skewed, count, binary, proportion)")
    p.add_argument("--offset", default=None)
    p.add_argument("--no-models", action="store_true", help="skip the R mixed model")
    p.add_argument("--bootstrap", type=int, default=None, help="override the parametric bootstrap samples")
    p.add_argument("--intervals", type=int, default=200, help="GPQ draws for the audit ICC intervals where supported")
    p.add_argument("--effect-sd", type=float, default=None, help="effect (total SD) for the power curves")
    p.add_argument("--title", default=None)
    p.add_argument("-o", "--out", default="hierscope_report.html")

    p = sub.add_parser("plan", help="power table for a nested design")
    p.add_argument("--icc-unit", type=float, required=True)
    p.add_argument("--icc-subunit", type=float, default=0.0)
    p.add_argument("--effect", type=float, required=True, help="effect in total-SD units")
    p.add_argument("--units", type=int, nargs="+", default=[3, 4, 5, 6, 8, 10])
    p.add_argument("--subunits", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--rows", type=int, nargs="+", default=[10])
    p.add_argument("--one-sample", action="store_true")

    p = sub.add_parser("scenes", help="list the images (scenes) of a LIF or CZI file")
    p.add_argument("image")

    p = sub.add_parser("verify-channels", help="check channel/z order of a stack and save a montage")
    p.add_argument("image")
    p.add_argument("--scene", type=_scene_arg, default=None, help="scene index or name (see `hierscope scenes`)")
    p.add_argument("--out", default="channel_check.png")
    p.add_argument("--channels", nargs="*", default=None)

    p = sub.add_parser("check-r", help="show which R, R packages and Stan back-end are found")
    p.add_argument("--rscript", default=None)

    a = ap.parse_args(argv)

    if a.cmd == "run":
        from .pipeline import run

        tables = run(a.config, limit=a.limit)
        print(tables["log"].to_string(index=False))
        return 0

    if a.cmd == "report":
        from .html_report import html_report

        df = pd.read_csv(a.table)
        html_report(df, _design(a), a.response, out=a.out, transform=None if a.transform == "none" else a.transform,
                    kind=a.kind, offset=a.offset, models=not a.no_models, bootstrap=a.bootstrap,
                    intervals=a.intervals, effect_sd=a.effect_sd, title=a.title)
        print(f"report written to {a.out}")
        return 0

    if a.cmd in ("audit", "recommend", "fit"):
        df = pd.read_csv(a.table)
        design = _design(a)
        if a.cmd == "audit":
            from .audit import audit

            rep = audit(df, design, a.response, transform=TRANSFORMS[a.transform])
            print(json.dumps(rep.to_dict(), indent=2, default=str) if a.json else rep)
            return 0
        if a.cmd == "recommend":
            from .stats import recommend

            print(recommend(df, design, a.response, kind=a.kind, offset=a.offset))
            return 0
        from .stats import fit, permutation_test, unit_level_test

        result = None
        if a.by and a.engine not in ("unit", "permutation"):
            raise SystemExit("--by is available with --engine unit or --engine permutation only")
        if a.by and a.engine in ("unit", "permutation"):
            from .stats import compare_by

            fn = unit_level_test if a.engine == "unit" else permutation_test
            print(compare_by(df, design, a.response, a.by, test=fn, method=a.padj,
                          transform=TRANSFORMS[a.transform], offset=a.offset).to_string(index=False))
        elif a.engine == "unit":
            result = unit_level_test(df, design, a.response, transform=TRANSFORMS[a.transform], offset=a.offset)
            print(result)
        elif a.engine == "permutation":
            result = permutation_test(df, design, a.response, transform=TRANSFORMS[a.transform], offset=a.offset)
            print(result)
        elif a.engine == "brms":  # full Bayesian workflow: diagnostics, PPC, prior sensitivity
            from .stats import bayes_test

            tr = None if a.transform == "none" else a.transform
            r = bayes_test(df, design, a.response, family=a.family, transform=tr, offset=a.offset,
                           include_subunit=not a.no_subunit_effect, prior=a.prior,
                           sensitivity=not a.no_sensitivity, iter=a.iter, seed=a.seed)
            print(_bayes_summary(r))
            result = r
        else:
            tr = None if a.transform == "none" else a.transform
            out = fit(df, design, a.response, family=a.family, engine=a.engine, transform=tr, offset=a.offset,
                      include_subunit=not a.no_subunit_effect, df_method=a.df_method,
                      bootstrap=a.bootstrap, seed=a.seed)
            print(out.to_string(index=False))
            result = out
        if a.report and not a.by:
            from .audit import audit
            from .report import report

            print()
            from .stats.engines import rate_data
            audited = rate_data(df, a.response, a.offset) if a.engine in ("unit", "permutation") else df
            print(report(audit(audited, design, a.response, transform=TRANSFORMS[a.transform]), result))
        return 0

    if a.cmd == "plan":
        from .plan import power_table

        t = power_table(a.icc_unit, a.icc_subunit, a.effect, a.units, a.subunits, a.rows,
                        design="one-sample" if a.one_sample else "two-group")
        print(t.pivot_table(index="units", columns="subunits_per_unit", values="power").round(2).to_string())
        return 0

    if a.cmd == "check-r":
        from .stats import check_r

        r = check_r(a.rscript)
        print(json.dumps(r, indent=2))
        return 0 if r["ready_lme4"] else 1

    if a.cmd == "scenes":
        from .io import list_scenes

        for sc in list_scenes(a.image):
            sz = sc.get("sizes") or {}
            dims = " ".join(f"{k}={v}" for k, v in sz.items())
            print(f"{sc['index']:>3}  {sc.get('path') or sc.get('name', '')}  {dims}  {sc.get('dtype', '')}"
                  + (f"  {sc['storage']}" if sc.get("storage") else ""))
        return 0

    if a.cmd == "verify-channels":
        from .acquisition import verification_figure
        from .io import read_image

        arr, meta = read_image(a.image, a.scene)
        res = verification_figure(arr, a.out, channel_names=a.channels or meta.get("channel_names"))
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
