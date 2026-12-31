"""Predicted false-positive rate (FPR) of an analysis of nested data.

Gaussian outcomes. Under the null hypothesis every t-type test rejects when ``(a'y)^2 > t^2 y'Qy``, so that its FPR is
``P(sum_i lambda_i chi2_1 > 0)`` with ``lambda`` the eigenvalues of ``V^(1/2) (aa' - t^2 Q) V^(1/2)``: exact for any
(unbalanced) design, evaluated with Imhof's integral. For one and two levels of nesting and tests of rows this agrees
with Scariano and Davenport (1987) and Hedges (2009). A mixed model that omits the unit x group effect is represented
by generalized least squares at the values to which its REML estimates converge (an approximation).

Counts. GLMMs estimate the variance of unit means by maximum likelihood, truncated where the unit effect is zero; the FPR
of the Wald and between-within tests follows from the normal approximation on the log scale.

Components estimated from data are propagated with generalized pivotal quantities: :func:`predict_error_rates` returns
90% uncertainty intervals of the model-based rates and :func:`icc_interval` intervals for the intraclass correlations.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import least_squares

from .design import GROUP, SUBUNIT, UNIT, Design, usable_rows

__all__ = ["imhof", "fpr_ttest", "fpr_paired", "fpr_mann_whitney", "fpr_lmm_unit_only", "fpr_lmm_without_unit_by_group", "fpr_glmm", "corrected_wald",
           "predict_error_rates", "icc_interval"]


def imhof(lam: Sequence[float], df: Optional[Sequence[float]] = None) -> float:
    """``P(sum lam_i chi2(df_i) > 0)`` for independent chi-squared variables (Imhof 1961)."""
    lam = np.asarray(lam, float)
    df = np.ones(len(lam)) if df is None else np.asarray(df, float)
    keep = (np.abs(lam) > 1e-12 * np.abs(lam).max()) & (df > 0)
    lam, df = lam[keep], df[keep]
    if (lam <= 0).all():
        return 0.0
    if (lam >= 0).all():
        return 1.0
    lam = lam / np.abs(lam).max()

    def f(w):  # substitution u = w / (1 - w)
        u = w / (1 - w)
        if u <= 0:
            return 0.5 * (df * lam).sum()
        lu = lam * u
        return np.sin(0.5 * (df * np.arctan(lu)).sum()) / u * np.exp(-0.25 * (df * np.log1p(lu * lu)).sum()) / (1 - w) ** 2

    v = quad(f, 0, 1 - 1e-9, limit=2000, epsabs=1e-7, epsrel=1e-6)[0]
    return float(np.clip(0.5 + v / np.pi, 0, 1))


def _cov(unit, group, m, vu, vug, vs, ve):
    u = unit[:, None] == unit[None, :]
    return vu * u + vug * (u & (group[:, None] == group[None, :])) + np.diag(vs + ve / m)


def _rate(V, a, Q, extra, t2):
    L = np.linalg.cholesky(V + 1e-12 * np.trace(V) / len(V) * np.eye(len(V)))
    M = L.T @ (np.outer(a, a) - t2 * Q) @ L
    M = np.ascontiguousarray((M + M.T) / 2)
    # Read-only check before LAPACK: numpy 2.2.6 with OpenBLAS on Windows crashed (access violation) inside eigvalsh on
    # some valid matrices and ran when the matrix was checked first; a non-finite matrix gets a Python error, not a crash.
    if not np.isfinite(M).all():
        raise FloatingPointError("non-finite matrix in the false-positive-rate computation (check the variance components)")
    lam = np.linalg.eigvalsh(M)
    df = np.ones(len(lam))
    if extra:
        lam = np.r_[lam, [-t2 * w for w, _ in extra]]
        df = np.r_[df, [d for _, d in extra]]
    return imhof(lam, df)


def _arrays(unit, group, m):
    return (np.unique(np.asarray(unit), return_inverse=True)[1], np.unique(np.asarray(group), return_inverse=True)[1],
            np.asarray(m, float))


def fpr_ttest(unit, group, m, vu, vs, ve, vug=0.0, level="row", alpha=0.05) -> float:
    """FPR of Welch's t-test on rows, on subunit means (``"field"``) or on unit means of subunit means (``"unit"``).

    ``unit``, ``group`` and ``m`` (number of rows) have one entry per subunit. ``vu``, ``vug``, ``vs`` and ``ve`` are the
    variances of the unit, unit x group and subunit effects and of rows within subunits.
    """
    unit, group, m = _arrays(unit, group, m)
    V = _cov(unit, group, m, vu, vug, vs, ve)
    n = len(m)
    a, Q, extra, ev = np.zeros(n), np.zeros((n, n)), [], []
    for g, sign in ((0, 1.0), (1, -1.0)):
        i = np.flatnonzero(group == g)
        Vi = V[np.ix_(i, i)]
        if level == "row":
            N = m[i].sum()
            C = np.diag(m[i]) - np.outer(m[i], m[i]) / N
            a[i] = sign * m[i] / N
            q = C / ((N - 1) * N)
            s, d = (np.trace(C @ Vi) + ve * (N - len(i))) / ((N - 1) * N), N - 1
            extra.append((ve / ((N - 1) * N), N - len(i)))
        else:
            us = np.unique(unit[i])
            P = np.eye(len(i)) if level == "field" else np.array([(unit[i] == u) / (unit[i] == u).sum() for u in us])
            k = len(P)
            a[i] = sign * P.mean(0)
            q = P.T @ (np.eye(k) - 1.0 / k) @ P / ((k - 1) * k)
            s, d = np.trace(q @ Vi), k - 1
        Q[np.ix_(i, i)] = q
        ev.append((s, d))
    df = sum(s for s, _ in ev) ** 2 / sum(s * s / d for s, d in ev)
    return _rate(V, a, Q, extra, stats.t.isf(alpha / 2, df) ** 2)


def _pair_counts(unit, sub, m):
    """Ordered pairs of rows (same row, same subunit, same unit, different units) of one group."""
    m = np.asarray(m, float)
    tot = m.sum()
    same_row = tot
    same_sub = float((m * (m - 1)).sum())
    per_unit = pd.Series(m).groupby(np.asarray(unit)).sum().to_numpy()
    same_unit = float((per_unit ** 2).sum() - (m ** 2).sum())
    return np.array([same_row, same_sub, same_unit, tot * tot - same_row - same_sub - same_unit]), tot


def fpr_mann_whitney(unit, group, m, icc_unit, icc_subunit, alpha=0.05) -> float:
    """FPR of the Mann-Whitney test on rows for groups between units (normal effects, normal approximation).

    ``unit``, ``group`` and ``m`` have one entry per subunit. Pairs of indicators I(Y > X) are correlated through
    shared units and subunits; for normal data their covariance is arcsin(r)/(2 pi), with r the mean of the two
    within-group correlations (1, icc_unit + icc_subunit, icc_unit or 0). The FPR is that of a z-test whose
    variance is the one assumed by the test, (N_A + N_B + 1)/(12 N_A N_B), instead of the true variance.
    """
    unit, group, m = _arrays(unit, group, m)
    r = np.array([1.0, icc_unit + icc_subunit, icc_unit, 0.0])
    sub = np.arange(len(m))
    ca, na = _pair_counts(unit[group == 0], sub[group == 0], m[group == 0])
    cb, nb = _pair_counts(unit[group == 1], sub[group == 1], m[group == 1])
    v = sum(ca[i] * cb[j] * np.arcsin(min((r[i] + r[j]) / 2, 1.0)) for i in range(4) for j in range(4)) / (2 * np.pi)
    v /= (na * nb) ** 2
    w = (na + nb + 1) / (12 * na * nb) / v
    return float(2 * stats.norm.sf(stats.norm.isf(alpha / 2) * np.sqrt(w)))


def fpr_paired(unit, group, m, vu, vs, ve, vug=0.0, alpha=0.05) -> float:
    """FPR of the paired t-test on unit x group means (units observed in both groups)."""
    unit, group, m = _arrays(unit, group, m)
    V = _cov(unit, group, m, vu, vug, vs, ve)
    us = [u for u in np.unique(unit) if len(set(group[unit == u])) == 2]
    w = lambda u, g: ((unit == u) & (group == g)) / ((unit == u) & (group == g)).sum()  # noqa: E731
    D = np.array([w(u, 0) - w(u, 1) for u in us])
    n = len(us)
    return _rate(V, D.mean(0), D.T @ (np.eye(n) - 1 / n) @ D / (n * (n - 1)), [], stats.t.isf(alpha / 2, n - 1) ** 2)


def fpr_lmm_without_unit_by_group(unit, group, m, vu, vs, ve, vug, alpha=0.05) -> float:
    """FPR of the LMM ``(1|unit) + (1|subunit)`` when the group varies within units and its effect varies between units.

    Generalized least squares at the values of the fitted components at which the expected REML score is zero under the
    true covariance; the error term is the weighted residual mean square within units.
    """
    unit, group, m = _arrays(unit, group, m)
    V = _cov(unit, group, m, vu, vug, vs, ve)
    n = len(m)
    X = np.column_stack([np.ones(n), (group == 1).astype(float)])
    Z = (unit[:, None] == unit[None, :]).astype(float)
    eye, E = np.eye(n), np.diag(ve / m)

    def proj(th):
        W = np.linalg.inv(th[0] * Z + th[1] * eye + E)
        A = W @ X
        C = np.linalg.inv(X.T @ A)
        return W - A @ C @ A.T, C @ A.T

    def score(lth):
        P, _ = proj(np.exp(lth))
        PV = P @ V @ P
        return [(np.trace(PV @ K) - np.trace(P @ K)) / np.sqrt(np.trace(P @ K @ P @ K)) for K in (Z, eye)]

    tiny = 1e-8 * np.trace(V) / n
    th = np.exp(least_squares(score, np.log([max(vu + vug / 2, tiny), max(vs + vug / 2, tiny)])).x)
    a = proj(th)[1][1]
    var_model = a @ (th[0] * Z + th[1] * eye + E) @ a
    XF = np.column_stack([(unit == u).astype(float) for u in np.unique(unit)] + [(group == 1).astype(float)])
    D = np.diag(1 / (th[1] + ve / m))
    M = D - D @ XF @ np.linalg.pinv(XF.T @ D @ XF) @ XF.T @ D
    df = n - np.linalg.matrix_rank(XF)
    return _rate(V, a, M * var_model / df, [], stats.t.isf(alpha / 2, df) ** 2)


def fpr_lmm_unit_only(unit, group, m, vu, ve, vug, alpha=0.05) -> float:
    """FPR of the LMM ``y ~ group + (1|unit)`` on rows when the group varies within units (no subunits declared).

    ``unit``, ``group`` and ``m`` have one entry per unit x group cell (``m`` rows each). The model has no unit x group
    effect, so its error term is the row-level residual pooled within units; the contrast is the within-unit
    weighted least-squares contrast. Used by :func:`predict_error_rates` when the design has no subunit.
    """
    unit, group, m = _arrays(unit, group, m)
    X = np.column_stack([(unit == x).astype(float) for x in np.unique(unit)] + [(group == 1).astype(float)])
    W = np.diag(m)
    Pm = np.linalg.pinv(X.T @ W @ X) @ X.T @ W
    Rm = W - W @ X @ Pm
    df = m.sum() - np.linalg.matrix_rank(X)
    a = Pm[-1]
    va = a @ np.diag(1 / m) @ a
    V = _cov(unit, group, m, vu, vug, 0.0, ve)
    return _rate(V, a, Rm * va / df, [(va * ve / df, m.sum() - len(m))], stats.t.isf(alpha / 2, df) ** 2)


def fpr_glmm(n_a: int, n_b: int, test: str = "wald", floor: float = 0.0, alpha: float = 0.05) -> float:
    """FPR of the group effect of a count GLMM with ``n_a`` and ``n_b`` units (groups between units).

    ``test``: ``"wald"`` or ``"between-within"``. ``floor`` is the variance of a unit mean on the log scale with the unit
    effect at zero, relative to its variance (0: upper bound). For ``floor = 0`` the rate is
    ``2 T_nu(-c sqrt(nu / N))`` with ``N = n_a + n_b`` and ``nu = N - 2``; with ``n`` units per group it is about
    5% + 25%/n (Wald) and 5% + 11.5%/n (between-within) at ``alpha = 0.05``.
    """
    N, nu = n_a + n_b, n_a + n_b - 2
    c = stats.norm.isf(alpha / 2) if test == "wald" else stats.t.isf(alpha / 2, nu)
    if floor <= 0:
        return float(2 * stats.t.sf(c * np.sqrt(nu / N), nu))
    return quad(lambda p: 2 * stats.norm.sf(c * np.sqrt(max(stats.chi2.ppf(p, nu) / N, floor))), 0, 1, limit=400)[0]


def corrected_wald(statistic: float, n_a: int, n_b: int) -> dict:
    """Small-sample correction of the Wald statistic of a count GLMM (groups between units).

    ``t = z sqrt(nu / N)`` is referred to a t distribution with ``nu = N - 2`` df; under the normal approximation its
    FPR does not exceed the nominal level.
    """
    N, nu = n_a + n_b, n_a + n_b - 2
    if nu < 1:
        raise ValueError("at least three units are needed")
    t = float(statistic) * np.sqrt(nu / N)
    return {"statistic": t, "df": nu, "p": float(2 * stats.t.sf(abs(t), nu))}


def _summary(p: pd.DataFrame, design: Design, response: str) -> dict:
    """Sufficient statistics of the nested layout (unweighted means)."""
    if not design.group:
        raise ValueError("the predicted error rate refers to a comparison of two groups")
    if p[GROUP].nunique() != 2:
        raise ValueError("predicted error rates are available for two groups")
    keys = [UNIT, GROUP] + ([SUBUNIT] if design.subunit else [])
    f = p.groupby(keys, observed=True)[response].agg(["mean", "size", lambda v: ((v - v.mean()) ** 2).sum()]).reset_index()
    f.columns = keys + ["mean", "m", "ss"]
    levels = [v for v in p[GROUP].cat.categories if (p[GROUP] == v).any()]
    f["g"] = f[GROUP].astype(str).map({str(v): i for i, v in enumerate(levels)}).astype(int)
    c = f.groupby([UNIT, "g"], observed=True)["mean"].agg(["mean", "size"]).reset_index()
    c.columns = [UNIT, "g", "mean", "f"]
    cm = f.merge(c[[UNIT, "g", "mean"]], on=[UNIT, "g"], suffixes=("", "_c"))
    return {"fields": f, "cells": c, "within": design.group_layout(p) == "within", "subunit": bool(design.subunit),
            "ssf": float(((cm["mean"] - cm["mean_c"]) ** 2).sum()), "dff": len(f) - len(c),
            "sse": float(f["ss"].sum()), "dfe": int((f["m"] - 1).sum()),
            "mh": float(1 / np.mean(1 / f["m"])), "fh": float(1 / np.mean(1 / c["f"]))}


def _draws(s: dict, B: int, rng) -> dict:
    """Generalized pivotal quantities of the components (B draws) and the point estimates."""
    c, mh, fh = s["cells"], s["mh"], s["fh"]
    if s["dff"] < 1 and s["subunit"]:
        raise ValueError("at least one unit (and group) with two subunits is needed to separate the variance components")
    out = {}
    for name in ("est", "gpq"):
        chi = (lambda d: rng.chisquare(d, B)) if name == "gpq" else (lambda d: np.full(1, float(d)))
        ve = s["sse"] / chi(s["dfe"]) if s["dfe"] else np.zeros(B if name == "gpq" else 1)
        vs = np.maximum(s["ssf"] / chi(s["dff"]) - ve / mh, 0) if s["dff"] else np.zeros_like(ve)
        q = (vs + ve / mh) / fh
        if not s["within"]:
            ssu = sum(float(((x - x.mean()) ** 2).sum()) for _, x in c.groupby("g")["mean"])
            vu, vug = np.maximum(ssu / chi(len(c) - 2) - q, 0), np.zeros_like(q)
        else:
            w = c.pivot(index=UNIT, columns="g", values="mean").dropna()
            d, a, k = w[1] - w[0], w.mean(axis=1), len(w) - 1
            if k < 1:
                raise ValueError("at least two units observed in both groups are needed")
            vug = np.maximum(float(((d - d.mean()) ** 2).sum()) / chi(k) / 2 - q, 0)
            vu = np.maximum(float(((a - a.mean()) ** 2).sum()) / chi(k) - (vug + q) / 2, 0)
        out[name] = (vu, vug, vs, ve)
    return out


def icc_interval(df: pd.DataFrame, design: Design, response: str, level: float = 0.95, B: int = 10000, seed: int = 1) -> dict:
    """Unit (and unit x group) intraclass correlation with a generalized confidence interval."""
    p = usable_rows(df, design, response)
    d = _draws(_summary(p, design, response), B, np.random.default_rng(seed))
    if sum(float(t[0]) for t in d["est"]) <= 0:
        raise ValueError("ICC is undefined with zero estimated total variance")
    q = [(1 - level) / 2, (1 + level) / 2]
    icc = lambda t, k: t[k] / (t[0] + t[1] + t[2] + t[3])  # noqa: E731
    out = {"icc_unit": float(icc(d["est"], 0)[0]), "icc_unit_lo": float(np.quantile(icc(d["gpq"], 0), q[0])),
           "icc_unit_hi": float(np.quantile(icc(d["gpq"], 0), q[1])),
           "icc_unit_by_group": float(icc(d["est"], 1)[0]), "icc_subunit": float(icc(d["est"], 2)[0])}
    for key, k in (("icc_subunit", 2), ("icc_unit_by_group", 1)):
        out[key + "_lo"], out[key + "_hi"] = map(float, np.quantile(icc(d["gpq"], k), q))
    return out


MW_MAX_TIED_SHARE = 0.05


def tied_share(y) -> float:
    """Share of the values that belong to a group of equal values (0 for distinct values, 1 for binary data)."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if not len(y):
        return 0.0
    _, c = np.unique(y, return_counts=True)
    return float(c[c > 1].sum() / len(y))


def predict_error_rates(df: pd.DataFrame, design: Design, response: str, alpha: float = 0.05, level: float = 0.90,
                        B: int = 300, seed: int = 1) -> pd.DataFrame:
    """Predicted FPR of common analyses of ``response`` in the design of ``df``, with a 90% uncertainty interval of this model-based rate.

    One row per analysis: t-test on rows, on subunit means and on units (paired when the group varies within units),
    the LMM without the unit x group effect in within-unit designs, and the Mann-Whitney test on rows between units,
    whose ICCs are estimated from rank-normal scores (invariant to increasing transformations). ``fpr`` uses the estimated components and
    ``lo``/``hi`` the quantiles over generalized pivotal quantities.

    The Mann-Whitney expression assumes no ties. It is not given when more than ``MW_MAX_TIED_SHARE`` (5%) of the
    values are tied, i.e. equal to at least one other value (binary outcomes, small counts, coarse rounding); the reason is then stored in
    ``result.attrs["mann_whitney"]``. The coverage of its interval was not checked by simulation.
    Rows without a finite ``response`` are left out before anything is computed.
    """
    p = usable_rows(df, design, response)
    s = _summary(p, design, response)
    d = _draws(s, B, np.random.default_rng(seed))
    f = s["fields"]
    u, g, m = f[UNIT].astype(str).to_numpy(), f["g"].to_numpy(), f["m"].to_numpy()
    u = np.unique(u, return_inverse=True)[1]
    fns = {}
    if (m > 1).any():
        fns["t-test on rows"] = lambda a, b, c, e: fpr_ttest(u, g, m, a, c, e, b, "row", alpha)
    if design.subunit:
        fns["t-test on subunit means"] = lambda a, b, c, e: fpr_ttest(u, g, m, a, c, e, b, "field", alpha)
    if s["within"]:
        if design.subunit:
            fns["LMM without unit x group"] = lambda a, b, c, e: fpr_lmm_without_unit_by_group(u, g, m, a, c, e, b, alpha)
        else:  # one cell per unit x group: the model is (1|unit) on rows, whose error term is the row residual
            fns["LMM without unit x group"] = lambda a, b, c, e: fpr_lmm_unit_only(u, g, m, a, e, b, alpha)
        fns["paired t-test on units"] = lambda a, b, c, e: fpr_paired(u, g, m, a, c, e, b, alpha)
    else:
        fns["t-test on units"] = lambda a, b, c, e: fpr_ttest(u, g, m, a, c, e, b, "unit", alpha)
    mw_note = None
    ts = tied_share(p[response].to_numpy(float))
    if not s["within"] and ts > MW_MAX_TIED_SHARE:
        mw_note = (f"Mann-Whitney on rows: not predicted, {100 * ts:.0f}% of the values are tied "
                   "(the expression assumes no ties, e.g. not for binary outcomes or small counts)")
    if not s["within"] and mw_note is None:  # Mann-Whitney on rows: ICCs from rank-normal (van der Waerden) scores
        z = stats.norm.ppf(stats.rankdata(p[response].to_numpy(float)) / (len(p) + 1))
        sr = _summary(p.assign(**{response: z}), design, response)
        dr = _draws(sr, B, np.random.default_rng(seed + 7919))

        def _mw(t):
            tot = t[0] + t[1] + t[2] + t[3]
            return fpr_mann_whitney(u, g, m, t[0] / tot, t[2] / tot, alpha) if tot > 0 else alpha

        est = _mw([float(x[0]) for x in dr["est"]])
        v = [_mw([float(x[i]) for x in dr["gpq"]]) for i in range(B)]
        mw_row = {"analysis": "Mann-Whitney on rows", "fpr": est, "lo": float(np.quantile(v, (1 - level) / 2)),
                  "hi": float(np.quantile(v, (1 + level) / 2))}
    else:
        mw_row = None
    eps = 1e-9 * (sum(float(x[0]) for x in d["est"]) or 1.0)
    rows = []
    for name, fn in fns.items():
        est = fn(*[float(x[0]) + (eps if k in (0, 3) else 0.0) for k, x in enumerate(d["est"])])
        v = [fn(*[float(x[i]) + (eps if k in (0, 3) else 0.0) for k, x in enumerate(d["gpq"])]) for i in range(B)]
        lo, hi = np.quantile(v, [(1 - level) / 2, (1 + level) / 2])
        rows.append({"analysis": name, "fpr": est, "lo": float(lo), "hi": float(hi)})
    if mw_row is not None:
        rows.append(mw_row)
    res = pd.DataFrame(rows)
    if mw_note is not None:
        res.attrs["mann_whitney"] = mw_note
    return res
