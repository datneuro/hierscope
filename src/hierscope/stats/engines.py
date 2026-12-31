"""Pure-Python tests that respect (or, for comparison, ignore) the design."""

from __future__ import annotations

import itertools
import warnings
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

from ..audit import min_p_two_groups, transform_name
from ..design import GROUP, SUBUNIT, UNIT, Design, unit_means, transformed, usable_rows


def _prep(df: pd.DataFrame, design: Design) -> pd.DataFrame:
    return df if UNIT in df.columns else design.prepare(df)


def _welch(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> dict:
    """Welch t-test of mean(b) - mean(a)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return {"estimate": float(b.mean() - a.mean()) if na and nb else np.nan, "lo": np.nan, "hi": np.nan,
                "df": np.nan, "statistic": np.nan, "p": np.nan}
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(va / na + vb / nb)
    est = b.mean() - a.mean()
    if se == 0:
        return {"estimate": est, "lo": est, "hi": est, "df": np.nan, "statistic": np.nan, "p": np.nan}
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t = est / se
    q = stats.t.ppf(0.5 + level / 2, df)
    return {"estimate": float(est), "lo": float(est - q * se), "hi": float(est + q * se), "df": float(df),
            "statistic": float(t), "p": float(2 * stats.t.sf(abs(t), df))}


def _one_sample(x: np.ndarray, level: float = 0.95) -> dict:
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return {"estimate": float(x.mean()) if n else np.nan, "lo": np.nan, "hi": np.nan, "df": np.nan,
                "statistic": np.nan, "p": np.nan}
    se = x.std(ddof=1) / np.sqrt(n)
    est = x.mean()
    t = est / se if se > 0 else np.nan
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return {"estimate": float(est), "lo": float(est - q * se), "hi": float(est + q * se), "df": float(n - 1),
            "statistic": float(t), "p": float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else np.nan}


def _two_levels(p: pd.DataFrame) -> list:
    levels = list(p[GROUP].cat.categories)
    if len(levels) != 2:
        raise ValueError(f"two-group test needs exactly 2 levels, found {levels}")
    return levels


def rate_data(df: pd.DataFrame, response: str, offset: str | None = None) -> pd.DataFrame:
    """Row rates; exposure is positive and finite for every nonmissing count."""
    if offset is None:
        return df
    y = pd.to_numeric(df[response], errors="coerce")
    exposure = pd.to_numeric(df[offset], errors="coerce")
    bad = y.notna() & (~np.isfinite(exposure) | (exposure <= 0))
    if bad.any():
        raise ValueError("exposure must be finite and positive for every nonmissing count")
    if (y.dropna() < 0).any():
        raise ValueError("counts for rate inference must be non-negative")
    return df.assign(**{response: y / exposure})


def effect_metadata(family="gaussian", transform=None, offset=None, estimand=None) -> dict:
    """Effect scale travels with results rather than being inferred by a view."""
    link = "log" if family in ("poisson", "nbinom1", "nbinom2", "lognormal") else "logit" if family in ("binomial", "beta") else "identity"
    effect = ("log rate ratio" if family in ("poisson", "nbinom1", "nbinom2") else
              "log odds ratio" if family == "binomial" else
              "log odds of mean proportion contrast" if family == "beta" else
              f"difference in unit means of {transform}(count/exposure)" if offset and transform else
              "difference in unit means of count/exposure" if offset else
              f"difference on {transform} scale" if transform else "difference")
    return {"family": family, "link": link, "transform": transform, "offset": offset,
            "estimand": estimand or effect}


def unit_level_test(df: pd.DataFrame, design: Design, response: str, transform=None, level: float = 0.95, offset: str | None = None) -> dict:
    """Summary-statistics test with the experimental unit as n.

    between-unit groups: Welch t on unit means (non-reference minus reference);
    within-unit groups: paired t on unit-level differences;
    no group: one-sample t of unit means against 0.
    Rows without a finite value (after ``transform``) are left out before the layout is determined.
    """
    p = usable_rows(rate_data(df, response, offset), design, response, transform)
    layout = design.group_layout(p)
    um = unit_means(p, design, response, transform)
    if layout == "none":
        res = _one_sample(um[response].values, level)
        res.update(method="unit-level one-sample t", n_units=int(len(um)))
        res.update(effect_metadata(transform=transform_name(transform), offset=offset))
        return res
    a, b = _two_levels(p)
    if layout == "between":
        res = _welch(um.loc[um[GROUP] == a, response].values, um.loc[um[GROUP] == b, response].values, level)
        res.update(method="unit-level Welch t", n_units=int(len(um)), contrast=f"{b} - {a}")
        res.update(effect_metadata(transform=transform_name(transform), offset=offset))
        return res
    wide = um.pivot_table(index=UNIT, columns=GROUP, values=response, observed=True).dropna()
    res = _one_sample((wide[b] - wide[a]).values, level)
    res.update(method="unit-level paired t", n_units=int(len(wide)), contrast=f"{b} - {a}")
    res.update(effect_metadata(transform=transform_name(transform), offset=offset))
    return res


def subunit_level_test(df: pd.DataFrame, design: Design, response: str, transform=None) -> dict:
    """Welch/one-sample t on subunit means, ignoring units (pseudoreplication at the unit level)."""
    p = _prep(df, design)
    if not design.subunit:
        raise ValueError("design has no subunit")
    p = p.assign(_y=transformed(p[response], transform).values).dropna(subset=["_y"])
    keys = [SUBUNIT] + ([GROUP] if design.group else [])
    sm = p.groupby(keys, observed=True)["_y"].mean().reset_index()
    if not design.group:
        res = _one_sample(sm["_y"].values)
    else:
        a, b = _two_levels(p)
        res = _welch(sm.loc[sm[GROUP] == a, "_y"].values, sm.loc[sm[GROUP] == b, "_y"].values)
    res.update(method="subunit-level t (ignores units)", n=int(len(sm)))
    res.update(effect_metadata(transform=transform_name(transform)))
    return res


def naive_row_test(df: pd.DataFrame, design: Design, response: str, transform=None) -> dict:
    """Welch/one-sample t treating every row as independent (pseudoreplication)."""
    p = _prep(df, design)
    p = p.assign(_y=transformed(p[response], transform).values).dropna(subset=["_y"])
    if not design.group:
        res = _one_sample(p["_y"].values)
    else:
        a, b = _two_levels(p)
        res = _welch(p.loc[p[GROUP] == a, "_y"].values, p.loc[p[GROUP] == b, "_y"].values)
    res.update(method="row-level t (ignores design)", n=int(len(p)))
    res.update(effect_metadata(transform=transform_name(transform)))
    return res


def _value_size(p: pd.DataFrame, response: str, transform=None) -> np.ndarray:
    """Size of each analysed value in units of its rounding error: the value itself and, after a transform, the effect
    of the rounding error of the original value (for the log about 1, whatever the value)."""
    size = np.abs(transformed(p[response], transform).to_numpy(float))
    if transform is not None:
        y, h = pd.to_numeric(p[response], errors="coerce").astype(float), 2.0 ** -20
        with np.errstate(all="ignore"):
            change = np.abs(np.asarray(transform(y * (1 + h)), float) - np.asarray(transform(y), float)) / h
        size = size + np.where(np.isfinite(change), change, 1.0)
    return size


def _compared_means(p: pd.DataFrame, design: Design, response: str, transform, layout: str) -> pd.DataFrame:
    """Unit means for the comparison of rearrangements, with the size of their rounding error (``_size``).

    Whole numbers (not transformed) are stored exactly, and a level common to both groups, or to both conditions of a
    unit, cancels in every rearrangement. It is subtracted first: the rounding error then follows the differences, not
    the level. For other values, differences of about 1e-14 of their size are below the precision of the numbers.
    """
    v = pd.to_numeric(p[response], errors="coerce").to_numpy(float)
    if transform is None and design.group and np.all(v == np.round(v)) and np.abs(v).max() <= 2.0 ** 53:
        if layout == "within":
            level = pd.Series(v).groupby(p[UNIT].astype(str).to_numpy()).transform("first").to_numpy()
        else:
            level = np.sort(v)[len(v) // 2]
        p = p.assign(**{response: v - level})
    um = unit_means(p, design, response, transform)
    keys = [UNIT] + ([GROUP] if design.group else [])  # same keys and order as the unit means
    um["_size"] = p.assign(_size=_value_size(p, response, transform)).groupby(keys, observed=True)["_size"].max().to_numpy()
    return um


def _as_extreme(C: np.ndarray, c: np.ndarray, y: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Whether ``|C y| >= |c y|`` for each row of ``C`` (integer coefficients of the units), ties included.

    ``|T| >= |t|`` is the same as ``(T - t)(T + t) >= 0``. In each factor the units with the same coefficient in both
    statistics cancel before anything is added, so that a large value of such a unit cannot hide a difference or a tie.
    A factor is zero when it is within the rounding error of the units that remain in it (``size``).
    """
    k = (8 + len(y)) * np.finfo(float).eps

    def sign(W):
        d = W @ y
        return np.where(np.abs(d) <= k * (np.abs(W) @ size), 0.0, np.sign(d))

    return sign(C - c) * sign(C + c) >= 0


def _no_permutation(reason: str, transform, offset, method: str, b, a, n: int) -> dict:
    warnings.warn(f"permutation test not possible: {reason}", stacklevel=3)
    out = {**effect_metadata(transform=transform_name(transform), offset=offset), "estimate": np.nan, "p": np.nan,
           "exact": False, "n_perm": 0, "min_p": np.nan, "method": method, "n_units": int(n)}
    return out if b is None else {**out, "contrast": f"{b} - {a}"}


def permutation_test(
    df: pd.DataFrame,
    design: Design,
    response: str,
    n_perm: int = 10000,
    transform=None,
    seed: int = 0,
    offset: str | None = None,
) -> dict:
    """Hierarchical permutation test: labels permuted (or signs flipped) at the unit level.

    Exact enumeration is used when the number of distinct rearrangements is
    at most ``n_perm``. The smallest attainable p-value is reported, since with
    few units it can exceed common significance levels. Rearrangements whose
    statistic equals the observed one up to rounding error count as equal, on
    any scale of measurement; the rounding error is that of the units compared.
    Without units to rearrange (no complete pair, or a group without values) p is
    missing, with a warning.
    """
    p = usable_rows(rate_data(df, response, offset), design, response, transform)
    layout = design.group_layout(p)
    um = unit_means(p, design, response, transform)
    cm = _compared_means(p, design, response, transform, layout) if len(p) else um
    rng = np.random.default_rng(seed)
    if layout == "between":
        a, b = _two_levels(p)
        y = um[response].values
        is_b = (um[GROUP] == b).values
        nb, n = int(is_b.sum()), len(y)
        if nb == 0 or nb == n:
            return _no_permutation(f"no values in group {str(b if nb == 0 else a)!r}", transform, offset,
                                   "unit-level permutation", b, a, n)
        obs = y[is_b].mean() - y[~is_b].mean()
        total = comb(n, nb)
        if total <= n_perm:
            idx = np.array(list(itertools.combinations(range(n), nb)))
            M = np.zeros((len(idx), n), bool)
            M[np.arange(len(idx))[:, None], idx] = True
            exact, nperm = True, total
        else:
            order = rng.random((n_perm, n)).argsort(axis=1)[:, :nb]
            M = np.zeros((n_perm, n), bool)
            M[np.arange(n_perm)[:, None], order] = True
            exact, nperm = False, n_perm
        # difference in means times nb * (n - nb): the coefficient of a unit is n - nb in group b and -nb in group a
        hits = np.sum(_as_extreme(n * M.astype(float) - nb, n * is_b.astype(float) - nb, cm[response].to_numpy(), cm["_size"].to_numpy()))
        pval = float(hits / total) if exact else float((1 + hits) / (n_perm + 1))
        return {**effect_metadata(transform=transform_name(transform), offset=offset), "estimate": float(obs), "p": pval, "exact": exact, "n_perm": int(nperm),
                "min_p": min_p_two_groups(nb, n - nb), "method": "unit-level permutation", "contrast": f"{b} - {a}",
                "n_units": int(n)}
    # one-sample or paired: sign flips of unit-level values
    if layout == "within":
        a, b = _two_levels(p)
        wide = um.pivot_table(index=UNIT, columns=GROUP, values=response, observed=True).dropna()
        x = (wide[b] - wide[a]).values
        cw = [cm.pivot_table(index=UNIT, columns=GROUP, values=k, observed=True).loc[wide.index] for k in (response, "_size")]
        xc, size = (cw[0][b] - cw[0][a]).to_numpy(), (cw[1][b] + cw[1][a]).to_numpy()
    else:
        a = b = None
        x = um[response].values
        xc, size = cm[response].to_numpy(), cm["_size"].to_numpy()
    n = len(x)
    if n == 0:
        return _no_permutation("no unit has values in both groups", transform, offset, "unit-level sign-flip", b, a, 0)
    obs = x.mean()
    total = 2 ** n
    if total <= n_perm:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
        pval = float(np.mean(_as_extreme(signs, np.ones(n), xc, size)))
        exact, nperm = True, total
    else:
        signs = rng.choice([-1, 1], size=(n_perm, n))
        pval = float((1 + np.sum(_as_extreme(signs, np.ones(n), xc, size))) / (n_perm + 1))
        exact, nperm = False, n_perm
    return {**effect_metadata(transform=transform_name(transform), offset=offset), "estimate": float(obs), "p": pval, "exact": exact, "n_perm": int(nperm), "min_p": float(min(1.0, 2.0 / total)),
            "method": "unit-level sign-flip", "n_units": int(n)}
