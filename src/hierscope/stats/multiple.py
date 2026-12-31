"""Multiple-testing adjustment across regions, markers or outcomes, after unit-level inference."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

from ..design import Design

METHODS = ("holm", "bonferroni", "fdr_bh")


def adjust_pvalues(p, method: str = "holm") -> np.ndarray:
    """Holm, Bonferroni or Benjamini-Hochberg adjusted p-values (NaN entries are kept and ignored)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    order = np.argsort(q)
    ranked = q[order]
    if method == "bonferroni":
        adj = np.minimum(1.0, ranked * m)
    elif method == "holm":
        adj = np.minimum(1.0, np.maximum.accumulate(ranked * (m - np.arange(m))))
    else:  # Benjamini-Hochberg
        adj = np.minimum(1.0, np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1])
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def compare_by(
    df: pd.DataFrame,
    design: Design,
    response: str,
    by: str,
    test: Optional[Callable] = None,
    method: str = "holm",
    **kwargs,
) -> pd.DataFrame:
    """Run one unit-level test per stratum (e.g. brain region) and adjust the p-values across strata.

    ``test`` is any function with the signature of :func:`~hierscope.stats.unit_level_test`
    (the default) or :func:`~hierscope.stats.permutation_test`; extra keyword arguments
    are passed to it. Returns one row per stratum with ``p`` and ``p_adj``.
    """
    from .engines import unit_level_test

    test = test or unit_level_test
    rows = []
    for level, g in df.groupby(by, observed=True, sort=True):
        r = test(g, design, response, **kwargs)
        rows.append({by: level, **{k: v for k, v in r.items() if np.isscalar(v) or v is None}})
    t = pd.DataFrame(rows)
    t["p_adj"] = adjust_pvalues(t["p"], method)
    t["adjust"] = method
    return t
