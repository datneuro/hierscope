"""Spatial association between object sets inside a 3D tissue mask.

For each field of view the package computes the mean distance from *events*
(e.g. protein aggregates or immune cells) to the nearest *target* (e.g. blood
vessels, plaques or Lewy bodies) and compares it with
the same statistic for random points drawn inside the tissue mask (the null
is conditional on the target positions and on tissue geometry). Options:

* distance: ``centroid`` (event centre to target centre) or ``surface``
  (event centre to the nearest target voxel, better for large, irregular
  targets);
* null: weighted by a reference image of the population that shares the
  density of events and targets (e.g. nuclear density), the two-radius
  displacement statistic D(R) (:func:`fov_shift_association`), which needs no
  density model and is the pipeline default without a reference channel, or
  uniform in the tissue mask (only for a homogeneous density);
* summary: per-FOV difference ``mean_obs - mean_null`` with a Monte Carlo
  p-value, and a cross-K / L-function curve with simulation envelopes.

Per-FOV statistics are meant to be combined across FOVs and units with the
design-aware models in :mod:`hierscope.stats`, not pooled event by event.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def sample_in_mask(
    mask: np.ndarray,
    n: int,
    voxel_um,
    rng: np.random.Generator,
    weights: Optional[np.ndarray] = None,
    jitter: bool = True,
) -> np.ndarray:
    """Random points (in microns) inside ``mask``; optional voxel weights."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise ValueError("empty mask")
    if weights is not None:
        w = weights.ravel()[idx].astype(np.float64)
        w = np.clip(np.nan_to_num(w, nan=0.0, posinf=0.0), 0, None)
        if not w.sum() > 0:
            raise ValueError("null weights are zero (or not finite) everywhere inside the mask; "
                             "the weighted null is undefined - use the uniform null or another weight channel")
        w = w / w.sum()
        pick = rng.choice(idx.size, size=n, replace=True, p=w)
    else:
        pick = rng.integers(0, idx.size, size=n)
    coords = np.column_stack(np.unravel_index(idx[pick], mask.shape)).astype(np.float64)
    if jitter:
        coords += rng.random(coords.shape) - 0.5
    return coords * np.asarray(voxel_um[-mask.ndim:], dtype=np.float64)


def nn_distance(points_um: np.ndarray, targets_um: np.ndarray) -> np.ndarray:
    if len(targets_um) == 0 or len(points_um) == 0:
        return np.full(len(points_um), np.nan)
    d, _ = cKDTree(targets_um).query(points_um, k=1)
    return d


def distance_map(target_mask: np.ndarray, voxel_um) -> np.ndarray:
    """Distance (microns) from every voxel to the nearest target voxel."""
    return distance_transform_edt(~target_mask.astype(bool), sampling=voxel_um[-target_mask.ndim:])


def lookup(dmap: np.ndarray, points_um: np.ndarray, voxel_um) -> np.ndarray:
    v = np.asarray(voxel_um[-dmap.ndim:], dtype=np.float64)
    ijk = np.rint(points_um / v).astype(int)
    for ax in range(dmap.ndim):
        ijk[:, ax] = np.clip(ijk[:, ax], 0, dmap.shape[ax] - 1)
    return dmap[tuple(ijk.T)]


def fov_association(
    events_um: np.ndarray,
    tissue: np.ndarray,
    voxel_um,
    targets_um: Optional[np.ndarray] = None,
    target_mask: Optional[np.ndarray] = None,
    distance: str = "centroid",
    n_sets: int = 199,
    weights: Optional[np.ndarray] = None,
    alternative: str = "two-sided",
    seed: Optional[int] = None,
    return_null: bool = False,
) -> dict:
    """Observed vs Monte Carlo null mean nearest-target distance in one FOV.

    ``n_sets`` random sets, each with as many points as there are events,
    give the null distribution of the mean distance. ``diff < 0`` means
    events are closer to targets than random points (attraction).
    """
    rng = np.random.default_rng(seed)
    events_um = np.asarray(events_um, dtype=np.float64).reshape(-1, tissue.ndim)
    n_e = len(events_um)
    if distance == "centroid":
        if targets_um is None or len(targets_um) == 0:
            return {"n_events": n_e, "n_targets": 0, "mean_obs": np.nan, "mean_null": np.nan,
                    "diff": np.nan, "z": np.nan, "p_mc": np.nan}
        tree = cKDTree(np.asarray(targets_um, dtype=np.float64))
        dist = lambda pts: tree.query(pts, k=1)[0]  # noqa: E731
        n_t = len(targets_um)
    elif distance == "surface":
        if target_mask is None or not target_mask.any():
            return {"n_events": n_e, "n_targets": 0, "mean_obs": np.nan, "mean_null": np.nan,
                    "diff": np.nan, "z": np.nan, "p_mc": np.nan}
        dmap = distance_map(target_mask, voxel_um)
        dist = lambda pts: lookup(dmap, pts, voxel_um)  # noqa: E731
        from skimage.measure import label

        n_t = int(label(target_mask).max())
    else:
        raise ValueError("distance must be 'centroid' or 'surface'")
    if n_e == 0:
        return {"n_events": 0, "n_targets": n_t, "mean_obs": np.nan, "mean_null": np.nan,
                "diff": np.nan, "z": np.nan, "p_mc": np.nan}
    d_obs = dist(events_um)
    null_pts = sample_in_mask(tissue, n_sets * n_e, voxel_um, rng, weights=weights)
    d_null = dist(null_pts)
    set_means = d_null.reshape(n_sets, n_e).mean(axis=1)
    mean_null = float(d_null.mean())
    mean_obs = float(d_obs.mean())
    diff = mean_obs - mean_null
    sd = float(set_means.std(ddof=1))
    if alternative == "two-sided":
        extreme = np.abs(set_means - mean_null) >= abs(diff) - 1e-12
    elif alternative == "less":
        extreme = set_means <= mean_obs + 1e-12
    elif alternative == "greater":
        extreme = set_means >= mean_obs - 1e-12
    else:
        raise ValueError("alternative must be two-sided, less or greater")
    out = {
        "n_events": n_e,
        "n_targets": n_t,
        "mean_obs": mean_obs,
        "mean_null": mean_null,
        "diff": diff,
        "z": diff / sd if sd > 0 else np.nan,
        "p_mc": float((1 + extreme.sum()) / (n_sets + 1)),
    }
    if return_null:
        out["d_obs"] = d_obs
        out["d_null"] = d_null
    return out


def l_function(k: np.ndarray, r: np.ndarray, ndim: int) -> np.ndarray:
    if ndim == 3:
        return np.cbrt(3.0 * k / (4.0 * np.pi))
    return np.sqrt(k / np.pi)


def cross_k(
    events_um: np.ndarray,
    targets_um: np.ndarray,
    tissue: np.ndarray,
    voxel_um,
    radii,
    n_sim: int = 99,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Cross-K function of events around targets with a mask-conditional null.

    Edge effects are handled by simulation: random event sets are drawn in the
    same tissue mask, so the null curve carries the same geometry as the data.
    Columns: r, K_obs, K_null, K_lo, K_hi (2.5/97.5% envelope), L_diff
    (L_obs - L_null). ``L_diff.sum()`` is an area-between-curves score in the
    spirit of spicyR's u statistic: a sum over the given radii, not an integral,
    so it depends on the radius grid and is comparable only between fields
    analysed with the same radii.
    """
    rng = np.random.default_rng(seed)
    radii = np.asarray(radii, dtype=np.float64)
    vol = float(tissue.sum() * np.prod(voxel_um[-tissue.ndim:]))
    events_um = np.asarray(events_um, dtype=np.float64)
    targets_um = np.asarray(targets_um, dtype=np.float64)
    n_e, n_t = len(events_um), len(targets_um)
    if n_e == 0 or n_t == 0:
        return pd.DataFrame({"r": radii, "K_obs": np.nan, "K_null": np.nan, "K_lo": np.nan, "K_hi": np.nan, "L_diff": np.nan})
    tree = cKDTree(targets_um)

    def k_of(pts):
        counts = np.array([tree.query_ball_point(pts, r, return_length=True).sum() for r in radii], dtype=np.float64)
        return vol * counts / (n_e * n_t)

    k_obs = k_of(events_um)
    sims = np.stack([k_of(sample_in_mask(tissue, n_e, voxel_um, rng)) for _ in range(n_sim)])
    k_null = sims.mean(axis=0)
    nd = tissue.ndim
    return pd.DataFrame(
        {
            "r": radii,
            "K_obs": k_obs,
            "K_null": k_null,
            "K_lo": np.percentile(sims, 2.5, axis=0),
            "K_hi": np.percentile(sims, 97.5, axis=0),
            "L_diff": l_function(k_obs, radii, nd) - l_function(k_null, radii, nd),
        }
    )


def pooled_event_test(d_obs_list, d_null_list) -> float:
    """Event-level pooled comparison (Mann-Whitney) of observed vs null distances.

    Provided only to reproduce a common practice in simulations; it treats
    every event as independent and is not recommended for inference.
    """
    from scipy.stats import mannwhitneyu

    a = np.concatenate([np.asarray(x) for x in d_obs_list])
    b = np.concatenate([np.asarray(x) for x in d_null_list])
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def shift_in_mask(points_um: np.ndarray, tissue: np.ndarray, voxel_um, radius: float, rng: np.random.Generator,
                  n_sets: int = 40) -> np.ndarray:
    """Displace every point uniformly within a ball of ``radius`` microns; a point that would leave the mask stays.

    The kernel is symmetric, so a density that is uniform within the mask is left unchanged for any mask shape.
    Returns ``n_sets`` stacked copies (``n_sets * len(points)`` rows).
    """
    v = np.asarray(voxel_um[-tissue.ndim:], dtype=np.float64)
    p = np.repeat(np.asarray(points_um, dtype=np.float64)[None], n_sets, 0).reshape(-1, tissue.ndim)
    d = rng.normal(size=p.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    c = p + d * radius * rng.random((len(p), 1)) ** (1.0 / tissue.ndim)
    ijk = np.rint(c / v).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(tissue.shape)), axis=1)
    ok[ok] = tissue[tuple(ijk[ok].T)].astype(bool)
    return np.where(ok[:, None], c, p)


def fov_shift_association(events_um: np.ndarray, tissue: np.ndarray, voxel_um, radius: float,
                          targets_um: Optional[np.ndarray] = None, target_mask: Optional[np.ndarray] = None,
                          distance: str = "centroid", n_sets: int = 40, seed: Optional[int] = None) -> dict:
    """Two-radius displacement statistic D(R) = Delta(R) - Delta(2R)/4 for one field.

    ``Delta(r)`` is the mean nearest-target distance of the events minus that of the events displaced within ``r``
    (:func:`shift_in_mask`). For a smooth density shared by events and targets, Delta(r) grows like r^2, and the
    combination removes this term (bias of order R^3 near the mask edge and R^4 inside). Simulations kept the
    false-positive rate near the nominal level for ``radius`` up to one eighth of the scale on which the density
    changes; larger radii, sharp density changes and empty regions inside the mask (nuclei, vessels) can bias it.
    Interactions on a scale comparable to ``radius`` are partly removed, so choose ``radius`` above the expected
    interaction distance. Analyse ``D`` per field at the level of the unit, like ``diff`` of :func:`fov_association`.
    """
    rng = np.random.default_rng(seed)
    events_um = np.asarray(events_um, dtype=np.float64).reshape(-1, tissue.ndim)
    if distance == "centroid":
        if targets_um is None or len(targets_um) == 0 or len(events_um) == 0:
            return {"n_events": len(events_um), "delta_R": np.nan, "delta_2R": np.nan, "D": np.nan}
        tree = cKDTree(np.asarray(targets_um, dtype=np.float64))
        dist = lambda pts: tree.query(pts, k=1)[0]  # noqa: E731
    elif distance == "surface":
        if target_mask is None or not target_mask.any() or len(events_um) == 0:
            return {"n_events": len(events_um), "delta_R": np.nan, "delta_2R": np.nan, "D": np.nan}
        dmap = distance_map(target_mask, voxel_um)
        dist = lambda pts: lookup(dmap, pts, voxel_um)  # noqa: E731
    else:
        raise ValueError("distance must be 'centroid' or 'surface'")
    d_obs = float(dist(events_um).mean())
    d1 = d_obs - float(dist(shift_in_mask(events_um, tissue, voxel_um, radius, rng, n_sets)).mean())
    d2 = d_obs - float(dist(shift_in_mask(events_um, tissue, voxel_um, 2 * radius, rng, n_sets)).mean())
    return {"n_events": len(events_um), "radius": float(radius), "delta_R": d1, "delta_2R": d2, "D": d1 - d2 / 4}


def density_scale(image: np.ndarray, tissue: np.ndarray, voxel_um, max_lag_um: float = 40.0) -> float:
    """Heuristic length scale (microns) of a density image within the mask, for a warning only.

    ``image`` is a reference channel (targets, nuclei or a neuronal marker), smoothed by the caller if it is a point
    map. The scale is half the lag at which the lateral autocorrelation of the log image falls to 1/e (for a log
    density smoothed with a Gaussian of SD L this lag is 2L). :func:`fov_shift_association` should use a radius of at
    most a eighth of it. Returns ``nan`` if the autocorrelation stays above 1/e up to ``max_lag_um``.
    """
    v = np.asarray(voxel_um[-tissue.ndim:], dtype=np.float64)
    x = np.log(np.clip(image.astype(np.float64), np.finfo(float).tiny, None))
    m = tissue.astype(bool)
    x = np.where(m, x - x[m].mean(), 0.0)
    var = (x[m] ** 2).mean()
    if not var > 0:
        return float("nan")
    ax = tissue.ndim - 1
    for k in range(1, int(max_lag_um / v[ax]) + 1):
        a = np.take(x, range(0, x.shape[ax] - k), axis=ax); b = np.take(x, range(k, x.shape[ax]), axis=ax)
        ma = np.take(m, range(0, x.shape[ax] - k), axis=ax) & np.take(m, range(k, x.shape[ax]), axis=ax)
        if ma.sum() < 10:
            break
        if (a[ma] * b[ma]).mean() / var < np.exp(-1):
            return float(k * v[ax] / 2)
    return float("nan")
