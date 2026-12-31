"""Simulators with known ground truth.

* :func:`simulate_continuous` - object-level outcome nested in subunits and units.
* :func:`simulate_counts` - subunit-level counts (Poisson-lognormal) nested in units.
* :func:`random_mask` / :func:`simulate_points` - 3D point patterns in a tissue
  mask with unit-specific attraction (beta > 0) or repulsion (beta < 0) of
  events towards targets.
* :func:`synthetic_stack` - multichannel 3D image with known objects.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .spatial import fov_association, nn_distance, sample_in_mask


def _rng(rng) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def simulate_continuous(
    n_units_per_group: int = 5,
    n_subunits: int = 6,
    rows_mean: float = 10.0,
    icc_unit: float = 0.2,
    icc_subunit: float = 0.1,
    effect: float = 0.0,
    n_groups: int = 2,
    rng=None,
) -> pd.DataFrame:
    """Row-level outcome ``y`` with total variance 1 (effect in SD units).

    Rows per subunit ~ 1 + Poisson(rows_mean - 1).
    """
    rng = _rng(rng)
    su, ss = icc_unit, icc_subunit
    se = 1.0 - su - ss
    n_units = n_units_per_group * n_groups
    g_of_u = np.repeat(np.arange(n_groups), n_units_per_group)
    u_eff = rng.normal(0, np.sqrt(su), n_units)
    n_sub = n_units * n_subunits
    u_of_s = np.repeat(np.arange(n_units), n_subunits)
    s_eff = rng.normal(0, np.sqrt(ss), n_sub)
    rows = 1 + rng.poisson(max(rows_mean - 1, 0), n_sub)
    s_of_r = np.repeat(np.arange(n_sub), rows)
    u_of_r = u_of_s[s_of_r]
    g_of_r = g_of_u[u_of_r]
    y = effect * g_of_r + u_eff[u_of_r] + s_eff[s_of_r] + rng.normal(0, np.sqrt(se), len(s_of_r))
    return pd.DataFrame(
        {
            "group": np.array([chr(65 + k) for k in range(n_groups)])[g_of_r],
            "unit": [f"u{u}" for u in u_of_r],
            "subunit": [f"s{s % n_subunits}" for s in s_of_r],
            "y": y,
        }
    )


def simulate_counts(
    n_units_per_group: int = 5,
    n_subunits: int = 6,
    mu: float = 5.0,
    sd_unit: float = 0.4,
    sd_subunit: float = 0.4,
    log_rr: float = 0.0,
    rng=None,
) -> pd.DataFrame:
    """Counts per subunit: log rate = log(mu) + log_rr*group + u + s."""
    rng = _rng(rng)
    n_units = 2 * n_units_per_group
    g = np.repeat([0, 1], n_units_per_group)
    u = rng.normal(0, sd_unit, n_units)
    u_of_s = np.repeat(np.arange(n_units), n_subunits)
    s = rng.normal(0, sd_subunit, len(u_of_s))
    lam = np.exp(np.log(mu) + log_rr * g[u_of_s] + u[u_of_s] + s)
    return pd.DataFrame(
        {
            "group": np.where(g[u_of_s] == 0, "A", "B"),
            "unit": [f"u{k}" for k in u_of_s],
            "subunit": [f"s{k % n_subunits}" for k in range(len(u_of_s))],
            "count": rng.poisson(lam),
        }
    )


def random_mask(shape=(12, 80, 80), fill: float = 0.6, smooth_vox=(1.5, 6.0, 6.0), rng=None) -> np.ndarray:
    """Irregular 'tissue' mask: thresholded smoothed noise covering ``fill``."""
    rng = _rng(rng)
    field = gaussian_filter(rng.normal(size=shape), smooth_vox)
    return field > np.quantile(field, 1 - fill)


def simulate_points(
    mask: np.ndarray,
    voxel_um,
    n_targets: int,
    n_events: int,
    beta: float = 0.0,
    scale_um: float = 3.0,
    rng=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Targets uniform in ``mask``; events with intensity ~ exp(beta * exp(-d/scale)).

    ``d`` is the distance to the nearest target. ``beta = 0`` gives complete
    spatial randomness in the mask; ``beta > 0`` attraction, ``beta < 0``
    repulsion.
    """
    rng = _rng(rng)
    targets = sample_in_mask(mask, n_targets, voxel_um, rng)
    if n_events == 0:
        return np.empty((0, mask.ndim)), targets
    if beta == 0 or n_targets == 0:
        return sample_in_mask(mask, n_events, voxel_um, rng), targets
    out = []
    shift = max(beta, 0.0)
    need = n_events
    while need > 0:
        cand = sample_in_mask(mask, max(64, 4 * need), voxel_um, rng)
        g = np.exp(-nn_distance(cand, targets) / scale_um)
        keep = np.log(rng.random(len(cand))) < beta * g - shift
        acc = cand[keep][:need]
        out.append(acc)
        need -= len(acc)
    return np.vstack(out), targets


def simulate_spatial_study(
    n_units: int = 6,
    n_subunits: int = 4,
    events_mean: float = 15.0,
    targets_mean: float = 8.0,
    beta_mean: float = 0.0,
    beta_sd_unit: float = 0.0,
    beta_sd_subunit: float = 0.0,
    masks: Optional[list] = None,
    voxel_um=(1.0, 0.5, 0.5),
    scale_um: float = 3.0,
    n_sets: int = 99,
    n_null_points: int = 200,
    rng=None,
):
    """One-group spatial study. Returns (FOV table, list of d_obs, list of d_null).

    Each unit gets its own association strength ``beta_u ~ N(beta_mean,
    beta_sd_unit)``; each FOV adds ``N(0, beta_sd_subunit)``. With
    ``beta_mean = 0`` the population-level null (no association on average)
    holds even when individual units attract or repel.
    """
    rng = _rng(rng)
    if masks is None:
        masks = [random_mask(rng=rng) for _ in range(20)]
    recs, d_obs_all, d_null_all = [], [], []
    for u in range(n_units):
        b_u = rng.normal(beta_mean, beta_sd_unit)
        for s in range(n_subunits):
            mask = masks[rng.integers(len(masks))]
            b = b_u + rng.normal(0, beta_sd_subunit)
            n_t = max(1, rng.poisson(targets_mean))
            n_e = rng.poisson(events_mean)
            ev, tg = simulate_points(mask, voxel_um, n_t, n_e, beta=b, scale_um=scale_um, rng=rng)
            if n_e == 0:
                continue
            res = fov_association(ev, mask, voxel_um, targets_um=tg, n_sets=n_sets, seed=int(rng.integers(2**31)))
            # fixed-size null sample per FOV, as in common "random point" designs
            d_null = nn_distance(sample_in_mask(mask, n_null_points, voxel_um, rng), tg)
            d_obs = nn_distance(ev, tg)
            recs.append({"unit": f"u{u}", "subunit": f"s{s}", "beta": b, **res})
            d_obs_all.append(d_obs)
            d_null_all.append(d_null)
    return pd.DataFrame(recs), d_obs_all, d_null_all


def _ellipsoid(shape, center, radii_vox):
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return ((zz - center[0]) / radii_vox[0]) ** 2 + ((yy - center[1]) / radii_vox[1]) ** 2 + (
        (xx - center[2]) / radii_vox[2]
    ) ** 2 <= 1.0


def synthetic_stack(
    shape=(16, 96, 96),
    voxel_um=(1.0, 0.4, 0.4),
    n_nuclei: int = 12,
    n_objects: int = 4,
    n_decoys: int = 3,
    radius_um: float = 2.0,
    psf_sigma_um=(0.8, 0.25, 0.25),
    snr: float = 8.0,
    rng=None,
):
    """Synthetic three-channel 3D stack for testing multichannel object rules.

    Channels ``nuc`` (nuclear stain), ``m1`` and ``m2`` (two markers).
    Target objects are positive in all three channels; decoys are positive
    for one marker only and must not be counted by the rule
    ``m1 & m2 & nuc``. Returns (arr_czyx uint16, ground-truth dict).
    """
    rng = _rng(rng)
    v = np.asarray(voxel_um)
    rad = radius_um / v
    margin = np.ceil(rad).astype(int) + 1
    nuc = np.zeros(shape, bool)
    m1 = np.zeros(shape, bool)
    m2 = np.zeros(shape, bool)
    centers = []

    def place():
        for _ in range(1000):
            c = np.array([rng.integers(margin[i], shape[i] - margin[i]) for i in range(3)])
            if all(np.linalg.norm((c - o) * v) > 3.0 * radius_um for o in centers):
                centers.append(c)
                return c
        raise RuntimeError("could not place object; enlarge the volume")

    object_centers = []
    for _ in range(n_nuclei):
        nuc |= _ellipsoid(shape, place(), rad)
    for _ in range(n_objects):
        c = place()
        e = _ellipsoid(shape, c, rad)
        nuc |= e
        m1 |= e
        m2 |= e
        object_centers.append(c * v)
    for k in range(n_decoys):
        e = _ellipsoid(shape, place(), rad)
        (m1 if k % 2 == 0 else m2)[...] |= e
    sig = tuple(s / vv for s, vv in zip(psf_sigma_um, v))
    chans = []
    for m in (nuc, m1, m2):
        img = gaussian_filter(m.astype(np.float64), sig) * 1000.0
        img = rng.poisson(np.clip(img + 1000.0 / snr, 0, None)).astype(np.float64)
        img += rng.normal(0, 1000.0 / (2 * snr), shape)
        chans.append(np.clip(img, 0, 65535))
    arr = np.stack(chans).astype(np.uint16)
    return arr, {"n_objects": n_objects, "net_centers_um": np.array(object_centers), "channels": ["nuc", "m1", "m2"]}
