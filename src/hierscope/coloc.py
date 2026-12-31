"""Intensity colocalisation within a tissue mask (2D or 3D).

* Pearson correlation coefficient (PCC);
* Manders' coefficients M1/M2 (Manders et al. 1993), with thresholds;
* block-scrambling randomisation test of PCC (Costes et al. 2004), with
  **3D blocks** sized in microns so the null preserves local autocorrelation
  along z as well as in-plane.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from .segment import threshold


def pearson(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    av = a[mask] if mask is not None else a.ravel()
    bv = b[mask] if mask is not None else b.ravel()
    av = av.astype(np.float64)
    bv = bv.astype(np.float64)
    if av.size < 3 or av.std() == 0 or bv.std() == 0:
        return float("nan")
    return float(np.corrcoef(av, bv)[0, 1])


def manders(
    a: np.ndarray,
    b: np.ndarray,
    mask: Optional[np.ndarray] = None,
    thr_a: Optional[float] = None,
    thr_b: Optional[float] = None,
    method: str = "otsu",
    thresholded_denominator: bool = False,
) -> tuple[float, float]:
    """Manders M1 (fraction of A in B-positive voxels) and M2.

    Thresholds default to ``method`` computed inside the mask. With
    ``thresholded_denominator`` the denominators only count above-threshold
    voxels of the own channel (the "tM1/tM2" variant).
    """
    av = (a[mask] if mask is not None else a.ravel()).astype(np.float64)
    bv = (b[mask] if mask is not None else b.ravel()).astype(np.float64)
    ta = threshold(av, method) if thr_a is None else thr_a
    tb = threshold(bv, method) if thr_b is None else thr_b
    a_pos, b_pos = av > ta, bv > tb
    den_a = av[a_pos].sum() if thresholded_denominator else av.sum()
    den_b = bv[b_pos].sum() if thresholded_denominator else bv.sum()
    num_a = av[b_pos & a_pos].sum() if thresholded_denominator else av[b_pos].sum()
    num_b = bv[a_pos & b_pos].sum() if thresholded_denominator else bv[a_pos].sum()
    m1 = float(num_a / den_a) if den_a > 0 else float("nan")
    m2 = float(num_b / den_b) if den_b > 0 else float("nan")
    return m1, m2


def effective_block(shape: tuple, block: tuple) -> tuple:
    """Block size that fits ``shape``: an axis shorter than the block keeps one block of its full length."""
    block = tuple(int(max(1, b)) for b in block[-len(shape):])
    return tuple(min(b, s) for b, s in zip(block, shape))


def block_shuffle(arr: np.ndarray, block: tuple, rng: np.random.Generator) -> np.ndarray:
    """Randomly permute non-overlapping blocks (2D or 3D). Edge remainders stay in place.

    An axis shorter than the block keeps a single block of its full length, so
    the blocks stay 3D (their extent along that axis is reduced) rather than
    falling back to voxel-wise shuffling; use :func:`effective_block` to report
    the block size used.
    """
    block = effective_block(arr.shape, block)
    nb = tuple(s // b for s, b in zip(arr.shape, block))
    core = tuple(slice(0, n * b) for n, b in zip(nb, block))
    c = arr[core]
    if arr.ndim == 3:
        (nz, ny, nx), (bz, by, bx) = nb, block
        blocks = c.reshape(nz, bz, ny, by, nx, bx).transpose(0, 2, 4, 1, 3, 5).reshape(-1, bz, by, bx)
        blocks = blocks[rng.permutation(len(blocks))]
        c2 = blocks.reshape(nz, ny, nx, bz, by, bx).transpose(0, 3, 1, 4, 2, 5).reshape(c.shape)
    elif arr.ndim == 2:
        (ny, nx), (by, bx) = nb, block
        blocks = c.reshape(ny, by, nx, bx).transpose(0, 2, 1, 3).reshape(-1, by, bx)
        blocks = blocks[rng.permutation(len(blocks))]
        c2 = blocks.reshape(ny, nx, by, bx).transpose(0, 2, 1, 3).reshape(c.shape)
    else:
        raise ValueError("block_shuffle supports 2D and 3D arrays")
    out = arr.copy()
    out[core] = c2
    return out


def block_size_voxels(block_um, voxel_um) -> tuple:
    return tuple(max(1, int(round(b / v))) for b, v in zip(block_um, voxel_um))


def costes_test(
    a: np.ndarray,
    b: np.ndarray,
    mask: np.ndarray,
    voxel_um,
    block_um=(2.0, 3.0, 3.0),
    n_perm: int = 200,
    seed: Optional[int] = 0,
    min_blocks: int = 20,
) -> dict:
    """Block-scrambling randomisation test for PCC within ``mask``.

    Channel B is scrambled in blocks of ``block_um`` (z, y, x), roughly the
    point-spread-function size, so spatial autocorrelation is kept. Returns
    the observed PCC, the mean null PCC and a one-sided p-value
    ``(1 + #{null >= obs}) / (n_perm + 1)``, together with the block size used
    (voxels; reduced along axes shorter than the block) and the number of
    blocks. With fewer than ``min_blocks`` blocks no null distribution is
    formed and the p-value is missing, with the reason in ``null_note``.
    """
    rng = np.random.default_rng(seed)
    r_obs = pearson(a, b, mask)
    empty = {"pcc": r_obs, "pcc_null_mean": float("nan"), "p_costes": float("nan"), "n_perm": 0,
             "block_vox": "", "n_blocks": 0, "null_note": ""}
    if not np.isfinite(r_obs) or mask.sum() < 100:
        return {**empty, "null_note": "PCC not defined or fewer than 100 mask voxels"}
    idx = np.where(mask)
    bbox = tuple(slice(i.min(), i.max() + 1) for i in idx)
    ac, bc, mc = a[bbox], b[bbox], mask[bbox]
    blk_req = block_size_voxels(block_um[-a.ndim:], voxel_um[-a.ndim:])
    blk = effective_block(bc.shape, blk_req)
    n_blocks = int(np.prod([s // k for s, k in zip(bc.shape, blk)]))
    note = ""
    if blk != tuple(blk_req):
        note = f"block reduced from {tuple(blk_req)} to {blk} voxels to fit the tissue bounding box {bc.shape}"
        warnings.warn(note, stacklevel=2)
    if n_blocks < min_blocks:
        msg = f"only {n_blocks} blocks of {blk} voxels in the tissue bounding box; no Costes null"
        return {**empty, "block_vox": "x".join(map(str, blk)), "n_blocks": n_blocks, "null_note": msg}
    av = ac[mc].astype(np.float64)
    null = np.empty(n_perm)
    for i in range(n_perm):
        bs = block_shuffle(bc, blk, rng)[mc].astype(np.float64)
        null[i] = np.corrcoef(av, bs)[0, 1] if bs.std() > 0 else np.nan
    null = null[np.isfinite(null)]
    if len(null) == 0:  # e.g. constant channel B after scrambling in every permutation
        return {**empty, "block_vox": "x".join(map(str, blk)), "n_blocks": n_blocks,
                "null_note": "no finite null correlation; no p-value"}
    p = (1 + np.sum(null >= r_obs)) / (len(null) + 1)
    return {"pcc": r_obs, "pcc_null_mean": float(null.mean()), "p_costes": float(p), "n_perm": int(len(null)),
            "block_vox": "x".join(map(str, blk)), "n_blocks": n_blocks, "null_note": note}


def coloc_metrics(a, b, mask, voxel_um, n_perm: int = 200, block_um=(2.0, 3.0, 3.0), method="otsu", seed=0,
                  thresholded_denominator: bool = False) -> dict:
    """PCC, Manders M1/M2 and the Costes p-value for one field of view.

    ``thresholded_denominator`` is passed to :func:`manders` (denominators over
    above-threshold voxels only instead of the whole channel within the mask).
    """
    m1, m2 = manders(a, b, mask, method=method, thresholded_denominator=thresholded_denominator)
    out = {"m1": m1, "m2": m2}
    if n_perm > 0:
        out.update(costes_test(a, b, mask, voxel_um, block_um=block_um, n_perm=n_perm, seed=seed))
    else:
        out["pcc"] = pearson(a, b, mask)
    return out
