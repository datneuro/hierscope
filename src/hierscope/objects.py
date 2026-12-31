"""Objects defined by Boolean rules over channel masks, and their measurements.

Examples: ``"iba1 & tdtomato"`` (reporter-positive microglia),
``"psyn & map2"`` (alpha-synuclein inside neurons), ``"gfap & ~s100b"``,
or ``"cith3 & mpo & dna"`` (neutrophil extracellular traps). Any rule with
``&`` (and), ``|`` (or), ``~`` (not) and parentheses is allowed.
"""

from __future__ import annotations

import ast
from typing import Mapping, Optional

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure, morphology


class RuleError(ValueError):
    pass


def _eval_node(node, masks: Mapping[str, np.ndarray]):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, masks)
    if isinstance(node, ast.Name):
        if node.id not in masks:
            raise RuleError(f"unknown mask {node.id!r}; available: {sorted(masks)}")
        return masks[node.id].astype(bool)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
        a, b = _eval_node(node.left, masks), _eval_node(node.right, masks)
        return a & b if isinstance(node.op, ast.BitAnd) else a | b
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return ~_eval_node(node.operand, masks)
    raise RuleError("rules may only use mask names, &, |, ~ and parentheses")


def evaluate_rule(rule: str, masks: Mapping[str, np.ndarray]) -> np.ndarray:
    """Evaluate a Boolean rule such as ``"a & b & ~c"`` safely (no eval)."""
    try:
        tree = ast.parse(rule, mode="eval")
    except SyntaxError as exc:
        raise RuleError(f"cannot parse rule {rule!r}") from exc
    return _eval_node(tree, masks)


def rule_names(rule: str) -> list:
    return sorted({n.id for n in ast.walk(ast.parse(rule, mode="eval")) if isinstance(n, ast.Name)})


def dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    return ndi.binary_dilation(mask, iterations=iterations) if iterations > 0 else mask


def physical_footprint(radius_um: float, voxel_um) -> np.ndarray:
    """Ellipsoidal footprint whose radius is ``radius_um`` along every axis in microns.

    With anisotropic voxels (z-step larger than the pixel size) the footprint
    has fewer voxels along z than in-plane; an axis whose voxel is larger than
    the radius gets a half-width of zero (closing within planes only).
    """
    v = np.asarray(voxel_um, dtype=float)
    half = np.floor(radius_um / v + 1e-9).astype(int)
    grids = np.ogrid[tuple(slice(-h, h + 1) for h in half)]
    d2 = sum((g * vi / radius_um) ** 2 for g, vi in zip(grids, v))
    return d2 <= 1.0 + 1e-9


def min_voxels(min_volume_um3: float, voxel_volume_um3: float) -> int:
    """Smallest number of voxels whose volume is at least ``min_volume_um3``."""
    return max(1, int(np.ceil(min_volume_um3 / voxel_volume_um3 - 1e-9)))


def remove_small(mask: np.ndarray, n_voxels: int) -> np.ndarray:
    """Remove connected objects with fewer than ``n_voxels`` voxels.

    scikit-image 0.26 replaced ``min_size`` (removes objects smaller than the
    value) by ``max_size`` (removes objects smaller than or equal to it); this
    wrapper gives the same result with both versions.
    """
    n = int(n_voxels)
    if n <= 1:
        return mask.astype(bool)
    try:
        return morphology.remove_small_objects(mask, max_size=n - 1)
    except TypeError:  # scikit-image < 0.26
        return morphology.remove_small_objects(mask, min_size=n)


def binary_close(mask: np.ndarray, footprint: np.ndarray) -> np.ndarray:
    """Binary closing (``binary_closing`` is deprecated in scikit-image 0.26)."""
    if hasattr(morphology, "binary_closing"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return morphology.binary_closing(mask, footprint)
    return morphology.closing(mask.astype(bool), footprint).astype(bool)


MORPHOLOGY_MODES = ("physical", "voxel")


def build_objects(
    rule: str,
    masks: Mapping[str, np.ndarray],
    voxel_um,
    tolerance_vox: int = 0,
    tolerance_masks: Optional[list] = None,
    min_volume_um3: float = 0.0,
    closing_radius_um: float = 0.0,
    within: Optional[np.ndarray] = None,
    morphology_mode: str = "physical",
) -> np.ndarray:
    """Label image of objects satisfying ``rule``.

    ``tolerance_vox`` dilates the masks named in ``tolerance_masks`` (default:
    all masks in the rule) before combining, allowing for sub-voxel channel
    shifts. Objects smaller than ``min_volume_um3`` are removed; an optional
    closing (radius in microns) bridges fragments.

    Pieces are measured against ``min_volume_um3`` as sets of voxels that share
    a face; the remaining voxels are then numbered so that pieces touching at a
    face, an edge or a corner are one object.

    ``morphology_mode="physical"`` (default) uses an ellipsoidal closing
    footprint with the given radius in microns along each axis, removes objects
    whose volume is below ``min_volume_um3`` (voxel count rounded up),
    restricts the result to ``within`` again after the closing and then applies
    the size filter once more, because cutting at the mask can leave small new
    components. ``morphology_mode="voxel"`` reproduces pipelines such as the
    original NET pipeline: a ball of ``int(radius / mean voxel size)`` voxels
    (rounded down), the voxel count rounded down, the size filter before the
    closing only, and no restriction after the closing.
    """
    if morphology_mode not in MORPHOLOGY_MODES:
        raise ValueError(f"morphology_mode must be one of {MORPHOLOGY_MODES}")
    names = rule_names(rule)
    tol = set(tolerance_masks if tolerance_masks is not None else names)
    use = {k: (dilate(v, tolerance_vox) if k in tol else v) for k, v in masks.items() if k in names}
    m = evaluate_rule(rule, use)
    if within is not None:
        m &= within
    vox_um = tuple(float(v) for v in voxel_um[-m.ndim:])
    vox = float(np.prod(vox_um))
    if min_volume_um3 > 0:
        n_min = min_voxels(min_volume_um3, vox) if morphology_mode == "physical" else max(1, int(min_volume_um3 / vox))
        m = remove_small(m, n_min)
    if closing_radius_um > 0:
        if morphology_mode == "physical":
            fp = physical_footprint(closing_radius_um, vox_um)
        else:
            r = max(1, int(closing_radius_um / float(np.mean(vox_um))))
            fp = morphology.ball(r) if m.ndim == 3 else morphology.disk(r)
        m = binary_close(m, fp)
        if morphology_mode == "physical":
            if within is not None:
                m &= within
            if min_volume_um3 > 0:
                m = remove_small(m, n_min)
    return measure.label(m).astype(np.int32)


def measure_objects(
    labels: np.ndarray,
    voxel_um,
    intensities: Optional[Mapping[str, np.ndarray]] = None,
    overlap_masks: Optional[Mapping[str, np.ndarray]] = None,
    solidity: bool = True,
) -> pd.DataFrame:
    """One row per object: volume (um^3), centroid (um), z-span, solidity, intensities.

    In an image of one plane the solidity is that of the outline in the plane; in a stack an object that is flat
    along one axis has no 3D hull and its solidity is NaN.
    """
    voxel_um = tuple(float(v) for v in voxel_um[-labels.ndim:])
    vox = float(np.prod(voxel_um))
    cols = ["label", "volume_um3", "cz_um", "cy_um", "cx_um", "n_zplanes", "solidity"]
    if labels.max() == 0:
        extra = [f"mean_{k}" for k in (intensities or {})] + [f"overlap_{k}" for k in (overlap_masks or {})]
        return pd.DataFrame(columns=cols + extra)
    props = measure.regionprops(labels)
    plane = None
    if solidity and labels.ndim == 3 and labels.shape[0] == 1:
        plane = {p.label: p for p in measure.regionprops(labels[0])}
    recs = []
    for p in props:
        coords = p.coords
        rec = {
            "label": p.label,
            "volume_um3": p.area * vox,
        }
        cen = np.asarray(p.centroid) * np.asarray(voxel_um)
        if labels.ndim == 3:
            rec.update(cz_um=cen[0], cy_um=cen[1], cx_um=cen[2], n_zplanes=int(np.unique(coords[:, 0]).size))
        else:
            rec.update(cz_um=0.0, cy_um=cen[0], cx_um=cen[1], n_zplanes=1)
        rec["solidity"] = np.nan
        if solidity:
            q = plane[p.label] if plane else p
            if min(q.image.shape) > 1:  # flat objects have no hull
                try:
                    rec["solidity"] = float(q.solidity)
                except Exception:  # tiny objects whose voxels lie in one oblique plane
                    pass
                if not np.isfinite(rec["solidity"]):
                    rec["solidity"] = np.nan
        idx = tuple(coords.T)
        for k, img in (intensities or {}).items():
            rec[f"mean_{k}"] = float(img[idx].mean())
        for k, msk in (overlap_masks or {}).items():
            rec[f"overlap_{k}"] = float(msk[idx].mean())
        recs.append(rec)
    return pd.DataFrame(recs)


def object_positivity(
    labels: np.ndarray, marker_mask: np.ndarray, min_voxels: int = 1, min_fraction: float = 0.0
) -> pd.DataFrame:
    """Per-object marker positivity from overlap (object-based colocalisation)."""
    lab = labels.ravel()
    mk = marker_mask.ravel().astype(bool)
    n = np.bincount(lab, minlength=labels.max() + 1)
    ov = np.bincount(lab[mk], minlength=labels.max() + 1)
    ids = np.arange(1, labels.max() + 1)
    ids = ids[n[ids] > 0]
    frac = ov[ids] / n[ids]
    pos = (ov[ids] >= min_voxels) & (frac >= min_fraction)
    return pd.DataFrame({"label": ids, "overlap_voxels": ov[ids], "overlap_fraction": frac, "positive": pos})
