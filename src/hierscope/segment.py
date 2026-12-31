"""Thresholds, tissue masks and optional Cellpose segmentation."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from skimage import filters, morphology

from .preprocess import smooth

METHODS = ("otsu", "li", "triangle", "yen", "mean_sd", "percentile", "fixed")


def threshold(
    img: np.ndarray,
    method: str = "otsu",
    mask: Optional[np.ndarray] = None,
    factor: float = 1.0,
    k: float = 2.0,
    q: float = 99.0,
    value: Optional[float] = None,
) -> float:
    """Return a scalar threshold computed inside ``mask``.

    ``factor`` multiplies the automatic value (e.g. 0.7 for a more permissive
    Otsu). ``fixed`` uses ``value`` directly, which
    is how a threshold calibrated on control images is applied to all images.
    """
    vals = img[mask] if mask is not None else img.ravel()
    vals = vals[np.isfinite(vals)]
    if method == "fixed":
        if value is None:
            raise ValueError("method 'fixed' needs value=")
        return float(value)
    if vals.size == 0 or np.ptp(vals) == 0:
        return float("inf")
    if method == "otsu":
        t = filters.threshold_otsu(vals)
    elif method == "li":
        t = filters.threshold_li(vals)
    elif method == "triangle":
        t = filters.threshold_triangle(vals)
    elif method == "yen":
        t = filters.threshold_yen(vals)
    elif method == "mean_sd":
        t = vals.mean() + k * vals.std()
    elif method == "percentile":
        t = np.percentile(vals, q)
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    return float(t) * factor


def calibrate_threshold(images: Iterable[np.ndarray], masks: Optional[Iterable[np.ndarray]] = None, q: float = 99.0) -> float:
    """Global threshold = q-th percentile of pooled control-image intensities.

    Use with ``threshold(method="fixed", value=...)`` so every image is cut at
    the same level, avoiding batch effects of per-image automatic thresholds.
    """
    pooled = []
    masks = list(masks) if masks is not None else None
    for i, im in enumerate(images):
        pooled.append(im[masks[i]] if masks is not None else im.ravel())
    return float(np.percentile(np.concatenate(pooled), q))


def tissue_mask(
    img: np.ndarray,
    voxel_um,
    method: str = "triangle",
    smooth_um: float = 2.0,
    min_object_um3: float = 50.0,
    fill_holes: bool = True,
) -> np.ndarray:
    """Foreground (tissue) mask from a nuclear or autofluorescence channel.

    Objects below ``min_object_um3`` are removed (voxel count rounded up).
    ``fill_holes`` fills holes plane by plane (2D, in each z-slice), so that
    holes that open towards the top or bottom of a thin stack are also filled;
    a 3D fill would leave them open. Set ``fill_holes=False`` when lumina or
    vessels must stay outside the tissue mask.
    """
    from .objects import min_voxels, remove_small

    s = smooth(img, smooth_um, voxel_um)
    m = s > threshold(s, method)
    vox = float(np.prod(voxel_um[-img.ndim:]))
    m = remove_small(m, min_voxels(min_object_um3, vox) if min_object_um3 > 0 else 1)
    if fill_holes:
        from scipy.ndimage import binary_fill_holes

        m = binary_fill_holes(m) if m.ndim == 2 else np.stack([binary_fill_holes(p) for p in m])
    return m


def _cellpose_version() -> str:
    try:
        return version("cellpose")
    except PackageNotFoundError:
        return "unknown"


def segment_cellpose(
    img: np.ndarray,
    voxel_um,
    diameter_um: Optional[float] = 15.0,
    do_3d: bool = False,
    stitch_threshold: float = 0.25,
    gpu: bool = False,
    model_type: Optional[str] = None,
    pretrained_model: Optional[str] = None,
    info: Optional[dict] = None,
    **eval_kwargs,
) -> np.ndarray:
    """Instance segmentation with Cellpose (optional dependency).

    ``diameter_um=None`` lets the model choose the object size (Cellpose-SAM
    default). Further keyword arguments (e.g. ``flow_threshold``,
    ``cellprob_threshold``) are passed to ``CellposeModel.eval``.

    ``pretrained_model`` names the model weights (e.g. ``"cpsam_v2"``) or gives the path of a model. Name it for
    results that can be reproduced: without it the default of the installed Cellpose is used, and that default
    changed (``cpsam`` up to 4.1, ``cpsam_v2`` from 4.2). Cellpose replaces a name that it does not know by its
    default; this is an error here. ``info``, a dict, receives the Cellpose version and the model that was loaded.
    """
    try:
        from cellpose import models
    except ImportError as exc:  # pragma: no cover - optional
        raise ImportError("Cellpose is optional: pip install hierscope[cellpose]") from exc
    kwargs = {"gpu": gpu}
    if model_type:
        kwargs["model_type"] = model_type
    if pretrained_model:
        kwargs["pretrained_model"] = pretrained_model
    model = models.CellposeModel(**kwargs)
    loaded = Path(str(getattr(model, "pretrained_model", "unknown"))).name
    if pretrained_model and loaded != Path(str(pretrained_model)).name:
        raise ValueError(f"Cellpose {_cellpose_version()} does not know the model {pretrained_model!r} and loaded "
                         f"{loaded!r} instead; install the Cellpose version that provides it, or name another model")
    if info is not None:
        info.update(cellpose_version=_cellpose_version(), model=loaded)
    diam_px = None if diameter_um is None else diameter_um / float(voxel_um[-1])
    ev = {"diameter": diam_px, "do_3D": do_3d, **eval_kwargs}
    if img.ndim == 3:
        ev["z_axis"] = 0
        if not do_3d:
            ev["stitch_threshold"] = stitch_threshold
        if do_3d:
            ev["anisotropy"] = float(voxel_um[0]) / float(voxel_um[-1])
    out = model.eval(img, **ev)
    masks = out[0]
    return np.zeros(img.shape, np.uint32) if masks is None else masks.astype(np.uint32)
