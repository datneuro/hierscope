"""Intensity normalisation and background subtraction in physical units."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import gaussian_filter


def sigma_voxels(sigma_um: float, voxel_um) -> tuple:
    """Convert an isotropic physical sigma to per-axis voxel sigmas."""
    return tuple(sigma_um / v if v > 0 else 0.0 for v in voxel_um)


def normalize(img: np.ndarray, mode: str = "bitdepth", bit_depth: int | None = None, pct=(1.0, 99.8)) -> np.ndarray:
    """Scale to float32 in [0, 1].

    ``bitdepth`` keeps intensities comparable across images (preferred when
    thresholds are shared); ``percentile`` and ``minmax`` are per image.
    Without ``bit_depth`` (from the file or the acquisition profile) it is
    guessed from the maximum intensity (8, 12 or 16 bit) with a warning: a dim
    12-bit image can then be scaled as 8 bit, which changes fixed thresholds
    and intensities compared between images (an Otsu threshold computed on the
    same image is unaffected by a constant scale factor). Set ``bit_depth`` in
    the acquisition profile when intensities are compared between images.
    """
    img = img.astype(np.float32)
    if mode == "bitdepth":
        if bit_depth is None:
            bit_depth = guess_bit_depth(img)
            warnings.warn(f"bit depth not given; guessed {bit_depth} bit from the maximum intensity. "
                          "Set bit_depth in the acquisition profile", stacklevel=2)
        return img / float(2 ** bit_depth - 1)
    if mode == "percentile":
        lo, hi = np.percentile(img, pct)
    elif mode == "minmax":
        lo, hi = float(img.min()), float(img.max())
    else:
        raise ValueError("mode must be bitdepth, percentile or minmax")
    if hi - lo < 1e-12:
        return np.zeros_like(img)
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def guess_bit_depth(img: np.ndarray) -> int:
    """8, 12 or 16 bit from the maximum intensity (a guess; prefer the file metadata)."""
    mx = float(np.max(img))
    return 8 if mx <= 255 else (12 if mx <= 4095 else 16)


def subtract_background(img: np.ndarray, sigma_um: float, voxel_um) -> np.ndarray:
    """Gaussian high-pass: subtract a smoothed copy (sigma in microns), clip at 0."""
    if sigma_um is None or sigma_um <= 0:
        return img.astype(np.float32)
    sig = sigma_voxels(sigma_um, voxel_um[-img.ndim:])
    bg = gaussian_filter(img.astype(np.float32), sigma=sig, mode="reflect")
    out = img.astype(np.float32) - bg
    out[out < 0] = 0
    return out


def smooth(img: np.ndarray, sigma_um: float, voxel_um) -> np.ndarray:
    if sigma_um is None or sigma_um <= 0:
        return img.astype(np.float32)
    return gaussian_filter(img.astype(np.float32), sigma=sigma_voxels(sigma_um, voxel_um[-img.ndim:]))
