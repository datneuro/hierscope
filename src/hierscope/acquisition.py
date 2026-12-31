"""Acquisition profiles and channel/z-order checks.

Some readers return frame-sequential confocal stacks with channel and z
planes interleaved in the wrong order. Whether this happens depends on how the
microscope was set up (sequential mode "between frames" vs "between stacks",
number of channels, reader version), so it cannot be fixed once for all files.

A profile stores the decision per microscope/configuration. Two helpers
support the user:

* :func:`suggest_sequential_mode` compares z-continuity of the raw and the
  re-ordered interpretation (adjacent planes of a correctly ordered channel
  are strongly correlated; mis-ordered planes jump between channels);
* :func:`verification_figure` renders both interpretations side by side so
  the user confirms visually before batch processing.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

SEQUENTIAL_MODES = ("none", "frame", "auto")


@dataclass
class AcquisitionProfile:
    """Microscope/configuration-specific reading rules."""

    name: str = "default"
    channels: list = field(default_factory=list)  # names in acquisition order
    sequential_mode: str = "none"  # none | frame | auto
    voxel_size_um: Optional[tuple] = None  # (z, y, x); None -> read from metadata
    bit_depth: Optional[int] = None
    notes: str = ""

    def __post_init__(self):
        if self.sequential_mode not in SEQUENTIAL_MODES:
            raise ValueError(f"sequential_mode must be one of {SEQUENTIAL_MODES}")
        if self.voxel_size_um is not None:
            self.voxel_size_um = tuple(float(v) for v in self.voxel_size_um)

    def channel_index(self, name: str) -> int:
        try:
            return self.channels.index(name)
        except ValueError as exc:
            raise KeyError(f"channel {name!r} not in profile {self.channels}") from exc

    def save(self, path) -> None:
        d = self.__dict__.copy()
        if d["voxel_size_um"] is not None:
            d["voxel_size_um"] = list(d["voxel_size_um"])
        Path(path).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "AcquisitionProfile":
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, d: dict) -> "AcquisitionProfile":
        return cls(**d)


def reorder_frame_sequential(arr_czyx: np.ndarray) -> np.ndarray:
    """Re-interpret a (C, Z, Y, X) array whose planes are stored z-major.

    The reader filled planes in channel-major order (c0z0, c0z1, ...), while
    the microscope wrote them frame-sequentially (z0c0, z0c1, ...). Plane
    ``p = c_lin * Z + z_lin`` therefore belongs to channel ``p % C`` and
    z-slice ``p // C``.
    """
    if arr_czyx.ndim != 4:
        raise ValueError("expected a (C, Z, Y, X) array")
    c, z, y, x = arr_czyx.shape
    flat = arr_czyx.reshape(c * z, y, x)
    return flat.reshape(z, c, y, x).transpose(1, 0, 2, 3).copy()


def scramble_frame_sequential(arr_czyx: np.ndarray) -> np.ndarray:
    """Inverse of :func:`reorder_frame_sequential` (used for tests and demos)."""
    c, z, y, x = arr_czyx.shape
    flat = arr_czyx.transpose(1, 0, 2, 3).reshape(c * z, y, x)
    return flat.reshape(c, z, y, x).copy()


def apply_profile(arr_czyx: np.ndarray, profile: AcquisitionProfile, info: Optional[dict] = None) -> np.ndarray:
    """Apply the sequential mode of ``profile``.

    With ``sequential_mode="auto"`` the order is chosen from the z-continuity
    scores (:func:`suggest_sequential_mode`). When the decision is uncertain
    (scores within the margin, or not computable) the array is kept as read
    and a warning asks for an explicit mode after checking
    :func:`verification_figure`. ``info``, if given, receives the mode used,
    the scores and whether the decision was uncertain.
    """
    mode = profile.sequential_mode
    rec = {"sequential_mode_requested": mode, "sequential_mode_used": mode,
           "z_continuity_none": np.nan, "z_continuity_frame": np.nan, "sequential_uncertain": False}
    if mode == "auto":
        sugg = suggest_sequential_mode(arr_czyx)
        rec.update(z_continuity_none=sugg["none"], z_continuity_frame=sugg["frame"],
                   sequential_uncertain=sugg["uncertain"])
        if sugg["uncertain"]:
            mode = "none"
            warnings.warn(f"sequential_mode='auto' is uncertain (z-continuity none={sugg['none']:.3f}, "
                          f"frame={sugg['frame']:.3f}); the stack is kept as read. Check verification_figure() "
                          "and set sequential_mode explicitly", stacklevel=2)
        else:
            mode = sugg["suggested"]
        rec["sequential_mode_used"] = mode
    if info is not None:
        info.update(rec)
    if mode == "frame":
        return reorder_frame_sequential(arr_czyx)
    return arr_czyx


def z_continuity(arr_czyx: np.ndarray, max_pixels: int = 200_000) -> float:
    """Mean Pearson correlation between adjacent z-planes, averaged over channels."""
    c, z, y, x = arr_czyx.shape
    if z < 2:
        return float("nan")
    step = max(1, int(np.sqrt(y * x / max_pixels)))
    a = arr_czyx[:, :, ::step, ::step].astype(np.float64)
    vals = []
    for ci in range(c):
        for zi in range(z - 1):
            p, q = a[ci, zi].ravel(), a[ci, zi + 1].ravel()
            if p.std() > 0 and q.std() > 0:
                vals.append(np.corrcoef(p, q)[0, 1])
    return float(np.mean(vals)) if vals else float("nan")


def suggest_sequential_mode(arr_czyx: np.ndarray, margin: float = 0.05) -> dict:
    """Suggest ``none`` or ``frame`` from z-continuity of both interpretations.

    Returns the two scores and the suggestion; ``uncertain`` is True when the
    difference is below ``margin`` (e.g. very few z-planes or similar channels),
    in which case the user should check :func:`verification_figure`. A score
    that cannot be computed (constant planes) also makes the decision uncertain.
    """
    c, z = arr_czyx.shape[:2]
    if c < 2 or z < 2:  # nothing to re-order
        return {"none": float("nan"), "frame": float("nan"), "suggested": "none", "uncertain": False}
    s_none = z_continuity(arr_czyx)
    s_frame = z_continuity(reorder_frame_sequential(arr_czyx))
    suggested = "frame" if s_frame > s_none else "none"
    return {
        "none": s_none,
        "frame": s_frame,
        "suggested": suggested,
        "uncertain": bool(not (np.isfinite(s_none) and np.isfinite(s_frame)) or abs(s_frame - s_none) < margin),
    }


def verification_figure(arr_czyx: np.ndarray, out_png, channel_names=None, n_planes: int = 4):
    """Save a montage: rows = channels, columns = z-planes, for both interpretations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c, z = arr_czyx.shape[:2]
    names = channel_names or [f"ch{i}" for i in range(c)]
    zs = np.linspace(0, z - 1, min(n_planes, z)).round().astype(int)
    variants = {"as read (none)": arr_czyx, "re-ordered (frame)": reorder_frame_sequential(arr_czyx)}
    fig, axes = plt.subplots(c, 2 * len(zs), figsize=(2.0 * 2 * len(zs), 2.0 * c), squeeze=False)
    for vi, (label, arr) in enumerate(variants.items()):
        for ci in range(c):
            lo, hi = np.percentile(arr[ci], [1, 99.5])
            for k, zi in enumerate(zs):
                ax = axes[ci, vi * len(zs) + k]
                ax.imshow(arr[ci, zi], cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1)
                ax.set_xticks([])
                ax.set_yticks([])
                if ci == 0:
                    ax.set_title(f"{label}\nz={zi}", fontsize=7)
                if k == 0 and vi == 0:
                    ax.set_ylabel(names[ci], fontsize=8)
    sugg = suggest_sequential_mode(arr_czyx)
    fig.suptitle(
        f"z-continuity: none={sugg['none']:.3f}, frame={sugg['frame']:.3f} -> suggested '{sugg['suggested']}'"
        + (" (uncertain, check visually)" if sugg["uncertain"] else ""),
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return sugg
