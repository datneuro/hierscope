"""Image reading. Returns (C, Z, Y, X) arrays plus a small metadata dict.

Supported inputs:

* TIFF family (``tifffile``, always installed): OME-TIFF, ImageJ/Fiji
  hyperstacks and Zeiss LSM. Voxel size and channel names are read from the
  OME-XML, the ImageJ description or the LSM header.
* Zeiss CZI (``pylibCZIrw``, optional: ``pip install hierscope[czi]``).
* Leica LIF (:mod:`hierscope.lif`, numpy only; every image of the file can be listed and read).

Other vendor formats (Nikon ND2, Olympus OIR/OIB, ...) can be converted to
OME-TIFF with Bio-Formats (``bfconvert``) or Fiji. Whatever the source, an
:class:`AcquisitionProfile` can override channel order, voxel size and bit depth.
"""

from __future__ import annotations

import re
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile

from .acquisition import AcquisitionProfile, apply_profile

TIFF_SUFFIXES = (".tif", ".tiff", ".btf", ".tf8", ".lsm")
#: length units found in ImageJ descriptions, in micrometres
_UNIT_UM = {"um": 1.0, "µm": 1.0, "µm": 1.0, "micron": 1.0, "microns": 1.0, "micrometer": 1.0,
            "nm": 1e-3, "nanometer": 1e-3, "mm": 1e3, "millimeter": 1e3}


def _ome_float(xml: str, attr: str) -> Optional[float]:
    m = re.search(rf'{attr}="([0-9.eE+-]+)"', xml)
    return float(m.group(1)) if m else None


def _to_czyx(arr: np.ndarray, axes: str) -> np.ndarray:
    """Re-order an array with a tifffile axes string to (C, Z, Y, X)."""
    axes = axes.upper()
    if "C" not in axes and "S" in axes:
        axes = axes.replace("S", "C")
    if "Z" not in axes:  # image sequences / generic pages are a z-series
        for alt in ("I", "Q"):
            if alt in axes:
                axes = axes.replace(alt, "Z", 1)
                break
    extra = [ax for ax in axes if ax not in "TCZYX"]
    for ax in extra:  # keep the first element of any other axis (e.g. a second sample axis)
        i = axes.index(ax)
        if arr.shape[i] != 1:
            raise ValueError(f"cannot map axis '{ax}' (size {arr.shape[i]}) in '{axes}' to C, Z, Y, X")
        arr = np.take(arr, 0, axis=i)
        axes = axes[:i] + axes[i + 1:]
    present = [ax for ax in "TCZYX" if ax in axes]
    arr = np.transpose(arr, [axes.index(ax) for ax in present])
    if "T" in present:
        if arr.shape[0] > 1:
            warnings.warn(f"{arr.shape[0]} time points: only the first is used", stacklevel=3)
        arr = arr[0]
        present.remove("T")
    if "C" not in present:
        arr = arr[np.newaxis]
    if "Z" not in present:
        arr = arr[:, np.newaxis]
    return arr


def _imagej_voxel(tf: tifffile.TiffFile) -> tuple:
    """Voxel size (z, y, x) in µm from an ImageJ description and the resolution tags."""
    ij = tf.imagej_metadata or {}
    scale = _UNIT_UM.get(str(ij.get("unit", "")).strip().lower())
    if scale is None:
        return (None, None, None)
    tags = tf.pages[0].tags

    def size(tag):
        t = tags.get(tag)
        if t is None:
            return None
        num, den = t.value
        return scale * den / num if num else None

    z = ij.get("spacing")
    return (scale * float(z) if z else None, size("YResolution"), size("XResolution"))


def read_tiff(path) -> tuple[np.ndarray, dict]:
    """Read an OME-TIFF, ImageJ/Fiji TIFF or Zeiss LSM file into (C, Z, Y, X).

    Only the first image series and the first time point are read; a warning is
    raised when the file contains more (export each series or time point as its
    own file).
    """
    with tifffile.TiffFile(str(path)) as tf:
        if len(tf.series) > 1:
            warnings.warn(f"{path}: {len(tf.series)} image series; only the first is read", stacklevel=2)
        arr = tf.series[0].asarray()
        axes = tf.series[0].axes
        names = None
        if tf.is_ome:
            xml = tf.ome_metadata or ""
            vox = tuple(_ome_float(xml, a) for a in ("PhysicalSizeZ", "PhysicalSizeY", "PhysicalSizeX"))
            names = re.findall(r'<Channel[^>]*Name="([^"]*)"', xml) or None
            kind = "ome-tiff"
        elif tf.is_lsm:
            lsm = tf.lsm_metadata or {}
            vox = tuple(lsm.get(k) * 1e6 if lsm.get(k) else None for k in ("VoxelSizeZ", "VoxelSizeY", "VoxelSizeX"))
            names = (lsm.get("ChannelColors") or {}).get("ColorNames") or None
            kind = "zeiss-lsm"
        elif tf.is_imagej:
            vox = _imagej_voxel(tf)
            labels = (tf.imagej_metadata or {}).get("Labels")
            kind = "imagej-tiff"
        else:
            vox, kind = (None, None, None), "tiff"
    arr = _to_czyx(arr, axes)
    if kind == "imagej-tiff" and labels and len(labels) == arr.shape[0]:
        names = list(labels)
    if names is not None:
        names = [str(n) for n in names]
        if len(names) != arr.shape[0]:
            names = None
    meta = {
        "voxel_size_um": vox,
        "channel_names": names,
        "dtype": str(arr.dtype),
        "format": kind,
        "source": str(path),
    }
    return arr, meta


#: kept for backward compatibility
read_ome_tiff = read_tiff


def read_lif(path, scene=None) -> tuple[np.ndarray, dict]:
    """Read one image of a Leica LIF (see :mod:`hierscope.lif`; numpy only, no extra package).

    ``scene`` is the index or the name of the image; ``None`` reads the first one (with a warning when the file
    holds several). Pixels are read with the byte increments stored in the file, so channel-major and z-major
    (frame-sequential) stacks are both returned in (C, Z, Y, X) order.
    """
    from .lif import read_lif as _read

    return _read(path, scene)


def list_scenes(path) -> list:
    """Images (scenes) of a file: dicts with ``index``, ``name``, ``sizes`` (C, Z, Y, X, ...) and ``dtype``.

    LIF files list every image; CZI files list their scenes when pylibCZIrw is installed; other files hold one.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".lif":
        from .lif import lif_images

        return [{k: v for k, v in im.items() if not k.startswith("_")} for im in lif_images(path)]
    if suffix == ".czi":
        try:
            from pylibCZIrw import czi as pyczi
        except ImportError:
            return [{"index": 0, "name": Path(path).name, "path": Path(path).name, "sizes": {}, "dtype": ""}]
        with pyczi.open_czi(str(path)) as doc:
            box = doc.total_bounding_box
            scenes = sorted(doc.scenes_bounding_rectangle or {0: None})
            sizes = {k: box[k][1] - box[k][0] for k in ("C", "Z") if k in box}
        return [{"index": s, "name": f"scene {s}", "path": f"scene {s}", "sizes": sizes, "dtype": ""} for s in scenes]
    return [{"index": 0, "name": Path(path).name, "path": Path(path).name, "sizes": {}, "dtype": ""}]


def _czi_metadata(xml: str) -> tuple[tuple, Optional[list]]:
    """Voxel size (z, y, x) in µm and channel names from CZI metadata XML."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return (None, None, None), None
    dist = {}
    for d in root.iter("Distance"):
        v = d.find("Value")
        if d.get("Id") in ("X", "Y", "Z") and v is not None and v.text:
            dist[d.get("Id")] = float(v.text) * 1e6  # metres -> µm
    chans = None
    for dims in root.iter("Dimensions"):
        found = dims.find("Channels")
        if found is not None:
            chans = [c.get("Name") or c.get("Id") for c in found.findall("Channel")]
            if chans:
                break
    return (dist.get("Z"), dist.get("Y"), dist.get("X")), chans or None


def read_czi(path, scene: int = 0, phase: Optional[int] = None) -> tuple[np.ndarray, dict]:
    """Read one scene of a Zeiss CZI with ``pylibCZIrw`` (optional dependency).

    Tiles (M) of a scene are stitched by the library and the first time point is
    read. Files with several phases (H axis), such as unprocessed Airyscan
    acquisitions, are refused unless ``phase`` is given: process them in ZEN
    (Airyscan Processing) first.
    """
    try:
        from pylibCZIrw import czi as pyczi
    except ImportError as exc:  # pragma: no cover - optional
        raise ImportError("reading CZI needs 'pylibCZIrw' (pip install hierscope[czi])") from exc
    with pyczi.open_czi(str(path)) as doc:
        box = doc.total_bounding_box
        n_c = box["C"][1] - box["C"][0] if "C" in box else 1
        n_z = box["Z"][1] - box["Z"][0] if "Z" in box else 1
        c0 = box["C"][0] if "C" in box else 0
        z0 = box["Z"][0] if "Z" in box else 0
        t0 = box["T"][0] if "T" in box else 0
        n_h = box["H"][1] - box["H"][0] if "H" in box else 1
        extra = {}
        if n_h > 1:
            if phase is None:
                raise ValueError(
                    f"{path} has {n_h} phases (H axis), as in unprocessed Airyscan data; "
                    "run Airyscan Processing in ZEN first, or choose one with phase=...")
            if not 0 <= phase < n_h:
                raise ValueError(f"phase {phase} out of range 0..{n_h - 1}")
            extra["H"] = box["H"][0] + phase
        scenes = doc.scenes_bounding_rectangle
        if scenes:
            if scene not in scenes:
                raise ValueError(f"scene {scene} not in {path} (scenes: {sorted(scenes)})")
            kw = {"scene": scene}
        else:
            if scene not in (0, None):
                raise ValueError(f"{path} has no scenes; use scene 0")
            kw = {}

        def plane(c, z):
            p = np.asarray(doc.read(plane={"C": c0 + c, "Z": z0 + z, "T": t0, **extra}, **kw))
            if p.ndim == 3:  # (Y, X, 1) for grey, (Y, X, 3) for BGR
                p = p[..., 0] if p.shape[-1] == 1 else p.mean(axis=-1).astype(p.dtype)
            return p

        arr = np.stack([np.stack([plane(c, z) for z in range(n_z)]) for c in range(n_c)])
        vox, names = _czi_metadata(doc.raw_metadata)
    if names is not None and len(names) != n_c:
        names = None
    meta = {
        "voxel_size_um": vox,
        "channel_names": names,
        "dtype": str(arr.dtype),
        "format": "zeiss-czi",
        "source": f"{path}#scene{scene}" + (f"#phase{phase}" if extra else ""),
    }
    return arr, meta


def read_image(path, scene=None) -> tuple[np.ndarray, dict]:
    """Read any supported stack into (C, Z, Y, X), dispatching on the file suffix.

    ``scene`` selects the image of a multi-image LIF (index or name) or the scene of a CZI.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".lif":
        return read_lif(path, scene)
    if suffix == ".czi":
        return read_czi(path, scene or 0)
    if suffix in TIFF_SUFFIXES:
        return read_tiff(path)
    raise ValueError(
        f"unsupported image format '{suffix}' ({path}); supported: .lif, .czi, {', '.join(TIFF_SUFFIXES)}. "
        "Convert other formats to OME-TIFF with Bio-Formats (bfconvert) or Fiji."
    )


def load_image(path, profile: Optional[AcquisitionProfile] = None, scene=None):
    """Read a stack and apply the acquisition profile (re-ordering, voxel size)."""
    arr, meta = read_image(path, scene)
    if profile is not None:
        info = {}
        arr = apply_profile(arr, profile, info)
        meta.update(info)
        if profile.voxel_size_um is not None:
            meta["voxel_size_um"] = profile.voxel_size_um
        if profile.channels:
            meta["channel_names"] = list(profile.channels)
        if profile.bit_depth:
            meta["bit_depth"] = profile.bit_depth
    if meta.get("voxel_size_um") is None or any(v is None for v in meta["voxel_size_um"]):
        raise ValueError(f"voxel size unknown for {path}; set voxel_size_um in the acquisition profile")
    return arr, meta


def write_ome_tiff(path, arr_czyx: np.ndarray, voxel_size_um, channel_names=None) -> None:
    md = {
        "axes": "CZYX",
        "PhysicalSizeZ": float(voxel_size_um[0]),
        "PhysicalSizeY": float(voxel_size_um[1]),
        "PhysicalSizeX": float(voxel_size_um[2]),
    }
    if channel_names:
        md["Channel"] = {"Name": list(channel_names)}
    tifffile.imwrite(str(path), arr_czyx, ome=True, metadata=md)
