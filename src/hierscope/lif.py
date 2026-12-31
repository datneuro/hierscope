"""Leica LIF reader (numpy only).

A LIF file is an XML header followed by memory blocks, one per image. The XML gives, for every image, the
number of elements and the byte increment (``BytesInc``) of each dimension and of each channel. The pixels are
read with exactly these increments, so a stack is returned in (C, Z, Y, X) order whatever the storage order:
channel-major (all planes of channel 1, then channel 2, ...) or z-major, as written by frame-sequential
acquisition (channels interleaved within each z-plane).

Readers that infer the storage order from a rule instead of the increments can interleave planes. readlif 0.6.5,
used by aicsimageio 4.14, compares the *sum* of the channel increments with the z increment; for four or more
channels stored z-major the test is wrong and planes of different channels are mixed (corrected in readlif 0.6.6).
readlif also fails on files that end in zero padding ("seek of closed file"). This module avoids both.

Only the first time point and the first tile of an image are read (a warning says so); tiles are not stitched.
"""

from __future__ import annotations

import os
import struct
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Union

import numpy as np

_MAGIC = b"\x70\x00\x00\x00"
_MEM = b"\x2a"
#: LIF dimension ids
DIM_NAMES = {1: "X", 2: "Y", 3: "Z", 4: "T", 5: "lambda", 6: "rotation", 7: "XT-slices", 8: "TSlices",
             9: "lambda-ex", 10: "M"}
_UNIT_UM = {"m": 1e6, "mm": 1e3, "um": 1.0, "µm": 1.0, "µm": 1.0, "nm": 1e-3}


def _read_header(f) -> tuple[ET.Element, int]:
    if f.read(4) != _MAGIC:
        raise ValueError("not a LIF file (no LIF magic bytes at the start)")
    f.read(4)
    if f.read(1) != _MEM:
        raise ValueError("not a LIF file (no memory marker after the magic bytes)")
    (n_chars,) = struct.unpack("<I", f.read(4))
    xml = f.read(2 * n_chars).decode("utf-16-le")
    return ET.fromstring(xml), f.tell()


def _memory_blocks(f, start: int, size: int, version: int) -> dict:
    """Map memory-block id -> (data offset, data length). Trailing zero padding is accepted."""
    blocks = {}
    pos = start
    while pos + 4 <= size:
        f.seek(pos)
        head = f.read(4)
        if head != _MAGIC:
            rest = f.read(min(size - pos - 4, 1 << 20))
            if head.strip(b"\x00") == b"" and rest.strip(b"\x00") == b"":
                break  # zero padding at the end of the file
            raise ValueError(f"LIF file damaged: no block marker at byte {pos}")
        f.read(4)
        if f.read(1) != _MEM:
            raise ValueError(f"LIF file damaged: no memory marker at byte {pos + 8}")
        if version >= 2:
            (length,) = struct.unpack("<Q", f.read(8))
        else:
            (length,) = struct.unpack("<I", f.read(4))
        if f.read(1) != _MEM:
            raise ValueError(f"LIF file damaged: no memory marker in the block at byte {pos}")
        (n_chars,) = struct.unpack("<I", f.read(4))
        block_id = f.read(2 * n_chars).decode("utf-16-le")
        data = f.tell()
        blocks[block_id] = (data, length)
        pos = data + length
    return blocks


def _length_um(d: ET.Element) -> Optional[float]:
    n = int(d.get("NumberOfElements", "1"))
    length = d.get("Length")
    scale = _UNIT_UM.get((d.get("Unit") or "m").strip())
    if n < 2 or length is None or scale is None:
        return None
    v = abs(float(length)) * scale / (n - 1)
    return v if v > 0 else None


def _image_entries(root: ET.Element) -> list:
    """Depth-first list of (folder path, element) for every element holding an image."""
    out = []

    def walk(el, parents):
        name = el.get("Name", "")
        if el.find("./Data/Image") is not None:
            out.append(("/".join(parents + [name]), el))
        children = el.find("./Children")
        if children is not None:
            for ch in children.findall("./Element"):
                walk(ch, parents + [name] if name else parents)

    top = root.find("./Element")
    if top is not None:
        # the top element is the project; its name is not part of the image paths
        children = top.find("./Children")
        if top.find("./Data/Image") is not None:
            out.append((top.get("Name", ""), top))
        if children is not None:
            for ch in children.findall("./Element"):
                walk(ch, [])
    return out


def lif_images(path) -> list:
    """Describe every image of a LIF file (no pixels are read).

    Each entry: ``index``, ``name``, ``path`` (folders/name), ``sizes`` (C, Z, Y, X, plus any other dimension
    such as T or M), ``dtype``, ``bit_depth``, ``voxel_size_um`` (z, y, x), ``channel_names`` (LUT names),
    ``dyes`` and ``storage`` ("channel-major", "z-major" or "single plane").
    """
    path = str(path)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        root, start = _read_header(f)
        version = int(root.get("Version", "2"))
        blocks = _memory_blocks(f, start, size, version)
    images = []
    for i, (ipath, el) in enumerate(_image_entries(root)):
        desc = el.find("./Data/Image/ImageDescription")
        dims = {int(d.get("DimID")): d for d in desc.findall("./Dimensions/DimensionDescription")}
        chans = desc.findall("./Channels/ChannelDescription")
        if 1 not in dims or 2 not in dims or not chans:
            continue
        bpp = int(dims[1].get("BytesInc"))
        if bpp not in (1, 2):
            raise ValueError(f"{path}: image {ipath!r} has {bpp} bytes per pixel; only 8- and 16-bit are supported")
        n = {k: int(d.get("NumberOfElements")) for k, d in dims.items()}
        inc = {k: int(d.get("BytesInc")) for k, d in dims.items()}
        ch_inc = [int(c.get("BytesInc")) for c in chans]
        z = n.get(3, 1)
        storage = "single plane" if z < 2 or len(chans) < 2 else (
            "z-major" if max(ch_inc) < inc[3] else "channel-major")
        mem = el.find("./Memory")
        block_id = mem.get("MemoryBlockID") if mem is not None else None
        props = lambda c, key: next((p.findtext("Value") for p in c.findall("./ChannelProperty")  # noqa: E731
                                     if p.findtext("Key") == key), None)
        res = [int(c.get("Resolution", "0")) for c in chans]
        sizes = {"C": len(chans), "Z": z, "Y": n[2], "X": n[1]}
        for k in sorted(n):
            if k not in (1, 2, 3) and n[k] > 1:
                sizes[DIM_NAMES.get(k, f"dim{k}")] = n[k]
        images.append({
            "index": len(images),
            "name": el.get("Name", ""),
            "path": ipath,
            "sizes": sizes,
            "dtype": "uint8" if bpp == 1 else "uint16",
            "bit_depth": max(res) if res and max(res) > 0 else 8 * bpp,
            "voxel_size_um": (_length_um(dims[3]) if 3 in dims else None, _length_um(dims[2]), _length_um(dims[1])),
            "channel_names": [c.get("LUTName") or f"c{j + 1}" for j, c in enumerate(chans)],
            "dyes": [props(c, "DyeName") for c in chans],
            "storage": storage,
            "_layout": {"n": n, "inc": inc, "ch_inc": ch_inc, "bpp": bpp,
                        "block": blocks.get(block_id), "block_id": block_id,
                        "mem_size": int(mem.get("Size", "0")) if mem is not None else 0},
        })
    return images


def describe(img: dict) -> str:
    """One line for a scene list, e.g. ``3 · R4-3D · 4 ch × 6 z · 2048×2048 · uint16``."""
    s = img["sizes"]
    extra = "".join(f" · {k}={v}" for k, v in s.items() if k not in ("C", "Z", "Y", "X"))
    return (f"{img['index']} · {img['path']} · {s['C']} ch × {s['Z']} z · {s['Y']}×{s['X']} · {img['dtype']}{extra}")


def _select(images: list, scene: Union[int, str, None], path) -> dict:
    if not images:
        raise ValueError(f"{path}: no image found in the LIF file")
    if scene is None:
        if len(images) > 1:
            warnings.warn(f"{path}: {len(images)} images; reading image 0 ({images[0]['path']!r}). "
                          "Choose one with scene=<index or name> (list them with `hierscope scenes`).", stacklevel=3)
        return images[0]
    if isinstance(scene, (int, np.integer)):
        if not 0 <= int(scene) < len(images):
            raise ValueError(f"{path}: scene {scene} out of range 0..{len(images) - 1}")
        return images[int(scene)]
    hits = [im for im in images if scene in (im["path"], im["name"])]
    if len(hits) != 1:
        raise ValueError(f"{path}: scene name {scene!r} matches {len(hits)} images; use the index")
    return hits[0]


def read_lif(path, scene: Union[int, str, None] = None) -> tuple[np.ndarray, dict]:
    """Read one image of a Leica LIF file into (C, Z, Y, X), following the byte increments of the XML."""
    images = lif_images(path)
    img = _select(images, scene, path)
    lay = img["_layout"]
    if lay["block"] is None:
        raise ValueError(f"{path}: the pixels of image {img['path']!r} are missing (file truncated?)")
    offset, length = lay["block"]
    n, inc, bpp = lay["n"], lay["inc"], lay["bpp"]
    for k in sorted(n):
        if k not in (1, 2, 3) and n[k] > 1:
            warnings.warn(f"{path}: image {img['path']!r} has {n[k]} elements along {DIM_NAMES.get(k, k)}; "
                          "only the first is read", stacklevel=2)
    z = n.get(3, 1)
    z_inc = inc.get(3, 0)
    dt = np.dtype("<u1" if bpp == 1 else "<u2")
    need = max(lay["ch_inc"]) + (z - 1) * z_inc + (n[2] - 1) * inc[2] + (n[1] - 1) * inc[1] + bpp
    if length < need:
        raise ValueError(f"{path}: image {img['path']!r} needs {need} bytes but its block has {length}")
    if os.path.getsize(path) < offset + length:  # Windows would report "not enough memory" from memmap
        raise ValueError(f"{path}: the pixels of image {img['path']!r} are incomplete (file truncated?)")
    mm = np.memmap(str(path), dtype=np.uint8, mode="r", offset=offset, shape=(length,))
    try:
        arr = np.stack([
            np.array(np.ndarray(shape=(z, n[2], n[1]), dtype=dt, buffer=mm, offset=c_inc,
                                strides=(z_inc, inc[2], inc[1])), dtype=dt.newbyteorder("="))
            for c_inc in lay["ch_inc"]
        ])
    finally:
        del mm
    meta = {
        "voxel_size_um": img["voxel_size_um"],
        "channel_names": img["channel_names"],
        "dtype": str(arr.dtype),
        "bit_depth": img["bit_depth"],
        "format": "leica-lif",
        "scene": img["index"],
        "scene_name": img["path"],
        "storage": img["storage"],
        "source": f"{path}#scene{img['index']}",
    }
    return arr, meta


def is_lif(path) -> bool:
    return Path(path).suffix.lower() == ".lif"


def write_lif(path, images: list, version: int = 2, padding: int = 0) -> None:
    """Write a minimal LIF file (for tests and demonstrations; not a full LIF writer).

    ``images``: dicts with ``name``, ``array`` (C, Z, Y, X; uint8 or uint16), optional ``storage``
    ("channel-major" or "z-major", default "channel-major"), ``voxel_size_um`` (z, y, x), ``folder`` and
    ``luts``. ``padding`` zero bytes are appended at the end, as in some files written by LAS X.
    """
    from xml.sax.saxutils import quoteattr

    def element(name, inner, mem_id, mem_size):
        return (f'<Element Name={quoteattr(name)}><Data>{inner}</Data>'
                f'<Memory Size="{mem_size}" MemoryBlockID="{mem_id}"/><Children>')

    blocks, xml_children = [], []
    folders = {}
    for i, im in enumerate(images):
        arr = np.ascontiguousarray(im["array"])
        if arr.dtype not in (np.uint8, np.uint16) or arr.ndim != 4:
            raise ValueError("array must be (C, Z, Y, X) uint8 or uint16")
        c, z, y, x = arr.shape
        bpp = arr.dtype.itemsize
        plane = y * x * bpp
        zmajor = im.get("storage", "channel-major") == "z-major"
        data = (arr.transpose(1, 0, 2, 3) if zmajor else arr).astype(arr.dtype.newbyteorder("<")).tobytes()
        ch_inc = [ci * plane for ci in range(c)] if zmajor else [ci * z * plane for ci in range(c)]
        z_inc = c * plane if zmajor else plane
        vz, vy, vx = im.get("voxel_size_um", (1.0, 0.2, 0.2))
        luts = im.get("luts") or ["Blue", "Green", "Red", "Magenta", "Gray"][:c]
        chans = "".join(f'<ChannelDescription DataType="0" Resolution="{8 * bpp}" LUTName="{luts[ci]}" '
                        f'BytesInc="{ch_inc[ci]}" BitInc="0"/>' for ci in range(c))
        dims = (f'<DimensionDescription DimID="1" NumberOfElements="{x}" Length="{vx * (x - 1) * 1e-6:e}" '
                f'Unit="m" BytesInc="{bpp}"/>'
                f'<DimensionDescription DimID="2" NumberOfElements="{y}" Length="{vy * (y - 1) * 1e-6:e}" '
                f'Unit="m" BytesInc="{x * bpp}"/>')
        if z > 1:
            dims += (f'<DimensionDescription DimID="3" NumberOfElements="{z}" Length="{vz * (z - 1) * 1e-6:e}" '
                     f'Unit="m" BytesInc="{z_inc}"/>')
        mem_id = f"MemBlock_{i + 1}"
        inner = (f"<Image><ImageDescription><Channels>{chans}</Channels>"
                 f"<Dimensions>{dims}</Dimensions></ImageDescription></Image>")
        node = element(im["name"], inner, mem_id, len(data)) + "</Children></Element>"
        folder = im.get("folder")
        if folder:
            folders.setdefault(folder, []).append(node)
            if folder not in xml_children:
                xml_children.append(folder)
        else:
            xml_children.append(node)
        blocks.append((mem_id, data))
    body = "".join(element(ch, "<Experiment/>", "MemBlock_0", 0) + "".join(folders[ch]) + "</Children></Element>"
                   if ch in folders else ch for ch in xml_children)
    xml = (f'<LMSDataContainerHeader Version="{version}">' + element("project", "<Experiment/>", "MemBlock_0", 0)
           + body + "</Children></Element></LMSDataContainerHeader>")
    xb = xml.encode("utf-16-le")
    with open(path, "wb") as f:
        f.write(_MAGIC + struct.pack("<I", len(xb) + 5) + _MEM + struct.pack("<I", len(xml)) + xb)
        for mem_id, data in [("MemBlock_0", b"")] + blocks:
            idb = mem_id.encode("utf-16-le")
            size = struct.pack("<Q", len(data)) if version >= 2 else struct.pack("<I", len(data))
            f.write(_MAGIC + struct.pack("<I", 0) + _MEM + size + _MEM + struct.pack("<I", len(mem_id)) + idb)
            f.write(data)
        f.write(b"\x00" * padding)
