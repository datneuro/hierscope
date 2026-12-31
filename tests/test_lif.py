"""Leica LIF reader: storage orders, padding, several images, scene selection."""
import warnings

import numpy as np
import pytest

from hierscope.acquisition import suggest_sequential_mode
from hierscope.io import list_scenes, load_image, read_image
from hierscope.lif import lif_images, read_lif, write_lif
from hierscope.simulate import synthetic_stack


def stack(dtype=np.uint16, rng=0):
    arr, _ = synthetic_stack(rng=rng)
    arr = np.concatenate([arr, arr[:1][:, ::-1]]).astype(np.float64)  # four channels, as in the HMC3 files
    return np.round(arr / arr.max() * np.iinfo(dtype).max).astype(dtype)


@pytest.mark.parametrize("storage", ["channel-major", "z-major"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_both_storage_orders_are_read_as_czyx(tmp_path, storage, dtype):
    arr = stack(dtype)
    p = tmp_path / "x.lif"
    write_lif(p, [{"name": "R1-3D", "array": arr, "storage": storage, "voxel_size_um": (1.5, 0.142, 0.142)}])
    out, meta = read_lif(p, 0)
    assert out.dtype == dtype and np.array_equal(out, arr)
    assert meta["storage"] == storage and meta["format"] == "leica-lif"
    assert np.allclose(meta["voxel_size_um"], (1.5, 0.142, 0.142))
    assert meta["channel_names"] == ["Blue", "Green", "Red", "Magenta"]
    s = suggest_sequential_mode(out)
    assert s["suggested"] == "none" and not s["uncertain"]


def test_zero_padding_and_version_1_lengths(tmp_path):
    arr = stack()
    for version, pad in ((2, 2343), (1, 0), (1, 4096)):
        p = tmp_path / f"v{version}_{pad}.lif"
        write_lif(p, [{"name": "a", "array": arr, "storage": "z-major"}], version=version, padding=pad)
        assert np.array_equal(read_lif(p, 0)[0], arr)


def test_damaged_file_is_refused(tmp_path):
    p = tmp_path / "bad.lif"
    write_lif(p, [{"name": "a", "array": stack()}])
    with open(p, "ab") as f:
        f.write(b"garbage!")
    with pytest.raises(ValueError, match="damaged"):
        read_lif(p, 0)
    q = tmp_path / "cut.lif"
    q.write_bytes(p.read_bytes()[:-200_000])
    with pytest.raises(ValueError):
        read_lif(q, 0)


def test_several_images_are_listed_and_selected(tmp_path):
    a, b = stack(rng=1), stack(np.uint8, rng=2)
    single = a[:, :1].copy()
    p = tmp_path / "multi.lif"
    write_lif(p, [{"name": "R1-4K", "array": single},
                  {"name": "R1-3D", "array": a, "storage": "z-major", "folder": "PD"},
                  {"name": "R1-3D", "array": b, "storage": "channel-major", "folder": "C"}])
    ims = lif_images(p)
    assert [im["path"] for im in ims] == ["R1-4K", "PD/R1-3D", "C/R1-3D"]
    assert [im["storage"] for im in ims] == ["single plane", "z-major", "channel-major"]
    assert ims[0]["sizes"]["Z"] == 1 and ims[1]["sizes"]["Z"] == a.shape[1]
    sc = list_scenes(p)
    assert len(sc) == 3 and not any(k.startswith("_") for k in sc[0])
    assert np.array_equal(read_image(p, 1)[0], a)
    assert np.array_equal(read_image(p, "C/R1-3D")[0], b)
    with pytest.raises(ValueError, match="matches 2"):
        read_image(p, "R1-3D")
    with pytest.raises(ValueError, match="out of range"):
        read_image(p, 3)
    with pytest.warns(UserWarning, match="3 images"):
        out, meta = read_image(p)
    assert out.shape[1] == 1 and meta["scene"] == 0
    arr, meta = load_image(p, scene=2)
    assert np.array_equal(arr, b) and meta["scene_name"] == "C/R1-3D"


def test_manifest_scene_column_is_used(tmp_path):
    import pandas as pd
    import yaml

    from hierscope.pipeline import run

    a = stack(rng=3)
    p = tmp_path / "multi.lif"
    write_lif(p, [{"name": "plane", "array": a[:, :1].copy()},
                  {"name": "stack", "array": a, "storage": "z-major", "voxel_size_um": (1.0, 0.4, 0.4)}])
    pd.DataFrame({"image_id": ["s1", "s2"], "path": ["multi.lif", "multi.lif"], "scene": [1, "stack"],
                  "group": ["A", "B"], "animal": ["m1", "m2"]}).to_csv(tmp_path / "manifest.csv", index=False)
    cfg = {"design": {"unit": "animal", "group": "group", "subunit": "image_id"},
           "manifest": "manifest.csv", "output": "results",
           "acquisition": {"channels": ["nuc", "m1", "m2", "m3"], "sequential_mode": "auto"},
           "preprocess": {"normalize": "percentile"},
           "tissue": {"channel": "nuc", "method": "triangle"},
           "masks": {"nuc": {"channel": "nuc", "method": "otsu"}}, "objects": {}, "coloc": [], "spatial": []}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables = run(tmp_path / "config.yaml")
    assert list(tables["log"]["status"]) == ["ok", "ok"]
    assert "scene" not in tables["fov"].columns
