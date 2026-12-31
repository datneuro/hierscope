import numpy as np
import pandas as pd
import pytest
import yaml

from hierscope.acquisition import scramble_frame_sequential
from hierscope.io import read_ome_tiff, write_ome_tiff
from hierscope.pipeline import run
from hierscope.simulate import synthetic_stack


def test_pipeline_end_to_end(tmp_path):
    vox = (1.0, 0.4, 0.4)
    rows, truth = [], {}
    k = 0
    for g in ("HC", "PD"):
        for donor in range(2):
            for fov in range(2):
                arr, gt = synthetic_stack(n_objects=2 + (g == "PD"), rng=k)
                # write half the files scrambled to exercise the acquisition profile
                img_id = f"{g}{donor}_f{fov}"
                write_ome_tiff(tmp_path / f"{img_id}.ome.tif", scramble_frame_sequential(arr), vox)
                rows.append({"image_id": img_id, "path": f"{img_id}.ome.tif", "condition": g,
                             "case_id": f"{g}{donor}"})
                truth[img_id] = gt["n_objects"]
                k += 1
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    cfg = {
        "design": {"unit": "case_id", "group": "condition", "subunit": "image_id", "reference": "HC"},
        "manifest": "manifest.csv",
        "acquisition": {"name": "synthetic", "channels": ["nuc", "m1", "m2"], "sequential_mode": "frame",
                        "voxel_size_um": list(vox)},
        "preprocess": {"normalize": "minmax"},
        "tissue": {"channel": "nuc", "method": "mean_sd" if False else "triangle", "smooth_um": 0, "fill_holes": False,
                   "min_object_um3": 0},
        "masks": {
            "nuc": {"channel": "nuc", "method": "otsu", "within_tissue": False},
            "m1": {"channel": "m1", "method": "otsu", "within_tissue": False},
            "m2": {"channel": "m2", "method": "otsu", "within_tissue": False},
        },
        "objects": {"triple": {"rule": "m1 & m2 & nuc", "min_volume_um3": 5.0, "measure_channels": ["m2"]},
                    "nucleus": {"rule": "nuc", "min_volume_um3": 5.0}},
        "coloc": [{"a": "m1", "b": "m2", "n_perm": 19, "thresholded_denominator": True}],
        "spatial": [{"events": "triple", "targets": "nucleus", "n_sets": 19, "cross_k_radii_um": [1.0, 2.0, 4.0],
                     "null": "uniform"},
                    {"events": "triple", "targets": "nucleus", "n_sets": 9, "shift_radius_um": 1.0},
                    {"events": "triple", "targets": "nucleus", "n_sets": 9, "density_channel": "nuc",
                     "density_smooth_um": 1.0},
                    {"events": "triple", "targets": "nucleus"}],
        "output": "results",
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    tables = run(tmp_path / "config.yaml")
    assert (tables["log"].status == "ok").all(), tables["log"]
    fov = tables["fov"].set_index("image_id")
    for img_id, n in truth.items():
        assert fov.loc[img_id, "n_triple"] == n
    assert (tmp_path / "results" / "objects.csv").exists()
    assert {"condition", "case_id", "image_id"} <= set(tables["objects"].columns)
    sp = tables["spatial"]
    assert len(sp) == 4 * len(truth) and {"diff", "p_mc", "cross_k_abc", "D", "radius"} <= set(sp.columns)
    uni = sp[sp["null"] == "uniform"]
    assert uni["cross_k_abc"].notna().any() and uni["p_mc"].notna().any()
    dr = sp[sp["null"] == "two-radius displacement D(R)"]   # chosen by giving R or a density channel
    assert len(dr) == 2 * len(truth) and (dr["null_status"] == "exploratory").all()
    ok = dr[dr["D"].notna()]
    assert len(ok) > 0 and np.allclose(ok["diff"], ok["D"])
    fixed = dr[dr["radius"] == 1.0]
    est = dr[dr["density_scale_um"].notna()]
    assert len(fixed) == len(truth) and len(est) > 0 and np.allclose(est["radius"], est["density_scale_um"] / 8)
    # no reference channel and no null chosen: no default, the analysis reports why it is missing
    nc = sp[sp["null"] == "not chosen"]
    assert len(nc) == len(truth) and nc["error"].str.contains("no null chosen").all()


@pytest.mark.parametrize("locked", ["objects", "fov", "spatial", "log"])
def test_locked_result_table_stops_the_run_before_any_image(tmp_path, monkeypatch, locked):
    """A table open in Excel on Windows cannot be replaced; the run used to fail after all images were processed."""
    from hierscope import pipeline

    def excel_open(p, *args, **kw):
        if str(p).endswith(f"{locked}.csv"):
            raise PermissionError(13, "Permission denied", str(p))
        return open(p, *args, **kw)

    done = []
    monkeypatch.setattr(pipeline, "open", excel_open, raising=False)
    monkeypatch.setattr(pipeline, "load_image", lambda *a, **k: done.append(a))
    pd.DataFrame([{"image_id": "a", "path": "a.ome.tif", "group": "A", "unit": "u"}]).to_csv(tmp_path / "manifest.csv",
                                                                                       index=False)
    cfg = {"design": {"unit": "unit", "group": "group"}, "manifest": "manifest.csv",
           "acquisition": {"name": "x", "channels": ["c"]}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "results"
    out.mkdir()
    for k in pipeline.TABLES:
        (out / f"{k}.csv").write_text("x\n1\n", encoding="utf-8")
    with pytest.raises(PermissionError, match=rf"{locked}\.csv.*close it"):
        run(tmp_path / "config.yaml")
    assert not done
    assert all((out / f"{k}.csv").read_text(encoding="utf-8") == "x\n1\n" for k in pipeline.TABLES)
    # a table that does not exist yet is no obstacle
    (out / f"{locked}.csv").unlink()
    assert set(run(tmp_path / "config.yaml")) == set(pipeline.TABLES) and len(done) == 1


def test_read_ome_tiff_roundtrip(tmp_path):
    arr, _ = synthetic_stack(rng=0)
    write_ome_tiff(tmp_path / "a.ome.tif", arr, (1.0, 0.4, 0.4), ["nuc", "m1", "m2"])
    back, meta = read_ome_tiff(tmp_path / "a.ome.tif")
    assert back.shape == arr.shape
    assert meta["voxel_size_um"] == (1.0, 0.4, 0.4)
    assert meta["channel_names"] == ["nuc", "m1", "m2"]


def _fake_cellpose(monkeypatch, known, default):
    """A stand-in for Cellpose that, like the real one, replaces an unknown model name by its default."""
    import sys
    import types

    class CellposeModel:
        def __init__(self, gpu=False, pretrained_model=default):
            self.pretrained_model = f"/models/{pretrained_model if pretrained_model in known else default}"

        def eval(self, img, **kw):
            return ((img > img.mean()).astype(int),)

    pkg, models = types.ModuleType("cellpose"), types.ModuleType("cellpose.models")
    models.CellposeModel = CellposeModel
    pkg.models = models
    monkeypatch.setitem(sys.modules, "cellpose", pkg)
    monkeypatch.setitem(sys.modules, "cellpose.models", models)
    monkeypatch.setattr("hierscope.segment._cellpose_version", lambda: "test")


def test_cellpose_model_is_named_checked_and_recorded(monkeypatch):
    from hierscope.pipeline import process_stack
    from hierscope.segment import segment_cellpose

    img, info = np.eye(8, dtype=np.float32), {}
    _fake_cellpose(monkeypatch, ["cpsam_v2", "cpsam"], "cpsam_v2")
    segment_cellpose(img, (1, 1), info=info)
    assert info == {"cellpose_version": "test", "model": "cpsam_v2"}
    segment_cellpose(img, (1, 1), pretrained_model="cpsam", info=info)
    assert info["model"] == "cpsam"

    arr, _ = synthetic_stack(n_objects=2, rng=0)
    cfg = {"acquisition": {"channels": ["nuc", "m1", "m2"]}, "preprocess": {"normalize": "minmax"},
           "tissue": {"channel": "nuc", "smooth_um": 0, "min_object_um3": 0},
           "masks": {"nuc": {"channel": "nuc", "method": "cellpose", "cellpose_model": "cpsam"}}}
    fov = process_stack(arr, {"voxel_size_um": (1.0, 0.4, 0.4)}, cfg)["fov"]
    assert fov["nuc_cellpose"] == "cpsam (Cellpose test)"

    _fake_cellpose(monkeypatch, ["cpsam"], "cpsam")  # an older Cellpose
    with pytest.raises(ValueError, match="does not know the model 'cpsam_v2'"):
        segment_cellpose(img, (1, 1), pretrained_model="cpsam_v2")
