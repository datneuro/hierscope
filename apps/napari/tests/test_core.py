"""Checks of napari_hierscope._core that need neither napari nor Qt.

Run from apps/napari:  PYTHONPATH=src:../../src python3 -m pytest tests   (or python3 tests/test_core.py)
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[3] / "src")]

from hierscope.io import write_ome_tiff  # noqa: E402
from hierscope.simulate import synthetic_stack  # noqa: E402
from napari_hierscope import _core as C  # noqa: E402

VOX = (1.0, 0.4, 0.4)


def config():
    cfg = C.default_config(["nuc", "m1", "m2"], VOX)
    cfg["preprocess"]["normalize"] = "minmax"
    cfg["tissue"].update({"smooth_um": 0, "fill_holes": False, "min_object_um3": 0})
    for m in cfg["masks"].values():
        m["within_tissue"] = False
    cfg["objects"] = {"triple": {"rule": "m1 & m2 & nuc", "min_volume_um3": 5.0, "measure_channels": ["m2"]}}
    return cfg


def test_preview_counts_equal_pipeline():
    """The preview layers show exactly the objects that process_stack counts."""
    cfg = config()
    for seed in range(4):
        arr, _ = synthetic_stack(n_objects=2 + seed, rng=seed)
        meta = {"voxel_size_um": VOX, "channel_names": ["nuc", "m1", "m2"]}
        pv = C.preview(arr, meta, cfg)
        res = C.quantify(arr, meta, cfg, image_id=f"s{seed}")
        assert int(pv["objects"]["triple"].max()) == res["fov"]["n_triple"]


def test_project_run_equals_command_line_tables():
    """A project made through the widget API runs with hierscope.pipeline.run and contains the design columns."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        prj = C.Project(tmp / "project")
        prj.save_config(config())
        k = 0
        for g in ("HC", "PD"):
            for animal in range(2):
                for f in range(2):
                    arr, _ = synthetic_stack(n_objects=2 + (g == "PD"), rng=k)
                    p = tmp / f"{g}{animal}_f{f}.ome.tif"
                    write_ome_tiff(p, arr, VOX, ["nuc", "m1", "m2"])
                    prj.add_image(p, C.image_id_from_path(p), g, f"{g}{animal}")
                    k += 1
        tables = prj.run()
        fov = tables["fov"]
        assert len(fov) == 8 and set(fov["group"]) == {"HC", "PD"} and fov["animal"].nunique() == 4
        # each row equals process_stack on the same file
        arr, meta = C.load_for_analysis(tmp / "HC0_f0.ome.tif", prj.config())
        one = C.quantify(arr, meta, prj.config(), "HC0_f0", seed=0)
        assert fov.loc[fov.image_id == "HC0_f0", "n_triple"].item() == one["fov"]["n_triple"]
        # statistics on the project table
        res = C.analyse_table(fov, "n_triple", "animal", "group", "image_id", reference="HC")
        assert res["test"]["n_units"] == 4 and res["test"]["contrast"] == "PD - HC"
        assert "4 experimental units" in res["paragraph"]


def test_cropped_image_is_saved_and_used():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        prj = C.Project(tmp / "p")
        prj.save_config(config())
        arr, _ = synthetic_stack(rng=1)
        part = C.crop(arr, z=(2, 14), y=(10, 80), x=(5, 90))
        assert part.shape == (3, 12, 70, 85)
        meta = {"voxel_size_um": VOX, "channel_names": ["nuc", "m1", "m2"]}
        m = prj.add_image(tmp / "orig.ome.tif", "crop1", "HC", "A1", arr_cropped=part, meta=meta)
        assert m.loc[0, "path"] == "images/crop1.ome.tif" and (prj.folder / "images/crop1.ome.tif").exists()
        back, _ = C.load_for_analysis(prj.folder / "images/crop1.ome.tif", prj.config())
        assert back.shape == part.shape and np.allclose(back, part)


def test_image_id_can_name_a_file_on_every_system():
    with tempfile.TemporaryDirectory() as tmp:
        prj = C.Project(Path(tmp) / "p")
        for ch in '<>:"/\\|?*':
            try:
                prj.add_image(Path(tmp) / "x.ome.tif", f"PD{ch}1", "PD", "A1")
            except ValueError as e:
                assert "image ID" in str(e) and ch in str(e)
            else:
                raise AssertionError(f"image ID with {ch} accepted")
        assert prj.manifest().empty and not prj.manifest_path.exists()
        # ids filled in from file and scene names are always accepted ('/' in the Finder is ':' in the file name)
        for key, scene, expected in (("PD:1 a?.ome.tif", None, "PD_1 a_"), ("b*|1.tif", None, "b__1"),
                                     (C.make_key('e"1.lif', 2), 'TileScan/R1: <3D>', "e_1_2_R1___3D_")):
            image_id = C.image_id_from_key(key, scene)
            assert image_id == expected
            assert image_id in set(prj.add_image(Path(tmp) / "x.ome.tif", image_id, "PD", "A1")["image_id"])


def test_config_errors_are_readable():
    cfg = config()
    cfg["objects"]["bad"] = {"rule": "m1 & gfap"}
    try:
        C.check_config(cfg)
    except ValueError as e:
        assert "gfap" in str(e)
    else:
        raise AssertionError("missing mask not reported")
    assert C.parse_config(C.dump_config(config())) == config()


def test_layer_data_reads_voxel_size_and_names():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "x.ome.tif"
        arr, _ = synthetic_stack(rng=2)
        write_ome_tiff(p, arr, VOX, ["nuc", "m1", "m2"])
        (data, kw, kind), = C.layer_data(p)
        assert kind == "image" and data.shape == arr.shape and tuple(kw["scale"]) == VOX
        assert kw["name"] == ["x · nuc", "x · m1", "x · m2"] and kw["metadata"]["hierscope"]["voxel_known"]


def test_frame_sequential_stack_is_detected_and_reordered():
    """A stack whose channels and z planes were interleaved by the reader is recognised and put back in order."""
    from hierscope.acquisition import scramble_frame_sequential
    arr, _ = synthetic_stack(rng=5)
    bad = scramble_frame_sequential(arr)
    s = C.check_order(bad)
    assert s["suggested"] == "frame" and not s["uncertain"] and s["frame"] > s["none"]
    fixed, used = C.in_order(bad, "auto")
    assert used == "frame" and np.array_equal(fixed, arr)
    same, used = C.in_order(arr, "auto")
    assert used == "none" and np.array_equal(same, arr)
    # the analysis of the scrambled file with sequential_mode=frame equals that of the correct stack
    cfg = config()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "bad.ome.tif"
        write_ome_tiff(p, bad, VOX, ["nuc", "m1", "m2"])
        cfg["acquisition"]["sequential_mode"] = "frame"
        a, meta = C.load_for_analysis(p, cfg)
        assert np.array_equal(a, arr)
        good = C.quantify(arr, {"voxel_size_um": VOX, "channel_names": ["nuc", "m1", "m2"]}, cfg)
        assert C.quantify(a, meta, cfg)["fov"]["n_triple"] == good["fov"]["n_triple"]


def test_webapp_is_bundled():
    assert C.webapp_path().exists() and C.webapp_path().stat().st_size > 50_000


def test_model_list_does_not_promise_a_bootstrap_that_fit_in_r_does_not_run():
    """'Fit in R' fits the model only; the bootstrap of the recommendation runs in the report (16 Dec 2026)."""
    spec = {"label": "Poisson GLMM (1|unit), parametric bootstrap LRT (B = 1000)", "bootstrap": 1000}
    lab = C.fit_label(spec, in_report=True)
    assert "parametric bootstrap LRT" not in lab and lab.endswith("(bootstrap: HTML report with R models)")
    assert C.fit_label(spec) == "Poisson GLMM (1|unit)"  # a model the report does not fit
    assert C.fit_label({"label": "LMM (1|unit)"}) == "LMM (1|unit)"


def test_r_messages_say_what_to_install():
    msg, lme4, tmb = C.r_summary({"rscript": None})
    assert not lme4 and "R was not found" in msg and "cran.r-project.org" in msg and "without R" in msg
    msg, lme4, tmb = C.r_summary({"rscript": "/x/Rscript", "r": "R version 4.4.2", "ready_lme4": False,
                                  "packages": {"jsonlite": "1", "lme4": "1"}})
    assert not lme4 and "Missing R packages: lmerTest, glmmTMB" in msg
    assert "/x/Rscript" in msg and "HIERSCOPE_RSCRIPT" in msg  # which R was looked at, and how to name another one
    msg, lme4, tmb = C.r_summary({"rscript": "/x/Rscript", "r": "R version 4.4.2", "ready_lme4": True, "ready_glmmtmb": True,
                                  "packages": {"jsonlite": "1", "lme4": "1", "lmerTest": "1", "glmmTMB": "1"}})
    assert lme4 and tmb and "installed" in msg


def test_recommended_scale_and_transforms():
    """'recommended' picks log for skewed positive values and log(1 + x) for counts, as hierscope.stats.recommend;
    named scales are passed to hierscope as functions (its Python API takes callables)."""
    from hierscope import Design
    from hierscope.stats import unit_level_test
    rng = np.random.default_rng(3)
    rows = []
    for g in ("HC", "PD"):
        for a in range(4):
            u = rng.normal(0, 0.5)
            for i in range(3):
                for _ in range(12):
                    z = u + rng.normal()
                    rows.append({"group": g, "animal": f"{g}{a}", "image_id": f"i{i}", "area": float(np.exp(2 + z)),
                                 "n": int(rng.poisson(np.exp(1 + 0.5 * z)))})
    df = pd.DataFrame(rows)
    d = Design(unit="animal", group="group", subunit="image_id", reference="HC")
    for col, scale, fn in (("area", "log", np.log), ("n", "log1p", np.log1p)):
        res = C.analyse_table(df, col, "animal", "group", "image_id", reference="HC")
        assert res["scale"] == scale
        assert abs(res["test"]["p"] - unit_level_test(df, d, col, transform=fn)["p"]) < 1e-12
        named = C.analyse_table(df, col, "animal", "group", "image_id", reference="HC", transform=scale)
        assert named["test"]["p"] == res["test"]["p"]
        # predicted error rates are shown on the analysed scale too (before 0.1.5 they were hidden for log and log1p),
        # with the values of the exported HTML report (hierscope.html_report: transformed column, seed 0)
        from hierscope.fpr import predict_error_rates
        assert named["rates"] is not None and named["rates_error"] is None
        ref = predict_error_rates(df.assign(**{col: fn(df[col])}), d, col, seed=0)
        assert np.allclose(named["rates"]["fpr"], ref["fpr"]) and np.allclose(named["rates"]["hi"], ref["hi"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)


def test_multi_image_lif_scenes_are_chosen_and_kept_apart():
    """A LIF with several images opens the chosen scenes; each has its own key, id and manifest scene."""
    from hierscope.lif import write_lif
    from napari_hierscope import _reader
    arr, _ = synthetic_stack(rng=4)
    arr = arr.astype(np.uint16)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "exp.lif"
        write_lif(p, [{"name": "R1-4K", "array": arr[:, :1].copy()},
                      {"name": "R1-3D", "array": arr, "storage": "z-major", "voxel_size_um": VOX},
                      {"name": "R2-3D", "array": arr[::-1].copy(), "storage": "channel-major", "voxel_size_um": VOX}])
        scenes = C.list_scenes(p)
        assert len(scenes) == 3 and C.default_scenes(scenes) == [1]
        assert "R1-3D" in C.scene_label(scenes[1]) and "3D" in C.scene_label(scenes[1])
        # without a Qt window the reader opens the default scene
        (data, kw, _), = _reader.read(str(p))
        assert np.array_equal(data, arr) and kw["metadata"]["hierscope"]["key"] == C.make_key(p, 1)
        two = C.layer_data(p, [1, 2])
        assert [t[1]["metadata"]["hierscope"]["scene"] for t in two] == [1, 2]
        assert np.array_equal(two[1][0], arr[::-1])
        assert two[0][1]["name"][0].startswith("exp_1_R1-3D")
        key = two[1][1]["metadata"]["hierscope"]["key"]
        assert C.split_key(key) == (str(p), 2) and C.image_id_from_key(key, "R2-3D") == "exp_2_R2-3D"
        prj = C.Project(Path(tmp) / "prj")
        m = prj.add_image(p, "img2", "PD", "a1", scene=2)
        assert int(m.loc[0, "scene"]) == 2
        a, meta = C.load_for_analysis(p, config(), 2)
        assert np.array_equal(a, arr[::-1])
