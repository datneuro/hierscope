"""Checks of the Quantify images panel in a hidden napari window (needs napari and Qt).

Run from apps/napari:  python tests/test_widget.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[3] / "src")]

from hierscope.acquisition import scramble_frame_sequential  # noqa: E402
from hierscope.io import write_ome_tiff  # noqa: E402
from hierscope.simulate import synthetic_stack  # noqa: E402

VOX = (1.0, 0.4, 0.4)


def test_sequential_mode_is_kept_for_every_image():
    """The frame-sequential order is a property of the microscope: switching to the next image must keep it, show the
    image re-ordered and save it in the project (regression: it was reset to 'none', and a project of scrambled
    stacks then found no objects)."""
    import napari
    from napari_hierscope._reader import read
    from napari_hierscope._widget import QuantifyWidget

    v = napari.Viewer(show=False)
    try:
        q = QuantifyWidget(v)
        with tempfile.TemporaryDirectory() as tmp:
            truth = []
            for k in range(2):
                arr, _ = synthetic_stack(rng=k)
                truth.append(arr)
                write_ome_tiff(Path(tmp) / f"s{k}.ome.tif", scramble_frame_sequential(arr), VOX, ["nuc", "m1", "m2"])
            for data, kw, _ in read(str(Path(tmp) / "s0.ome.tif")):
                v.add_image(data, **kw)
            q._check_order()
            assert q.sequential.currentText() == "frame"
            for lay in list(v.layers):
                v.layers.remove(lay)
            for data, kw, _ in read(str(Path(tmp) / "s1.ome.tif")):
                v.add_image(data, **kw)
            assert q.image.currentText() == "s1.ome.tif"
            assert q.sequential.currentText() == "frame", "sequential mode was reset when the image changed"
            shown = np.stack([np.asarray(v.layers[i].data) for i in range(3)])
            assert np.array_equal(shown, truth[1]), "the new image is not shown in the analysed order"
            assert q.config()["acquisition"]["sequential_mode"] == "frame"
    finally:
        v.close()


def test_header_does_not_scroll():
    """The header with the logo stays above the scrolled part of both panels."""
    import napari
    from napari_hierscope._widget import QuantifyWidget, StatisticsWidget
    from qtpy.QtWidgets import QLabel, QScrollArea

    v = napari.Viewer(show=False)
    try:
        for panel in (QuantifyWidget(v), StatisticsWidget(v)):
            logos = [x for x in panel.findChildren(QLabel) if x.pixmap() is not None and not x.pixmap().isNull()]
            assert len(logos) == 1
            assert not panel.findChild(QScrollArea).isAncestorOf(logos[0])
    finally:
        v.close()


def test_scenes_of_a_lif_are_separate_images():
    """Two scenes of one LIF file are two entries of the Stack list; each is analysed and added with its scene."""
    import napari
    from qtpy.QtWidgets import QDialog
    from hierscope.lif import write_lif
    from napari_hierscope import _core, _reader
    from napari_hierscope._widget import QuantifyWidget

    v = napari.Viewer(show=False)
    try:
        q = QuantifyWidget(v)
        with tempfile.TemporaryDirectory() as tmp:
            arr, _ = synthetic_stack(rng=3)
            arr = arr.astype(np.uint16)
            p = Path(tmp) / "exp.lif"
            write_lif(p, [{"name": "R1-4K", "array": arr[:, :1].copy()},
                          {"name": "R1-3D", "array": arr, "storage": "z-major", "voxel_size_um": VOX},
                          {"name": "R2-3D", "array": arr[::-1].copy(), "voxel_size_um": VOX}])
            # the chooser preselects the first z-stack; "accept" without showing the dialog
            orig = QDialog.exec_
            QDialog.exec_ = lambda self: 1
            try:
                assert _reader.choose_scenes(p, _core.list_scenes(p)) == [1]
            finally:
                QDialog.exec_ = orig
            for data, kw, _ in _core.layer_data(p, [1, 2]):
                v.add_image(data, **kw)
            labels = [q.image.itemText(i) for i in range(q.image.count())]
            assert labels == ["exp.lif [R1-3D]", "exp.lif [R2-3D]"]
            q.image.setCurrentIndex(1)
            assert q.image_id.text() == "exp_2_R2-3D"
            assert q.bit_depth.value() == 16, "bit depth not taken from the file"
            q.bit_depth.setValue(1)
            try:
                q.config()
                raise AssertionError("a bit depth of 1 was accepted")
            except ValueError:
                pass
            q.bit_depth.setValue(16)
            part, meta, offset, cropped, key = q._stack(q.config())
            assert np.array_equal(part, arr[::-1]) and not cropped
            q.folder.setText(str(Path(tmp) / "prj"))
            q.group.setText("PD")
            q.animal.setText("a1")
            q._add_to_project()
            m = _core.Project(Path(tmp) / "prj").manifest()
            assert m.loc[0, "image_id"] == "exp_2_R2-3D" and int(float(m.loc[0, "scene"])) == 2
            # results of a run go straight to the Statistics panel
            import pandas as pd
            from napari_hierscope._widget import StatisticsWidget
            stats = StatisticsWidget(v)
            (Path(tmp) / "prj" / "results").mkdir()
            pd.DataFrame({"image_id": ["a", "b", "c", "d"], "group": ["C", "C", "PD", "PD"],
                          "animal": ["m1", "m2", "m3", "m4"], "n_obj": [1.0, 2.0, 3.0, 4.0]}).to_csv(
                Path(tmp) / "prj" / "results" / "fov.csv", index=False)
            q._to_statistics()
            assert stats.df is not None and len(stats.df) == 4
    finally:
        v.close()


def test_form_round_trip_and_settings_kept_between_images():
    """Colocalisation and distances are set in the form; a saved project fills the form again; masks named by the
    user survive opening the next image; settings without a field switch to the YAML text."""
    import napari
    import yaml
    from napari_hierscope import _core
    from napari_hierscope._reader import read
    from napari_hierscope._widget import QuantifyWidget

    v = napari.Viewer(show=False)
    try:
        q = QuantifyWidget(v)
        with tempfile.TemporaryDirectory() as tmp:
            for k in range(2):
                arr, _ = synthetic_stack(rng=k)
                write_ome_tiff(Path(tmp) / f"s{k}.ome.tif", arr, VOX, ["c1", "c2", "c3"])
            for data, kw, _ in read(str(Path(tmp) / "s0.ome.tif")):
                v.add_image(data, **kw)
            # planes are counted 1..N with both ends included; N comes from the open image
            nz = v.layers[q.images[q.image.currentData()]["layers"][0]].data.shape[-3]
            assert (q.z0.value(), q.z1.value(), q.z1.maximum()) == (1, nz, nz)
            part, _, offset, cropped, _ = q._stack(q.config())
            assert part.shape[1] == nz and offset[0] == 0 and not cropped
            q.z0.setValue(2); q.z1.setValue(3)
            part, _, offset, cropped, _ = q._stack(q.config())
            assert part.shape[1] == 2 and offset[0] == 1 and cropped
            q.z0.setValue(1); q.z1.setValue(nz)
            q.channels.setText("nuc, m1, m2")
            q._channels_changed()
            q.masks.item(0, 0).setText("Nucleus")
            q._add_object()
            q.objects.item(0, 0).setText("double")
            q.objects.item(0, 1).setText("m1 & m2")
            q._add_object()
            q.objects.item(1, 0).setText("cells")
            q.objects.item(1, 1).setText("Nucleus")
            q._add_coloc("m1", "m2", 50, True)
            q._add_spatial("double", "cells", "centroid", "weighted", "nuc", 0, 19)
            cfg = q.config()
            assert cfg["coloc"] == [{"a": "m1", "b": "m2", "n_perm": 50, "thresholded_denominator": True}]
            assert cfg["spatial"] == [{"events": "double", "targets": "cells", "distance": "centroid", "n_sets": 19,
                                       "null_weight_channel": "nuc"}]
            # the next image keeps the experiment's channel names and masks
            for data, kw, _ in read(str(Path(tmp) / "s1.ome.tif")):
                v.add_image(data, **kw)
            q.image.setCurrentIndex(1)
            assert q.channels.text() == "nuc, m1, m2" and q.masks.item(0, 0).text() == "Nucleus"
            # renaming a channel follows into the masks and the colocalisation
            q.channels.setText("dapi, m1, m2")
            q._channels_changed()
            assert q.masks.cellWidget(0, 1).currentText() == "dapi" and q.config()["tissue"]["channel"] == "dapi"
            # save, then a fresh panel loads the project into the form
            prj = _core.Project(Path(tmp) / "prj")
            prj.save_config(q.config())
            q2 = QuantifyWidget(v)
            q2.folder.setText(str(prj.folder))
            q2._load_project()
            assert not q2.use_yaml.isChecked()
            c2 = q2.config()
            for k in ("masks", "objects", "coloc", "spatial", "tissue", "acquisition"):
                assert c2[k] == q.config()[k], k
            # a setting without a field: the YAML text is used
            raw = yaml.safe_load(prj.config_path.read_text(encoding="utf-8"))
            raw["objects"]["double"]["tolerance_vox"] = 1
            prj.config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            q3 = QuantifyWidget(v)
            q3.folder.setText(str(prj.folder))
            q3._load_project()
            assert q3.use_yaml.isChecked() and q3.config()["objects"]["double"]["tolerance_vox"] == 1
            # a weighted null without a channel is refused with a readable message
            q._add_spatial("double", "cells", "centroid", "weighted", None)
            try:
                q.config()
                raise AssertionError("weighted null without channel accepted")
            except ValueError as exc:
                assert "reference channel" in str(exc)
    finally:
        v.close()


def test_imported_config_does_not_choose_a_spatial_null():
    """A configuration whose distance entry names no null (and no reference channel) is not given D(R) silently: it
    is listed, and the YAML text, for which the pipeline reports that no null was chosen, is used (16 Dec 2026)."""
    import napari
    from napari_hierscope._widget import QuantifyWidget

    v = napari.Viewer(show=False)
    try:
        q = QuantifyWidget(v)
        base = {"acquisition": {"channels": ["a", "b"]}}
        extra = q._apply_config({**base, "spatial": [{"events": "ev", "targets": "tg"}]})
        assert any("without a null" in x for x in extra), extra
        extra = q._apply_config({**base, "spatial": [{"events": "ev", "targets": "tg", "shift_radius_um": 2.0}]})
        assert not any("without a null" in x for x in extra), extra
        assert q.spatial.cellWidget(0, 3).currentText() == "displacement"
    finally:
        v.close()


def test_opened_image_is_the_current_one():
    """The image opened last is the one shown, previewed and added to the project, under its own name (30 Dec 2026:
    the panel stayed on the first image and four images were added as one)."""
    import napari
    from napari_hierscope import _core, _widget
    from napari_hierscope._reader import read

    v = napari.Viewer(show=False)
    warned, old = [], _widget.warn
    _widget.warn = lambda parent, text: warned.append(text)
    try:
        q = _widget.QuantifyWidget(v)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "other").mkdir()
            files = [tmp / "s0.ome.tif", tmp / "s1.ome.tif", tmp / "other" / "s0.ome.tif"]
            for k, f in enumerate(files):
                write_ome_tiff(f, synthetic_stack(rng=k)[0], VOX, ["nuc", "m1", "m2"])
            q.folder.setText(str(tmp / "prj"))
            (tmp / "prj").mkdir()
            for k, f in enumerate(files[:2]):
                for data, kw, _ in read(str(f)):
                    v.add_image(data, **kw)
                assert q.image.currentText() == f.name and q.image_id.text() == f"s{k}"
                assert {lay.name.split(" · ")[0] for lay in v.layers if lay.visible} == {f"s{k}"}
                assert q.result.text() == ""
                q.result.setText("shown for this image")
                q.group.setText("g"), q.animal.setText(f"a{k}")
                q._add_to_project()
            m = _core.Project(tmp / "prj").manifest()
            assert not warned and m["image_id"].tolist() == ["s0", "s1"] and m["animal"].tolist() == ["a0", "a1"]
            q._add_to_project()  # the same image again: replaced, and said so
            assert "was already in the project" in q.status.text() and not warned
            q.image.setCurrentIndex(0)  # back to the first image: its layers are shown again
            assert q.image_id.text() == "s0" and {x.name.split(" · ")[0] for x in v.layers if x.visible} == {"s0"}
            for data, kw, _ in read(str(files[2])):  # another file with the same name
                v.add_image(data, **kw)
            q._add_to_project()
            assert len(warned) == 1 and "already used" in warned[0]
            assert len(_core.Project(tmp / "prj").manifest()) == 2
            q.image.setCurrentIndex(1)
        q.image.setCurrentIndex(0)  # the files are gone: the panel still works, and says so when it needs them
        q.sequential.setCurrentText("frame")
        assert "cannot be read" in q.order_info.text()
    finally:
        _widget.warn = old
        v.close()


def test_other_channel_names_in_the_file_are_pointed_out():
    """Settings are kept for the next image; when its file names the channels differently the panel says so."""
    import napari
    from napari_hierscope._reader import read
    from napari_hierscope._widget import QuantifyWidget

    v = napari.Viewer(show=False)
    try:
        q = QuantifyWidget(v)
        with tempfile.TemporaryDirectory() as tmp:
            for name, ch, warns in (("a", ["dna", "m1", "m2"], False), ("b", ["dna", "m1", "m2"], False),
                                    ("c", ["m1", "m2", "dna"], True)):
                f = Path(tmp) / f"{name}.ome.tif"
                write_ome_tiff(f, synthetic_stack(rng=1)[0], VOX, ch)
                for data, kw, _ in read(str(f)):
                    v.add_image(data, **kw)
                assert ("Check the channel names" in q.info.text()) == warns, name
                assert q.channels.text() == "dna, m1, m2"
                if name == "a":  # names chosen by the user: no warning for the next file of the same experiment
                    q.channels.setText("nuc, x1, x2")
                    q._channels_changed()
                    q.channels.setText("dna, m1, m2")
                    q._channels_changed()
    finally:
        v.close()


def test_app_window_leaves_room_for_the_image():
    from napari_hierscope._launch import open_window

    v = open_window()
    try:
        win = v.window._qt_window
        area = win.screen().availableGeometry()
        assert win.width() >= min(1200, int(0.9 * area.width()))
    finally:
        v.close()


if __name__ == "__main__":
    test_imported_config_does_not_choose_a_spatial_null()
    print("ok   test_imported_config_does_not_choose_a_spatial_null")
    test_sequential_mode_is_kept_for_every_image()
    print("ok   test_sequential_mode_is_kept_for_every_image")
    test_scenes_of_a_lif_are_separate_images()
    print("ok   test_scenes_of_a_lif_are_separate_images")
    test_form_round_trip_and_settings_kept_between_images()
    print("ok   test_form_round_trip_and_settings_kept_between_images")


def test_saved_report_shows_the_analysis_of_the_panel(monkeypatch, tmp_path):
    """Regression: with the log scale chosen for counts with zeros, the saved report used another scale and other rows."""
    import pandas as pd
    import pytest
    from qtpy.QtWidgets import QApplication
    import importlib
    from napari_hierscope import _widget as w
    hr = importlib.import_module("hierscope.html_report")
    app = QApplication.instance() or QApplication([])  # noqa: F841
    monkeypatch.setattr(w.StatisticsWidget, "_check_r", lambda *a, **k: None)
    monkeypatch.setattr(w.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "r.html"), ""))
    monkeypatch.setattr(w, "open_folder", lambda *a: None)
    monkeypatch.setattr(w, "thread", lambda fn, done, failed: done(fn()))
    monkeypatch.setattr(w, "warn", lambda _, m: pytest.fail(m))
    collect, seen = hr.collect, []

    def record(*a, **k):
        r = collect(*a, **k)
        seen.append((r["audit"].n_rows, hr.headline(r)[1]["p"], r["transform"]))
        return r
    monkeypatch.setattr(hr, "collect", record)
    df = pd.DataFrame({"g": ["A"] * 16 + ["B"] * 16 + [" "], "u": list(np.repeat(range(8), 4)) + [9],
                       "count": [v for x in range(4, 8) for v in (0, 0, 0, x)] + list(np.repeat(range(4, 8), 4)) + [3]})
    q = w.StatisticsWidget()
    try:
        q._set_table(df, "counts.csv", unit="u", group="g")
        assert [q.reference.itemText(i) for i in range(q.reference.count())] == ["A", "B"]  # no blank group
        q.response.setCurrentText("count")
        q.models.setChecked(False)
        for scale, rows in (("recommended", 32), ("log", 20), ("log1p", 32), ("none", 32)):
            q.transform.setCurrentText(scale)
            seen.clear()
            q._report()  # not analysed since the change: the panel is brought up to date first
            assert len(seen) == 2 and seen[0] == seen[1] and seen[0][0] == rows and seen[0][1] < 0.001
            assert (q.last["audit"].n_rows, q.last["test"]["p"]) == seen[1][:2]
            seen.clear()
            q._report()
            assert len(seen) == 1
        # a whole group of zeros has no logarithm; the recommended test on log(1 + count) stays the main result
        q._set_table(df.assign(count=np.where(df["g"] == "A", 0, df["count"])), "zeros.csv", unit="u", group="g")
        q.response.setCurrentText("count")
        q.transform.setCurrentText("log")
        seen.clear()
        q._report()
        assert len(seen) == 2 and seen[0] == seen[1] and seen[0][0] == 16 and seen[0][1] < 0.001
    finally:
        q.close()


def test_results_of_one_table_never_appear_with_another(monkeypatch):
    """Regression: a new table or a failed analysis left the old results on the panel, and Fit in R mixed the two."""
    import pandas as pd
    from qtpy.QtWidgets import QApplication
    from napari_hierscope import _widget as w
    app = QApplication.instance() or QApplication([])  # noqa: F841
    monkeypatch.setattr(w.StatisticsWidget, "_check_r", lambda *a, **k: None)
    warned, fits, jobs, broken = [], [], [], []
    monkeypatch.setattr(w, "warn", lambda _, m: warned.append(m))
    monkeypatch.setattr(w, "thread", lambda fn, done, failed: jobs.append((fn, done)))

    def fit(df, design, response, spec):
        fits.append((len(df), response))
        return pd.DataFrame([dict(term="hs_groupB", estimate=1.0, lo=0.5, hi=1.5, df=6.0, p=0.0123, converged=True, singular=False,
                                  engine="lme4", n_unit=8, n_obs=len(df), df_method="Satterthwaite", message="")])
    monkeypatch.setattr(w._core, "fit_model", fit)
    analyse = w._core.analyse_table

    def analyse_table(df, **k):
        if k["response"] in broken:
            raise ValueError("no result")
        return analyse(df, **k)
    monkeypatch.setattr(w._core, "analyse_table", analyse_table)
    rng = np.random.default_rng(0)

    def table(rows):
        t = pd.DataFrame({"g": np.repeat(["A", "B"], 4 * rows), "u": np.repeat(range(8), rows)})
        return t.assign(area=50 + rng.normal(0, 5, len(t)), length=9 + rng.normal(0, 1, len(t)))
    q = w.StatisticsWidget()
    try:
        q.r_ready = {"lme4": True, "glmmTMB": True}
        q._set_table(table(6), "first.csv", unit="u", group="g")
        q.response.setCurrentText("area")
        q._analyse()
        assert q.last["audit"].n_rows == 48 and "area" in q.out.toPlainText()
        # another table: nothing of the first one is left to read or to fit
        q._set_table(table(5), "second.csv", unit="u", group="g")
        assert q.last is None and q.out.toPlainText().strip() == "" and not q.fit_btn.isEnabled()
        q._fit()
        assert not jobs and "Analyse first" in warned.pop()
        # a failed analysis leaves no earlier result
        q.response.setCurrentText("area")
        q._analyse()
        assert q.last is not None
        broken.append("length")
        q.response.setCurrentText("length")
        q._analyse()
        assert "failed" in warned.pop() and q.last is None and q.out.toPlainText().strip() == ""
        # Fit after a change of the choices: the panel is analysed again, so that the test and the model are of one outcome
        q.response.setCurrentText("area")
        q._analyse()
        broken.clear()
        q.response.setCurrentText("length")
        q._fit()
        assert q.analysed["response"] == "length"
        fn, done = jobs.pop()
        done(fn())
        assert fits == [(40, "length")] and "0.0123" in q.out.toPlainText()
        # a fit that ends after another table was opened is not shown with that table
        q._fit()
        fn, done = jobs.pop()
        res = fn()
        q._set_table(table(4), "third.csv", unit="u", group="g")
        q._analyse()
        done(res)
        assert "0.0123" not in q.out.toPlainText()
    finally:
        q.close()


def test_statistics_exposure_scope_and_gpq_are_visible(monkeypatch):
    import pandas as pd
    from qtpy.QtWidgets import QApplication
    from napari_hierscope._widget import StatisticsWidget
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(StatisticsWidget, "_check_r", lambda *a, **k: None)
    q = StatisticsWidget()
    try:
        df = pd.DataFrame([dict(unit=f"{g}{u}", group=g, image=f"{g}{u}_{s}",
                                count=(8+u+s+r)*(10 if g=="B" else 1), exposure=10 if g=="B" else 1)
                           for g in ("A","B") for u in range(4) for s in range(2) for r in range(3)])
        q._set_table(df,"rates.csv",unit="unit",group="group",subunit="image")
        q.response.setCurrentText("count");q.exposure.setCurrentText("exposure")
        q._analyse()
        assert q.last["test"]["p"] == 1.0
        text = q.out.toPlainText()
        assert "count/exposure" in text and "Scope: extrapolated" in text
        assert "95% GPQ" in text
        assert q._choice()["offset"] == "exposure"
    finally:
        q.close()
