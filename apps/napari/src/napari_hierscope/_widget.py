"""Dock widgets: "Quantify images" (settings, preview, project) and "Statistics" (unit-level analysis of a table).

All numbers come from hierscope (see _core.py). The widgets only collect settings, show results as napari layers
and keep a project folder that ``hierscope run config.yaml`` can reproduce without napari.
"""

from __future__ import annotations

import html
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from qtpy.QtCore import Qt
from qtpy.QtGui import QPixmap
from qtpy.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QSizePolicy, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox,
    QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget,
)

from hierscope import __version__ as HS_VERSION

from . import __version__ as PLUGIN_VERSION, _core

LOGO = Path(__file__).with_name("resources") / "symbol_96.png"


# ---------------------------------------------------------------- small helpers

RED, AMBER, GREEN = "#E0594F", "#C98A1B", "#3C9D63"  # readable on the dark and the light theme of napari


def header(title: str, subtitle: str) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(11, 6, 11, 0)
    logo = QLabel()
    if LOGO.exists():
        logo.setPixmap(QPixmap(str(LOGO)).scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    lay.addWidget(logo)
    text = QLabel(f"<b style='font-size:15px'>hierscope</b> · {html.escape(title)}<br>"
                  f"<span style='color:gray'>{html.escape(subtitle)} · napari-hierscope {PLUGIN_VERSION} "
                  f"(hierscope {HS_VERSION})</span>")
    text.setWordWrap(True)
    lay.addWidget(text, 1)
    return w


def combo(items, current=None) -> QComboBox:
    c = QComboBox()
    c.addItems([str(i) for i in items])
    if current is not None and str(current) in [str(i) for i in items]:
        c.setCurrentText(str(current))
    return c


def dspin(value=0.0, lo=0.0, hi=1e6, step=0.1, decimals=2) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    return s


def form(box: QWidget) -> QFormLayout:
    """A form whose text fields take the whole width (on macOS fields otherwise keep their hint size)."""
    f = QFormLayout(box)
    f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
    return f


def fit_rows(table: QTableWidget, min_rows=1, max_rows=8, stretch=(), scroll=()):
    """Make a table as tall as its rows (between min_rows and max_rows) and spread its columns over the width."""
    hh, vh = table.horizontalHeader(), table.verticalHeader()
    vh.setDefaultSectionSize(max(vh.defaultSectionSize(), QComboBox().sizeHint().height() + 4))
    for c in range(table.columnCount()):
        if scroll:  # fixed widths (the fields in the cells have no width of their own); a scroll bar when needed
            hh.setSectionResizeMode(c, QHeaderView.Interactive)
            table.setColumnWidth(c, scroll[c])
        else:
            hh.setSectionResizeMode(c, QHeaderView.Stretch if (not stretch or c in stretch) else QHeaderView.ResizeToContents)
    hh.setMinimumSectionSize(40)

    def fit(*_):
        n = max(min_rows, min(max_rows, table.rowCount()))
        bar = table.horizontalScrollBar().sizeHint().height() if scroll else 0
        table.setFixedHeight(hh.sizeHint().height() + n * vh.defaultSectionSize() + 2 * table.frameWidth() + 2 + bar)

    table.model().rowsInserted.connect(fit)
    table.model().rowsRemoved.connect(fit)
    fit()
    return table


def scrolled(inner: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    sa.setMinimumHeight(420)
    sa.setWidget(inner)
    return sa


def fmt(x, spec=".2f", missing="–") -> str:
    """Number formatted with spec, or a dash when it is missing (NaN or None)."""
    try:
        return missing if x is None or not np.isfinite(float(x)) else format(float(x), spec)
    except (TypeError, ValueError):
        return missing


def warn(parent, text: str):
    QMessageBox.warning(parent, "hierscope", text)


def open_folder(path):
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    elif sys.platform.startswith("win"):
        os.startfile(str(path))  # noqa: S606 (Windows only)
    else:
        subprocess.Popen(["xdg-open", str(path)])


def thread(fn, done, failed):
    """Run fn() in a napari worker thread and call done(result) or failed(exc) in the GUI thread."""
    from napari.qt.threading import create_worker
    w = create_worker(fn)
    w.returned.connect(done)
    w.errored.connect(failed)
    w.start()
    return w


# ---------------------------------------------------------------- Quantify images

class QuantifyWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.images = {}  # key -> {"meta": dict, "layers": [layer names]}
        self._raw = {}  # key -> (C, Z, Y, X) array as stored in the file, for re-ordering the display
        self._shown = {}  # key -> sequential mode currently shown
        self._worker = None
        self._chan_names = []  # channel names currently used by the masks
        self._file_names = None  # channel names in the file of the image opened last
        body = QWidget()
        root = QVBoxLayout(body)

        # 1 project
        box = QGroupBox("1 · Project folder (one per experiment)")
        f = form(box)
        row = QHBoxLayout()
        self.folder = QLineEdit()
        self.folder.setPlaceholderText("choose or create a folder")
        self.folder.editingFinished.connect(self._load_project)
        row.addWidget(self.folder, 1)
        b = QPushButton("Choose…")
        b.clicked.connect(self._choose_folder)
        row.addWidget(b)
        f.addRow("Folder", row)
        self.project_info = QLabel("The folder keeps the settings (config.yaml), the list of images (manifest.csv) and "
                                   "the results. Choosing an existing project loads its settings into the form.")
        self.project_info.setWordWrap(True)
        self.project_info.setStyleSheet("color: gray")
        f.addRow(self.project_info)
        root.addWidget(box)

        # 2 image
        box = QGroupBox("2 · Image")
        f = form(box)
        row = QHBoxLayout()
        self.image = QComboBox()
        self.image.currentIndexChanged.connect(self._image_changed)
        row.addWidget(self.image, 1)
        b = QPushButton("Open…")
        b.clicked.connect(self._open)
        row.addWidget(b)
        f.addRow("Stack", row)
        self.info = QLabel("Open a stack (OME-TIFF, ImageJ TIFF, LSM, LIF) or File ▸ Open Sample ▸ hierscope. "
                           "Files with several images (LIF) let you choose the scenes.")
        self.info.setWordWrap(True)
        f.addRow(self.info)
        root.addWidget(box)

        # 3 acquisition
        box = QGroupBox("3 · Channels and microscope")
        f = form(box)
        self.channels = QLineEdit()
        self.channels.setToolTip("One name per channel in acquisition order, separated by commas")
        self.channels.editingFinished.connect(self._channels_changed)
        f.addRow("Channel names", self.channels)
        self.voxel = QLineEdit()
        self.voxel.setToolTip("Voxel size z, y, x in microns")
        f.addRow("Voxel z, y, x (µm)", self.voxel)
        self.bit_depth = QSpinBox()
        self.bit_depth.setRange(0, 32)
        self.bit_depth.setSpecialValueText("auto")
        self.bit_depth.setToolTip("Bits per pixel of the camera/detector (8, 12, 16): filled from the file when it is "
                                  "stored there; 'auto' guesses it from the brightest pixel. Used by Normalise = bitdepth.")
        f.addRow("Bit depth", self.bit_depth)
        self.sequential = combo(_core.SEQUENTIAL_MODES)
        self.sequential.setToolTip("frame: channels and z planes were saved interleaved (frame-sequential); "
                                   "auto: decide from z continuity")
        f.addRow("Sequential mode", self.sequential)
        row = QHBoxLayout()
        b = QPushButton("Check channel / z order")
        b.setToolTip("Some confocal readers interleave channels and z planes (frame-sequential acquisition). "
                     "Compares how continuous the planes are as read and re-ordered.")
        b.clicked.connect(self._check_order)
        row.addWidget(b)
        row.addStretch(1)
        f.addRow(row)
        self.sequential.currentTextChanged.connect(lambda *_: self._show_in_order())
        self.normalize = combo(_core.NORMALIZE_MODES)
        self.normalize.setToolTip("bitdepth keeps intensities comparable between images")
        f.addRow("Normalise", self.normalize)
        self.order_info = QLabel("")
        self.order_info.setWordWrap(True)
        self.order_info.setTextFormat(Qt.RichText)
        self.order_info.setMinimumWidth(50)
        self.order_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.order_info.hide()
        f.addRow(self.order_info)
        root.addWidget(box)

        # 4 tissue
        box = QGroupBox("4 · Tissue mask (where cells can be)")
        f = form(box)
        self.t_channel = QComboBox()
        self.t_channel.setSizeAdjustPolicy(QComboBox.AdjustToContents)  # filled later with the channel names
        f.addRow("Channel", self.t_channel)
        self.t_method = combo(_core.THRESHOLD_METHODS[:-1], "triangle")
        f.addRow("Threshold", self.t_method)
        self.t_smooth = dspin(2.0)
        f.addRow("Smoothing (µm)", self.t_smooth)
        self.t_min = dspin(50.0, step=10, decimals=1)
        f.addRow("Smallest piece (µm³)", self.t_min)
        self.t_fill = QCheckBox("Fill holes in each plane")
        self.t_fill.setChecked(True)
        f.addRow(self.t_fill)
        root.addWidget(box)

        # 5 masks
        box = QGroupBox("5 · Channel masks (a threshold for each channel)")
        v = QVBoxLayout(box)
        hint = QLabel("Each row turns one channel into a binary mask. Objects (step 6) are built from these masks.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        v.addWidget(hint)
        self.masks = QTableWidget(0, 6)
        self.masks.setHorizontalHeaderLabels(["Mask", "Channel", "Threshold", "Factor", "In tissue", "Bkg σ µm"])
        self.masks.horizontalHeaderItem(3).setToolTip("Multiplies the threshold; with method 'fixed' it is the value")
        self.masks.horizontalHeaderItem(5).setToolTip("Subtract a Gaussian background of this width first (0 = none)")
        self.masks.verticalHeader().hide()
        fit_rows(self.masks, 3, 8, stretch=(0, 1, 2, 3, 5))
        v.addWidget(self.masks)
        root.addWidget(box)

        # 6 objects
        box = QGroupBox("6 · Objects (rules that combine the masks)")
        v = QVBoxLayout(box)
        hint = QLabel("A rule combines masks with & (and), | (or) and ~ (not), e.g. <code>Nucleus &amp; PFF</code>; "
                      "each connected piece is one object.")
        hint.setWordWrap(True)
        v.addWidget(hint)
        self.objects = QTableWidget(0, 4)
        self.objects.setHorizontalHeaderLabels(["Name", "Rule", "Smallest (µm³)", "Measure channels"])
        self.objects.verticalHeader().hide()
        fit_rows(self.objects, 2, 8, stretch=(0, 1, 3))
        v.addWidget(self.objects)
        row = QHBoxLayout()
        for text, fn in (("Add object", self._add_object), ("Remove", self._remove_object)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        root.addWidget(box)

        # 7 colocalisation and distances
        box = QGroupBox("7 · Colocalisation and distances (optional)")
        v = QVBoxLayout(box)
        v.addWidget(QLabel("<b>Colocalisation</b> of two channels inside the tissue (Pearson, Manders, Costes test)"))
        self.coloc = QTableWidget(0, 4)
        self.coloc.setHorizontalHeaderLabels(["Channel A", "Channel B", "Permutations", "Above threshold"])
        self.coloc.horizontalHeaderItem(3).setToolTip("Manders coefficients over the pixels above the other channel's "
                                                      "threshold (thresholded denominator)")
        self.coloc.verticalHeader().hide()
        fit_rows(self.coloc, 1, 6)
        v.addWidget(self.coloc)
        row = QHBoxLayout()
        for text, fn in (("Add pair", self._add_coloc), ("Remove", lambda: self._remove_rows(self.coloc))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        lab = QLabel("<b>Distances</b> from each event object to the nearest target object, compared with a null. "
                     "<i>weighted</i>: null points follow a reference channel of the same population (recommended); "
                     "<i>displacement</i>: D(R), with R given or one eighth of the density scale of a channel; "
                     "<i>uniform</i>: only for a homogeneous density.")
        lab.setWordWrap(True)
        v.addWidget(lab)
        self.spatial = QTableWidget(0, 7)
        self.spatial.setHorizontalHeaderLabels(["Events", "Targets", "Distance", "Null", "Channel", "R (µm)", "Null sets"])
        self.spatial.verticalHeader().hide()
        fit_rows(self.spatial, 1, 6, scroll=(145, 145, 100, 115, 100, 95, 95))
        v.addWidget(self.spatial)
        row = QHBoxLayout()
        for text, fn in (("Add distance", self._add_spatial), ("Remove", lambda: self._remove_rows(self.spatial))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        root.addWidget(box)

        # 8 preview
        box = QGroupBox("8 · Preview on this image")
        f = form(box)
        zr = QHBoxLayout()
        self.z0, self.z1 = QSpinBox(), QSpinBox()
        self.z0.setRange(1, 100000)
        self.z1.setRange(1, 100000)
        for s_ in (self.z0, self.z1):
            s_.setMinimumWidth(70)
            zr.addWidget(s_)
        self.z_of = QLabel("")
        zr.addWidget(self.z_of)
        zr.addStretch(1)
        f.addRow("z-planes", zr)
        self.use_rect = QCheckBox("Only inside a rectangle")
        self.use_rect.setToolTip("Draw a rectangle in a Shapes layer, select that layer, then preview or add the image")
        f.addRow(self.use_rect)
        self.preview_btn = QPushButton("Preview masks and objects")
        self.preview_btn.setToolTip("Adds the objects (and hidden mask layers) on top of the image and counts them")
        self.preview_btn.clicked.connect(self._preview)
        f.addRow(self.preview_btn)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f.addRow(self.result)
        root.addWidget(box)

        # 9 add images
        box = QGroupBox("9 · Add images to the project")
        f = form(box)
        self.image_id, self.group, self.animal = QLineEdit(), QLineEdit(), QLineEdit()
        self.group.setPlaceholderText("e.g. control or PD")
        self.animal.setPlaceholderText("animal or donor ID (the experimental unit)")
        f.addRow("Image ID", self.image_id)
        f.addRow("Group", self.group)
        f.addRow("Animal", self.animal)
        row = QHBoxLayout()
        b = QPushButton("Add this image")
        b.clicked.connect(self._add_to_project)
        row.addWidget(b)
        b = QPushButton("Remove selected")
        b.clicked.connect(self._remove_from_project)
        row.addWidget(b)
        f.addRow(row)
        self.manifest = QTableWidget(0, 4)
        self.manifest.setHorizontalHeaderLabels(["Image", "Group", "Animal", "File"])
        self.manifest.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.manifest.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.manifest.verticalHeader().hide()
        fit_rows(self.manifest, 3, 12, stretch=(0, 3))
        f.addRow(self.manifest)
        root.addWidget(box)

        # 10 run
        box = QGroupBox("10 · Run all images and compare groups")
        f = form(box)
        row = QHBoxLayout()
        self.run_btn = QPushButton("Save settings and run all images")
        self.run_btn.clicked.connect(self._run_project)
        row.addWidget(self.run_btn)
        b = QPushButton("Show folder")
        b.clicked.connect(lambda: self.folder.text() and open_folder(self.folder.text()))
        row.addWidget(b)
        f.addRow(row)
        self.to_stats_btn = QPushButton("Analyse the results in Statistics →")
        self.to_stats_btn.setToolTip("Opens results/fov.csv of this project in the Statistics panel, with the animal "
                                     "as the experimental unit and the image as subunit")
        self.to_stats_btn.clicked.connect(self._to_statistics)
        f.addRow(self.to_stats_btn)
        self.status = QLabel("`hierscope run config.yaml` in the project folder reproduces the tables without napari.")
        self.status.setWordWrap(True)
        f.addRow(self.status)
        root.addWidget(box)

        # advanced: the configuration as YAML
        self.yaml_toggle = QPushButton("Advanced: settings as YAML ▸")
        self.yaml_toggle.setFlat(True)
        self.yaml_toggle.setStyleSheet("text-align: left")
        self.yaml_toggle.clicked.connect(self._toggle_yaml)
        root.addWidget(self.yaml_toggle)
        self.yaml_box = QGroupBox("")
        v = QVBoxLayout(self.yaml_box)
        lab = QLabel("The form above is saved as this hierscope configuration. Edit the text only for options without "
                     "a field (Cellpose masks, object tolerances, cross-K radii, …) and tick the box.")
        lab.setWordWrap(True)
        lab.setStyleSheet("color: gray")
        v.addWidget(lab)
        self.use_yaml = QCheckBox("Use the text below instead of the form")
        v.addWidget(self.use_yaml)
        self.yaml = QPlainTextEdit()
        self.yaml.setMinimumHeight(140)
        self.yaml.setStyleSheet("font-family: Menlo, Consolas, monospace; font-size: 11px")
        v.addWidget(self.yaml)
        b = QPushButton("Copy form into text")
        b.clicked.connect(self._copy_form)
        v.addWidget(b)
        self.yaml_box.hide()
        root.addWidget(self.yaml_box)
        root.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(header("Quantify images", "settings are saved as a hierscope project"))  # does not scroll
        outer.addWidget(scrolled(body))
        self.setMinimumWidth(max(430, body.minimumSizeHint().width() + 24))

        self.viewer.layers.events.inserted.connect(lambda e: self._refresh_images())
        self.viewer.layers.events.removed.connect(lambda e: self._refresh_images())
        self._refresh_images()

    # ---- images in the viewer
    def _refresh_images(self):
        found = {}
        for layer in self.viewer.layers:
            md = getattr(layer, "metadata", {}).get("hierscope") if hasattr(layer, "metadata") else None
            if not md or layer.__class__.__name__ != "Image":
                continue
            key = md.get("key") or md.get("path") or "synthetic"
            found.setdefault(key, {"meta": md, "layers": []})["layers"].append(layer.name)
        cur = self.image.currentData()
        new = [key for key in found if key not in self.images]
        if new:  # the image just opened is the one on screen, so it is the one to preview and to add to the project
            cur = None
        self.images = found
        self.image.blockSignals(True)
        self.image.clear()
        for key in found:
            md = found[key]["meta"]
            label = Path(_core.split_key(key)[0]).name if key != "synthetic" else "synthetic sample"
            if md.get("scene_name") and _core.split_key(key)[1] is not None:
                label += f" [{md['scene_name']}]"
            self.image.addItem(label, key)
        if new or cur in found:
            self.image.setCurrentIndex(list(found).index(new[-1] if new else cur))
        self.image.blockSignals(False)
        if found and cur not in found:
            self._image_changed()
        elif cur in found:
            self._show_in_order()  # channel layers of the current image may still be arriving

    def _image_changed(self, *_):
        key = self.image.currentData()
        if key not in self.images:
            return
        self._show_only(key)
        self.result.setText("")  # the last preview belongs to another image
        md = self.images[key]["meta"]
        names = md.get("channel_names") or []
        # channel names, masks and objects belong to the experiment: keep them when the new image has as many
        # channels; take the names of the file only for the first image or a different number of channels
        if len(self._chan_names) != len(names):
            self.channels.setText(", ".join(names))
        kept = self._names()
        differ = names != kept and names != self._file_names  # not after a renaming by the user in the same experiment
        self._file_names = list(names)
        self.voxel.setText(", ".join(f"{v:g}" for v in md.get("voxel_size_um", (1, 1, 1))))
        self.info.setText(f"{len(names)} channels ({', '.join(names)}); voxel {self.voxel.text()} µm"
                          + ("" if md.get("voxel_known", True) else " — <b>not in the file</b>: enter the real size")
                          + (f"; {md['bit_depth']}-bit" if md.get("bit_depth") else "")
                          + f"; {md.get('format', '')}"
                          + (f"<br><span style='color:{AMBER}'><b>Check the channel names</b> (step 3): the settings use "
                             f"{html.escape(', '.join(kept))} for these channels, in this order.</span>" if differ else ""))
        self.image_id.setText(_core.image_id_from_key(key, md.get("scene_name")) if key != "synthetic" else "synthetic")
        self._set_planes(key)
        bd = md.get("bit_depth")
        self.bit_depth.setValue(int(bd) if bd and 8 <= int(bd) <= 32 else 0)
        self._order_msg("")
        self._channels_changed()
        # the sequential mode belongs to the microscope, not to one image: keep it and show the new image in that order
        self._show_in_order()

    def _stem(self, key):
        """Start of the names of the label layers of one image."""
        scene = self.images.get(key, {}).get("meta", {}).get("scene_name")
        return _core.image_id_from_key(key, scene) if key != "synthetic" else "synthetic"

    def _show_only(self, key):
        """Show the layers of this image and hide those of the others, so that the panel and the screen agree."""
        for k, im in self.images.items():
            stem = self._stem(k)
            for lay in self.viewer.layers:
                if lay.name in im["layers"]:
                    lay.visible = k == key
                elif lay.name.startswith(f"{stem} · ") and lay.__class__.__name__ == "Labels":
                    lay.visible = k == key and lay.name.startswith(f"{stem} · objects ")

    def _set_planes(self, key):
        """z-planes 1 to N of the image (N from its layers; a frame-sequential stack keeps N)."""
        n = 0
        for name in self.images.get(key, {}).get("layers", []):
            if name in self.viewer.layers:
                shape = self.viewer.layers[name].data.shape
                n = max(n, int(shape[-3]) if len(shape) >= 3 else 1)
        n = n or 100000
        for s_ in (self.z0, self.z1):
            s_.setRange(1, n)
        self.z0.setValue(1)
        self.z1.setValue(n)
        self.z_of.setText(f"of {n} (all)" if n < 100000 else "")

    # ---- channel / z order
    def _order_msg(self, text):
        self.order_info.setText(text)
        self.order_info.setVisible(bool(text))

    def _raw_stack(self, key):
        if key not in self._raw:
            if key == "synthetic":
                self._raw[key] = np.stack([np.asarray(self.viewer.layers[n].data) for n in self.images[key]["layers"]])
            else:
                self._raw[key], _ = _core.read_for_display(*_core.split_key(key))
        return self._raw[key]

    def _check_order(self):
        key = self.image.currentData()
        if key not in self.images:
            warn(self, "Open a stack first.")
            return
        raw = self._raw_stack(key)
        s = _core.check_order(raw)
        if not np.isfinite(s["none"]):
            self._order_msg("One channel or one plane only: nothing to re-order.")
            return
        verdict = ("<b>uncertain</b>: compare the two orders by eye (switch Sequential mode) before deciding"
                   if s["uncertain"] else
                   "<b>frame-sequential</b>: channels and planes were interleaved; re-ordered"
                   if s["suggested"] == "frame" else "<b>stored correctly</b>; no re-ordering")
        self._order_msg(f"z continuity as read {s['none']:.2f}, re-ordered {s['frame']:.2f}: {verdict}. "
                                "The image shows the chosen order, and the analysis uses the same order.")
        if not s["uncertain"]:
            self.sequential.setCurrentText(s["suggested"])

    def _show_in_order(self):
        """Show the stack in the order the analysis will use (none, frame, or auto)."""
        key = self.image.currentData()
        if key not in self.images:
            return
        mode = self.sequential.currentText()
        if mode == "none" and self._shown.get(key, "none") == "none":  # shown as stored: no need to read the file again
            return
        try:
            raw = self._raw_stack(key)
        except OSError as exc:  # moved, deleted or on a disk that is no longer connected
            self._order_msg(f"The file cannot be read again: {html.escape(str(exc))}")
            return
        names = self.images[key]["layers"]
        if len(names) < raw.shape[0]:  # napari adds the channel layers one by one: wait for all of them
            return
        arr, used = _core.in_order(raw, mode)
        if self._shown.get(key, "none") == used:
            return
        for i, name in enumerate(names[: arr.shape[0]]):
            self.viewer.layers[name].data = arr[i]
        self._shown[key] = used
        if mode == "auto":
            self._order_msg(f"auto: shown and analysed as '{used}'.")

    def _channels_changed(self):
        """Channel names edited (or the first image opened): rename them everywhere, or start new masks."""
        names = self._names()
        old = list(self._chan_names)
        if names == old:
            return
        self._chan_names = list(names)
        rename = dict(zip(old, names)) if old and len(old) == len(names) else None

        def refill(c, items, cur):
            c.blockSignals(True)
            c.clear()
            c.addItems(items)
            if cur in items:
                c.setCurrentText(cur)
            c.blockSignals(False)

        refill(self.t_channel, names, (rename or {}).get(self.t_channel.currentText(), names[0] if names else ""))
        if rename and self.masks.rowCount():
            for r in range(self.masks.rowCount()):
                it = self.masks.item(r, 0)
                if it is not None and it.text() in rename and it.text() not in names:
                    it.setText(rename[it.text()])  # a mask still named after its channel follows the new name
                c = self.masks.cellWidget(r, 1)
                refill(c, names, rename.get(c.currentText(), c.currentText()))
            for table, cols, extra in ((self.coloc, (0, 1), []), (self.spatial, (4,), ["(none)"])):
                for r in range(table.rowCount()):
                    for col in cols:
                        c = table.cellWidget(r, col)
                        refill(c, extra + names, rename.get(c.currentText(), c.currentText()))
        else:
            self.masks.setRowCount(0)
            for n in names:
                self._add_mask_row(n, n)
            self._refresh_channel_combos()
        try:
            self.yaml.setPlainText(_core.dump_config(self._form_config()))
        except ValueError:  # e.g. voxel size not entered yet
            pass

    def _add_mask_row(self, name, channel, method="otsu", factor=1.0, within=True, sigma=0.0):
        r = self.masks.rowCount()
        self.masks.insertRow(r)
        self.masks.setItem(r, 0, QTableWidgetItem(name))
        self.masks.setCellWidget(r, 1, combo(self._names(), channel))
        self.masks.setCellWidget(r, 2, combo(_core.THRESHOLD_METHODS, method))
        self.masks.setCellWidget(r, 3, dspin(factor, 0, 1e6, 0.05, 3))
        c = QCheckBox()
        c.setChecked(within)
        self.masks.setCellWidget(r, 4, c)
        self.masks.setCellWidget(r, 5, dspin(sigma, 0, 1000, 1, 1))

    def _add_object(self):
        r = self.objects.rowCount()
        self.objects.insertRow(r)
        names = self._names()
        for i, val in enumerate((f"object{r + 1}", " & ".join(names[1:3] or names[:1]), "5", "")):
            self.objects.setItem(r, i, QTableWidgetItem(val))

    def _remove_object(self):
        for r in sorted({i.row() for i in self.objects.selectedIndexes()}, reverse=True):
            self.objects.removeRow(r)

    # ---- colocalisation and distances
    @staticmethod
    def _remove_rows(table):
        for r in sorted({i.row() for i in table.selectedIndexes()}, reverse=True):
            table.removeRow(r)

    def _object_names(self):
        return [self.objects.item(r, 0).text().strip() for r in range(self.objects.rowCount())
                if self.objects.item(r, 0) and self.objects.item(r, 0).text().strip()]

    def _add_coloc(self, a=None, b=None, n_perm=200, above=False):
        names = self._names()
        r = self.coloc.rowCount()
        self.coloc.insertRow(r)
        self.coloc.setCellWidget(r, 0, combo(names, a or (names[1] if len(names) > 1 else None)))
        self.coloc.setCellWidget(r, 1, combo(names, b or (names[2] if len(names) > 2 else None)))
        sp = QSpinBox()
        sp.setRange(0, 100000)
        sp.setValue(int(n_perm))
        sp.setToolTip("Block permutations for the Costes test (0 = no test)")
        self.coloc.setCellWidget(r, 2, sp)
        c = QCheckBox()
        c.setChecked(bool(above))
        c.setToolTip("Manders coefficients over the voxels above both thresholds instead of all tissue voxels")
        self.coloc.setCellWidget(r, 3, c)

    def _add_spatial(self, events=None, targets=None, distance="centroid", null="weighted", channel=None,
                     radius=0.0, n_sets=199):
        objs = self._object_names()
        r = self.spatial.rowCount()
        self.spatial.insertRow(r)
        for col, val, default in ((0, events, objs[:1]), (1, targets, objs[1:2] or objs[:1])):
            c = combo(objs, val or (default[0] if default else None))
            c.setEditable(True)
            if val and val not in objs:
                c.setCurrentText(val)
            self.spatial.setCellWidget(r, col, c)
        self.spatial.setCellWidget(r, 2, combo(("centroid", "surface"), distance))
        self.spatial.setCellWidget(r, 3, combo(("weighted", "displacement", "uniform"), null))
        self.spatial.setCellWidget(r, 4, combo(["(none)"] + self._names(), channel or "(none)"))
        self.spatial.setCellWidget(r, 5, dspin(float(radius or 0), 0, 1e4, 0.5, 2))
        sp = QSpinBox()
        sp.setRange(1, 100000)
        sp.setValue(int(n_sets))
        self.spatial.setCellWidget(r, 6, sp)

    def _refresh_channel_combos(self):
        names = self._names()
        for table, cols, extra in ((self.coloc, (0, 1), []), (self.spatial, (4,), ["(none)"])):
            for r in range(table.rowCount()):
                for col in cols:
                    c = table.cellWidget(r, col)
                    cur = c.currentText()
                    c.blockSignals(True)
                    c.clear()
                    c.addItems(extra + names)
                    if cur in extra + names:
                        c.setCurrentText(cur)
                    c.blockSignals(False)

    def _coloc_config(self) -> list:
        out = []
        for r in range(self.coloc.rowCount()):
            cc = {"a": self.coloc.cellWidget(r, 0).currentText(), "b": self.coloc.cellWidget(r, 1).currentText(),
                  "n_perm": self.coloc.cellWidget(r, 2).value()}
            if cc["a"] == cc["b"]:
                raise ValueError(f"Colocalisation row {r + 1}: choose two different channels")
            if self.coloc.cellWidget(r, 3).isChecked():
                cc["thresholded_denominator"] = True
            out.append(cc)
        return out

    def _spatial_config(self) -> list:
        out = []
        for r in range(self.spatial.rowCount()):
            w = lambda c: self.spatial.cellWidget(r, c)  # noqa: E731
            sc = {"events": w(0).currentText().strip(), "targets": w(1).currentText().strip(),
                  "distance": w(2).currentText(), "n_sets": w(6).value()}
            null, ch, radius = w(3).currentText(), w(4).currentText(), w(5).value()
            ch = None if ch == "(none)" else ch
            if null == "weighted":
                if not ch:
                    raise ValueError(f"Distance row {r + 1}: the weighted null needs a reference channel")
                sc["null_weight_channel"] = ch
            elif null == "displacement":
                sc["null"] = "displacement"  # chosen explicitly: exploratory (see the spatial table's null_status column)
                if radius > 0:
                    sc["shift_radius_um"] = radius
                elif ch:
                    sc["density_channel"] = ch
                else:
                    raise ValueError(f"Distance row {r + 1}: the displacement null needs R or a channel")
            else:
                sc["null"] = "uniform"
            out.append(sc)
        return out

    # ---- configuration -> form (when a project is loaded)
    def _apply_config(self, cfg: dict) -> list:
        """Fill the form from a configuration; returns the settings the form cannot show."""
        extra = []
        acq = cfg.get("acquisition") or {}
        names = [str(n) for n in acq.get("channels") or []]
        self.channels.setText(", ".join(names))
        self._chan_names = list(names)
        if acq.get("voxel_size_um"):
            self.voxel.setText(", ".join(f"{float(v):g}" for v in acq["voxel_size_um"]))
        self.bit_depth.setValue(int(acq.get("bit_depth") or 0))
        self.sequential.setCurrentText(acq.get("sequential_mode", "none"))
        pre = cfg.get("preprocess") or {}
        self.normalize.setCurrentText(pre.get("normalize", "bitdepth"))
        sig = pre.get("background_sigma_um") or {}
        t = cfg.get("tissue") or {}
        self.t_channel.clear()
        self.t_channel.addItems(names)
        self.t_channel.setCurrentText(str(t.get("channel", names[0] if names else "")))
        self.t_method.setCurrentText(t.get("method", "triangle"))
        self.t_smooth.setValue(float(t.get("smooth_um", 2.0)))
        self.t_min.setValue(float(t.get("min_object_um3", 50.0)))
        self.t_fill.setChecked(bool(t.get("fill_holes", True)))
        self.masks.setRowCount(0)
        known = {"channel", "method", "factor", "value", "q", "within_tissue"}
        for m, mc in (cfg.get("masks") or {}).items():
            method = mc.get("method", "otsu")
            if method not in _core.THRESHOLD_METHODS or set(mc) - known:
                extra.append(f"mask {m}")
            num = mc.get("value") if method == "fixed" else mc.get("q", 99.0) if method == "percentile" \
                else mc.get("factor", 1.0)
            self._add_mask_row(m, mc.get("channel"), method if method in _core.THRESHOLD_METHODS else "otsu",
                               float(num or 0), bool(mc.get("within_tissue", True)), float(sig.get(mc.get("channel"), 0)))
        self.objects.setRowCount(0)
        for o, oc in (cfg.get("objects") or {}).items():
            if set(oc) - {"rule", "min_volume_um3", "measure_channels"}:
                extra.append(f"object {o}")
            r = self.objects.rowCount()
            self.objects.insertRow(r)
            for i, val in enumerate((o, oc.get("rule", ""), f"{float(oc.get('min_volume_um3', 0)):g}",
                                     ", ".join(oc.get("measure_channels") or []))):
                self.objects.setItem(r, i, QTableWidgetItem(val))
        self.coloc.setRowCount(0)
        for cc in cfg.get("coloc") or []:
            if set(cc) - {"a", "b", "n_perm", "thresholded_denominator"}:
                extra.append(f"colocalisation {cc.get('a')}–{cc.get('b')}")
            self._add_coloc(cc.get("a"), cc.get("b"), cc.get("n_perm", 200), cc.get("thresholded_denominator", False))
        self.spatial.setRowCount(0)
        for sc in cfg.get("spatial") or []:
            if set(sc) - {"events", "targets", "distance", "n_sets", "null", "null_weight_channel",
                          "shift_radius_um", "density_channel"}:
                extra.append(f"distance {sc.get('events')}→{sc.get('targets')}")
            try:  # the rule of the pipeline: no null is chosen for the user (D(R) is exploratory)
                from hierscope.pipeline import spatial_null

                null = spatial_null(sc)
            except ValueError:
                extra.append(f"distance {sc.get('events')}→{sc.get('targets')} without a null "
                             "(choose weighted, displacement or uniform)")
                null = "weighted"
            self._add_spatial(sc.get("events"), sc.get("targets"), sc.get("distance", "centroid"), null,
                              sc.get("null_weight_channel") or sc.get("density_channel"),
                              sc.get("shift_radius_um", 0.0), sc.get("n_sets", 199))
        return extra

    def _toggle_yaml(self):
        show = not self.yaml_box.isVisible()
        self.yaml_box.setVisible(show)
        self.yaml_toggle.setText("Advanced: settings as YAML " + ("▾" if show else "▸"))

    def _copy_form(self):
        try:
            self.yaml.setPlainText(_core.dump_config(self._form_config()))
        except ValueError as exc:
            warn(self, str(exc))

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open a stack", "", "Stacks (*.tif *.tiff *.btf *.lsm *.lif *.czi)")
        if path:
            self.viewer.open(path, plugin="napari-hierscope")

    # ---- configuration
    def _names(self):
        return [n.strip() for n in self.channels.text().split(",") if n.strip()]

    def _form_config(self) -> dict:
        names = self._names()
        try:
            vox = [float(v) for v in self.voxel.text().replace(";", ",").split(",")]
            assert len(vox) == 3 and all(v > 0 for v in vox)
        except (ValueError, AssertionError):
            raise ValueError("Voxel size: three positive numbers z, y, x in microns") from None
        if 0 < self.bit_depth.value() < 8:
            raise ValueError("Bit depth: 8 to 32 bits per pixel (e.g. 8, 12 or 16), or 'auto' (0).")
        cfg = _core.default_config(names, vox, self.bit_depth.value() or None)
        cfg["acquisition"]["sequential_mode"] = self.sequential.currentText()
        cfg["preprocess"]["normalize"] = self.normalize.currentText()
        cfg["tissue"] = {"channel": self.t_channel.currentText(), "method": self.t_method.currentText(),
                         "smooth_um": self.t_smooth.value(), "min_object_um3": self.t_min.value(),
                         "fill_holes": self.t_fill.isChecked()}
        masks, sig = {}, {}
        for r in range(self.masks.rowCount()):
            name = self.masks.item(r, 0).text().strip()
            ch = self.masks.cellWidget(r, 1).currentText()
            method = self.masks.cellWidget(r, 2).currentText()
            num = self.masks.cellWidget(r, 3).value()
            m = {"channel": ch, "method": method, "within_tissue": self.masks.cellWidget(r, 4).isChecked()}
            if method == "fixed":
                m["value"] = num
            elif method == "percentile":
                m["q"] = num if num > 1 else 99.0
            else:
                m["factor"] = num
            masks[name] = m
            s = self.masks.cellWidget(r, 5).value()
            if s > 0:
                sig[ch] = s
        cfg["masks"] = masks
        cfg["preprocess"]["background_sigma_um"] = sig
        objs = {}
        for r in range(self.objects.rowCount()):
            get = lambda c: (self.objects.item(r, c).text().strip() if self.objects.item(r, c) else "")  # noqa: E731
            if not get(0) or not get(1):
                continue
            o = {"rule": get(1), "min_volume_um3": float(get(2) or 0)}
            if get(3):
                o["measure_channels"] = [c.strip() for c in get(3).split(",") if c.strip()]
            objs[get(0)] = o
        cfg["objects"] = objs
        cfg["coloc"] = self._coloc_config()
        cfg["spatial"] = self._spatial_config()
        cfg["design"]["reference"] = None
        return cfg

    def config(self) -> dict:
        if self.use_yaml.isChecked():
            return _core.parse_config(self.yaml.toPlainText())
        cfg = self._form_config()
        _core.check_config(cfg)
        self.yaml.setPlainText(_core.dump_config(cfg))
        return cfg

    # ---- data of the current image
    def _stack(self, cfg):
        """(C, Z, Y, X) array, metadata and offset (z, y, x) of the region to analyse."""
        key = self.image.currentData()
        if key not in self.images:
            raise ValueError("Open a stack first.")
        if key == "synthetic":
            arr, _ = _core.in_order(self._raw_stack(key), cfg["acquisition"]["sequential_mode"])
            meta = dict(self.images[key]["meta"])
            meta["voxel_size_um"] = tuple(cfg["acquisition"]["voxel_size_um"])
            meta["channel_names"] = cfg["acquisition"]["channels"]
        else:
            path, scene = _core.split_key(key)
            arr, meta = _core.load_for_analysis(path, cfg, scene)
        # the form counts planes from 1 to N and includes both ends (as Fiji does); crop takes a Python range
        z = (self.z0.value() - 1, min(self.z1.value(), arr.shape[1]))
        if z[1] <= z[0]:
            raise ValueError(f"z-planes: 'to' must not be smaller than 'from' (the stack has {arr.shape[1]} planes).")
        y = x = None
        if self.use_rect.isChecked():
            shp = self.viewer.layers.selection.active
            if shp is None or shp.__class__.__name__ != "Shapes" or not len(shp.data):
                raise ValueError("Select a Shapes layer with a rectangle, or untick 'Only inside the rectangle'.")
            world = np.array([shp.data_to_world(v) for v in np.asarray(shp.data[0])])
            vox = np.asarray(meta["voxel_size_um"], float)
            yx = world[:, -2:] / vox[-2:]
            y = (int(np.floor(yx[:, 0].min())), int(np.ceil(yx[:, 0].max())))
            x = (int(np.floor(yx[:, 1].min())), int(np.ceil(yx[:, 1].max())))
        part = _core.crop(arr, z, y, x)
        offset = (z[0], (y or (0, 0))[0], (x or (0, 0))[0])
        cropped = part.shape != arr.shape
        return part, meta, offset, cropped, key

    # ---- preview
    def _preview(self):
        try:
            cfg = self.config()
            arr, meta, offset, _, key = self._stack(cfg)
        except Exception as exc:  # show every input problem as a message
            warn(self, str(exc))
            return
        self.preview_btn.setEnabled(False)
        self.result.setText("Computing …")

        def done(pv):
            self.preview_btn.setEnabled(True)
            vox = tuple(float(v) for v in meta["voxel_size_um"])
            tr = tuple(o * v for o, v in zip(offset, vox))
            stem = self._stem(key)
            self._labels(f"{stem} · tissue", pv["tissue"].astype(np.uint8), vox, tr, opacity=0.2, visible=False)
            for m, mask in pv["masks"].items():
                self._labels(f"{stem} · mask {m}", mask.astype(np.uint8), vox, tr, opacity=0.35, visible=False)
            for o, lab in pv["objects"].items():
                self._labels(f"{stem} · objects {o}", lab, vox, tr, opacity=0.6, visible=True)
            n = ", ".join(f"<b>{o}</b>: {int(lab.max())} objects" for o, lab in pv["objects"].items()) or "no object rule yet"
            thr = ", ".join(f"{m} {t:.3g}" for m, t in pv["thresholds"].items())
            tissue = pv["tissue"].sum() * float(np.prod(vox)) / 1e9
            self.result.setText(f"{n}. Tissue {tissue:.3g} mm³. Thresholds (normalised): {thr}."
                                "<br><span style='color:gray'>Masks are hidden layers; show them in the layer list. "
                                "Painting on them changes the display only: the numbers come from the settings, "
                                "so that config.yaml reproduces them.</span>")

        def failed(exc):
            self.preview_btn.setEnabled(True)
            self.result.setText("")
            warn(self, f"Preview failed: {exc}")

        self._worker = thread(lambda: _core.preview(arr, meta, cfg), done, failed)

    def _labels(self, name, data, scale, translate, opacity, visible):
        if name in self.viewer.layers:
            lay = self.viewer.layers[name]
            lay.data = data
            lay.scale, lay.translate = scale, translate
        else:
            self.viewer.add_labels(data, name=name, scale=scale, translate=translate, opacity=opacity, visible=visible)

    # ---- project
    def _project(self):
        if not self.folder.text().strip():
            raise ValueError("Choose a project folder first.")
        return _core.Project(self.folder.text().strip())

    def _choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Project folder")
        if d:
            self.folder.setText(d)
            self._load_project()

    def _load_project(self):
        try:
            prj = self._project()
        except ValueError:
            return
        cfg = prj.config()
        if cfg:
            self.yaml.setPlainText(_core.dump_config(cfg))
            try:
                extra = self._apply_config(cfg)
            except Exception as exc:  # a configuration the form cannot read
                extra = [f"({exc})"]
            if extra:
                self.use_yaml.setChecked(True)
                if not self.yaml_box.isVisible():
                    self._toggle_yaml()
                self.project_info.setText("Settings loaded. Some of them have no field in the form ("
                                          + ", ".join(extra) + "), so the YAML text at the bottom is used.")
            else:
                self.use_yaml.setChecked(False)
                self.project_info.setText(f"Settings of this project loaded into the form; "
                                          f"{len(prj.manifest())} images in the project.")
        else:
            self.project_info.setText("New project: the settings are saved here when you add an image or run.")
        self._show_manifest(prj.manifest())

    def _show_manifest(self, m: pd.DataFrame):
        self.manifest.setRowCount(0)
        for _, r in m.iterrows():
            i = self.manifest.rowCount()
            self.manifest.insertRow(i)
            for j, c in enumerate(("image_id", "group", "animal", "path")):
                v = str(r.get(c, ""))
                if c == "path" and pd.notna(r.get("scene")) and str(r.get("scene", "")).strip():
                    v += f"  [scene {r['scene']}]"
                it = QTableWidgetItem(Path(v).name if c == "path" else v)
                it.setToolTip(v)
                self.manifest.setItem(i, j, it)

    def _add_to_project(self):
        try:
            prj = self._project()
            cfg = self.config()
            arr, meta, offset, cropped, key = self._stack(cfg)
            prj.save_config(cfg)
            needs_copy = cropped or key == "synthetic"
            path, scene = _core.split_key(key) if key != "synthetic" else ("", None)
            image_id = self.image_id.text().strip()
            before = prj.manifest()
            before = before[before["image_id"] == image_id]
            m = prj.add_image(path, image_id, self.group.text().strip(),
                              self.animal.text().strip(), arr_cropped=arr if needs_copy else None, meta=meta,
                              extra={"crop_zyx_start": "%d,%d,%d" % offset} if cropped else None, scene=scene)
        except Exception as exc:
            warn(self, str(exc))
            return
        self._show_manifest(m)
        was = "" if before.empty else (f"<b>{html.escape(image_id)} was already in the project</b> (group "
                                       f"{html.escape(str(before.iloc[0]['group']))}, animal "
                                       f"{html.escape(str(before.iloc[0]['animal']))}): replaced. ")
        self.status.setText(f"{was}{len(m)} images in the project. Settings saved to config.yaml."
                            + (" The analysed region was saved as images/<id>.ome.tif." if needs_copy else ""))

    def _to_statistics(self):
        try:
            prj = self._project()
        except ValueError as exc:
            warn(self, str(exc))
            return
        t = prj.table("fov")
        if t is None:
            warn(self, "No results yet: press 'Save settings and run all images' first.")
            return
        try:
            w = statistics_panel(self.viewer)
            w._set_table(t, str(prj.folder / "results" / "fov.csv"), unit="animal", group="group", subunit="image_id")
        except Exception as exc:  # e.g. a viewer without a window
            warn(self, f"Could not open the Statistics panel: {exc}")

    def _remove_from_project(self):
        try:
            prj = self._project()
        except ValueError as exc:
            warn(self, str(exc))
            return
        ids = {self.manifest.item(i.row(), 0).text() for i in self.manifest.selectedIndexes()}
        m = prj.manifest()
        for i in ids:
            m = prj.remove_image(i)
        self._show_manifest(m)

    def _run_project(self):
        try:
            prj = self._project()
            cfg = self.config()
            old = prj.config()
            if old and {k: v for k, v in old.items() if k != "manifest"} != {k: v for k, v in cfg.items() if k != "manifest"}:
                if QMessageBox.question(self, "hierscope", "The settings differ from those saved in the project. "
                                        "Save the current settings and run every image with them?") != QMessageBox.Yes:
                    return
            prj.save_config(cfg)
        except Exception as exc:
            warn(self, str(exc))
            return
        self.run_btn.setEnabled(False)
        self.status.setText("Running every image of the project …")

        def done(tables):
            self.run_btn.setEnabled(True)
            log = tables.get("log", pd.DataFrame())
            bad = log[log["status"] != "ok"] if len(log) else log
            msg = f"Done: {len(tables['fov'])} images, {len(tables['objects'])} objects. Tables in {prj.folder / 'results'}."
            if len(bad):
                msg += "<br><b>Problems:</b> " + "; ".join(f"{r.image_id}: {r.status}" for r in bad.itertuples())
            self.status.setText(msg + "<br>Press <b>Analyse the results in Statistics</b> to compare the groups "
                                "with the animal as unit.")

        def failed(exc):
            self.run_btn.setEnabled(True)
            self.status.setText("")
            warn(self, f"Run failed: {exc}")

        self._worker = thread(prj.run, done, failed)


# ---------------------------------------------------------------- Statistics

_STATISTICS = []  # open Statistics panels (weak references), so that Quantify can hand its results over


def statistics_panel(viewer):
    """The Statistics panel of this viewer, opened if needed."""
    for ref in list(_STATISTICS):
        w = ref()
        if w is not None and w.viewer is viewer:
            return w
    _, w = viewer.window.add_plugin_dock_widget("napari-hierscope", "Statistics")
    return w


class StatisticsWidget(QWidget):
    def __init__(self, napari_viewer=None):
        super().__init__()
        import weakref
        _STATISTICS.append(weakref.ref(self))
        self.viewer = napari_viewer
        self.df = None
        self.last = None
        self.analysed = None  # choices of the analysis shown
        body = QWidget()
        root = QVBoxLayout(body)
        b = QPushButton("Web app: plan a study, check a published result…")
        b.setToolTip("Opens the hierscope web app (bundled, works offline) in your browser")
        b.clicked.connect(self._open_webapp)
        root.addWidget(b)

        box = QGroupBox("Table")
        f = form(box)
        row = QHBoxLayout()
        b = QPushButton("Project results…")
        b.setToolTip("fov.csv (one row per image) of a project folder")
        b.clicked.connect(self._open_project)
        row.addWidget(b)
        b = QPushButton("Any CSV…")
        b.clicked.connect(self._open_csv)
        row.addWidget(b)
        f.addRow(row)
        self.src = QLabel("No table yet.")
        self.src.setWordWrap(True)
        f.addRow(self.src)
        self.response, self.unit, self.group, self.subunit = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        self.reference = QComboBox()
        self.exposure = QComboBox()
        self.transform = combo(["recommended", "none", "log", "log1p"])
        for c in (self.response, self.unit, self.group, self.subunit, self.reference, self.exposure, self.transform):
            c.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)  # column names are filled in later and can be long
            c.setMinimumContentsLength(14)
        self.transform.setToolTip("recommended: chosen from the values as hierscope does (log for positive skewed values, "
                                  "log(1 + x) for counts)")
        f.addRow("Measurement", self.response)
        f.addRow("Animal (unit)", self.unit)
        f.addRow("Group", self.group)
        f.addRow("Reference group", self.reference)
        f.addRow("Image (subunit)", self.subunit)
        f.addRow("Exposure (counts; optional)", self.exposure)
        f.addRow("Transform", self.transform)
        self.group.currentIndexChanged.connect(self._levels)
        root.addWidget(box)

        row = QHBoxLayout()
        b = QPushButton("Analyse")
        b.clicked.connect(self._analyse)
        row.addWidget(b)
        self.copy_btn = QPushButton("Copy paragraph")
        self.copy_btn.clicked.connect(lambda: self.last and QApplication.clipboard().setText(self.last["paragraph"]))
        row.addWidget(self.copy_btn)
        root.addLayout(row)
        box = QGroupBox("Mixed model in R (optional)")
        v = QVBoxLayout(box)
        self.r_info = QLabel("Looking for R …")
        self.r_ready = {"lme4": False, "glmmTMB": False}
        self.r_info.setWordWrap(True)
        v.addWidget(self.r_info)
        self.model = QComboBox()
        self.model.setToolTip("Recommended model first; filled after Analyse")
        self.model.currentIndexChanged.connect(lambda *_: self._update_fit_button())
        v.addWidget(self.model)
        row = QHBoxLayout()
        b = QPushButton("Check R")
        b.clicked.connect(self._check_r)
        row.addWidget(b)
        self.fit_btn = QPushButton("Fit in R")
        self.fit_btn.setEnabled(False)
        self.fit_btn.setToolTip("Available when R with the needed packages is found")
        self.fit_btn.clicked.connect(self._fit)
        row.addWidget(self.fit_btn)
        v.addLayout(row)
        root.addWidget(box)
        row = QHBoxLayout()
        self.models = QCheckBox("Include R models in the report")
        self.models.setToolTip("Needs R with lme4/lmerTest (and glmmTMB for counts); hierscope check-r tells what is found")
        row.addWidget(self.models)
        self.report_btn = QPushButton("Save HTML report…")
        self.report_btn.clicked.connect(self._report)
        row.addWidget(self.report_btn)
        root.addLayout(row)
        self.out = QTextBrowser()
        self.out.setOpenExternalLinks(True)
        self.out.setMinimumHeight(380)
        root.addWidget(self.out, 1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(header("Statistics", "the animal or donor is the experimental unit"))  # does not scroll
        outer.addWidget(scrolled(body))
        self.setMinimumWidth(max(430, body.minimumSizeHint().width() + 24))
        self._check_r(refresh=False)

    def _open_project(self):
        d = QFileDialog.getExistingDirectory(self, "Project folder")
        if not d:
            return
        t = _core.Project(d).table("fov")
        if t is None:
            warn(self, "No results/fov.csv in this folder yet. Run the project in 'Quantify images' first.")
            return
        self._set_table(t, f"{d}/results/fov.csv", unit="animal", group="group", subunit="image_id")

    def _open_csv(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open a table", "", "Tables (*.csv *.tsv *.txt)")
        if p:
            t = pd.read_csv(p, sep=None, engine="python")
            self._set_table(t, p)

    def _set_table(self, t, name, unit=None, group=None, subunit=None):
        self.df = t
        self._clear_results()
        cols = list(t.columns)
        design = {unit, group, subunit, "image_id", "path"}
        num = _core.numeric_columns(t, exclude=design)
        self.src.setText(f"{html.escape(Path(name).name)}: {len(t)} rows, {len(cols)} columns.")
        for c, items, cur in ((self.response, num, None), (self.unit, cols, unit), (self.group, ["(none)"] + cols, group),
                              (self.subunit, ["(none)"] + cols, subunit), (self.exposure, ["(none)"] + num, None)):
            c.clear()
            c.addItems(items)
            if cur in items:
                c.setCurrentText(cur)
        self._levels()

    def _levels(self):
        self.reference.clear()
        g = self.group.currentText()
        if self.df is not None and g in self.df.columns:
            from hierscope.design import clean_labels
            self.reference.addItems(sorted(clean_labels(self.df[g]).dropna().astype(str).unique()))

    def _choice(self):
        none = lambda s: None if s in ("", "(none)") else s  # noqa: E731
        tr = self.transform.currentText()
        return dict(response=self.response.currentText(), unit=self.unit.currentText(),
                    group=none(self.group.currentText()), subunit=none(self.subunit.currentText()),
                    reference=none(self.reference.currentText()), transform=None if tr == "none" else tr,
                    offset=none(self.exposure.currentText()))

    def _clear_results(self):
        """Nothing of an earlier table or analysis stays on the panel, where it could be read, copied or fitted."""
        self.last = self.analysed = self.fit_p = None
        self.fit_html = ""
        self.specs = []
        self.model.clear()
        self.out.clear()
        self._update_fit_button()

    def _analyse(self):
        if self.df is None:
            warn(self, "Open a table first.")
            return
        self._clear_results()
        ch = self._choice()
        try:
            res = _core.analyse_table(self.df, **ch)
        except Exception as exc:
            warn(self, f"The analysis failed: {exc}")
            return
        self.last, self.analysed = res, ch
        try:
            rec = res.get("recommendation") or _core.recommend_model(self.df, res["design"], ch["response"])
            for spec in [rec.primary] + list(rec.alternatives):
                if spec.get("engine") in ("lme4", "glmmTMB"):
                    self.specs.append(spec)
                    self.model.addItem(_core.fit_label(spec, in_report=len(self.specs) == 1)
                                       + ("  (recommended)" if spec is rec.primary else ""))
            res["recommendation"] = rec
        except Exception as exc:
            res["recommendation_error"] = str(exc)
        self._update_fit_button()
        self.out.setHtml(self._html(res, ch))

    def _html(self, res, ch) -> str:
        a, t = res["audit"], res["test"]
        v = a.variance
        e = html.escape
        rows = [("Experimental unit", f"{e(ch['unit'])} (n = {a.n_units})"), ("Rows", str(a.n_rows)),
                ("ICC of the animal (95% GPQ)", fmt(v["icc_unit"]) +
                 (f" ({fmt(a.intervals['icc_unit'][0])} to {fmt(a.intervals['icc_unit'][1])})" if a.intervals else ""))]
        if v.get("icc_subunit") is not None:
            rows.append(("ICC of the image", fmt(v["icc_subunit"])))
        rows += [("Design effect", fmt(a.design_effect, ".1f")),
                 ("Effective n if rows were independent", f"{fmt(a.n_effective, '.0f')} of {a.n_rows}")]
        if a.min_permutation_p is not None:
            rows.append(("Smallest exact permutation p", f"{a.min_permutation_p:.3g}"))
        tab = "".join(f"<tr><td>{k}</td><td align='right'>{val}</td></tr>" for k, val in rows)
        rec = res.get("recommendation")
        scale = {"log": " of log(y)", "log1p": " of log(1 + count)"}.get(res.get("scale"), "")
        kind_txt = {"continuous": "continuous measurements", "positive_skewed": "positive values with a long right tail",
                    "count": "counts", "binary": "0/1 values", "proportion": "proportions"}
        primary_r = rec is not None and rec.primary.get("engine") in ("lme4", "glmmTMB", "brms")
        fit_p = getattr(self, "fit_p", None)
        if fit_p is not None and primary_r:
            from hierscope.report import effect_text
            main = f"<b>{e(rec.primary['label'])}</b> (fitted in R): " + e(effect_text(
                fit_p['estimate'], fit_p['lo'], fit_p['hi'], res.get('scale'), family=fit_p.get('family')))
            main_p = fit_p["p"]
        else:
            from hierscope.report import effect_text
            main = f"<b>{e(t.get('label', t.get('method', 'unit-level test')))}</b>: " + e(effect_text(
                t['estimate'], t['lo'], t['hi'], res.get('scale'), family=t.get('family'), estimand=t.get('estimand')))
            main_p = t["p"]
        lines = []
        if rec is not None:
            lines.append(f"Scope: {e('; '.join([rec.scope_status, *rec.scope_reasons]))}.")
            lines.append(f"The values look like {e(kind_txt.get(rec.kind, rec.kind))}; recommended: {e(rec.primary['label'])}.")
            if primary_r and fit_p is None:
                lines.append("This mixed model is fitted in R (Fit in R below); the animal-level test shown is valid without R."
                             if self.r_ready.get(rec.primary.get("engine")) else
                             "This mixed model needs R, which is not ready here; the animal-level test shown is valid without R.")
            lines += [e(n) for n in rec.notes[:3]]
        result = (f"<div style='border:2px solid #0068a6;border-radius:8px;padding:8px'><p style='margin:0'><b>Result to report</b></p>"
                  f"<p style='font-size:18px;margin:4px 0'><b>p = {fmt(main_p, '.3g')}</b></p><p style='margin:0'>{main}</p>"
                  + "".join(f"<p style='color:gray;margin:4px 0 0'>{x}</p>" for x in lines) + "</div>")
        test = (f"<p><b>{e(t.get('method', 'unit-level test'))}</b>"
                + (f" ({e(t['contrast'])})" if t.get("contrast") else "")
                + f": difference {fmt(t['estimate'], '.3g')}, 95% CI {fmt(t['lo'], '.3g')} to {fmt(t['hi'], '.3g')}, "
                f"p = {fmt(t['p'], '.3g')}.</p>")
        rates = ""
        if res["rates"] is not None:
            from hierscope.calibration import measured_accuracy
            _upg = res["audit"].summary.get("units_per_group", {})
            n_upg = int(min(_upg.values())) if _upg else None
            cal = dict(layout=res["audit"].summary["group_layout"], exposure=bool(res.get("offset")),
                       kind=res["recommendation"].kind if res.get("recommendation") else "continuous")

            def tag(x):
                return "gray" if not np.isfinite(x) else RED if x > 0.10 else AMBER if x > 0.065 else GREEN
            rates = ("<p><b>Predicted false-positive rate of other analyses</b> (nominal 5%):</p><table cellpadding='3'>"
                     + "".join(f"<tr><td>{e(r.analysis)}</td><td align='right' style='color:{tag(r.fpr)}'><b>{fmt(100 * r.fpr, '.0f')}%</b></td>"
                               f"<td style='color:gray'>90%: {fmt(100 * r.lo, '.0f')}–{fmt(100 * r.hi, '.0f')}%</td>"
                               f"<td style='color:gray'>{e(measured_accuracy(r.analysis, n_upg, **cal) or '')}</td></tr>"
                               for r in res["rates"].itertuples())
                     + "</table>"
                     + (f"<p style='color:gray'>{e(res['rates'].attrs['mann_whitney'])}.</p>"
                        if res["rates"].attrs.get("mann_whitney") else ""))
        elif res["rates_error"]:
            rates = f"<p style='color:gray'>Predicted error rates not shown: {e(res['rates_error'])}.</p>"
        msgs = "".join(f"<li>{e(m)}</li>" for m in a.messages)
        rec = res.get("recommendation")
        if rec is not None:
            in_r = rec.primary.get("engine") in ("lme4", "glmmTMB")
            hint = ("" if not in_r else " — press <i>Fit in R</i> to fit it." if self.r_ready.get(rec.primary["engine"])
                    else " — it needs R, which is not ready on this computer (see <i>Mixed model in R</i>); "
                         "the unit-level test above does not need R.")
            rates += f"<p><b>Recommended model</b> ({e(rec.kind)} outcome): {e(rec.primary['label'])}{hint}</p>"
        rates += getattr(self, "fit_html", "")
        return (f"{result}<p><b>Design</b></p><table cellpadding='3'>{tab}</table>{test}{rates}"
                + (f"<ul>{msgs}</ul>" if msgs else "")
                + "<p><b>Methods and results</b> (copy with <i>Copy paragraph</i>)</p>"
                + "".join(f"<p><b>{k.capitalize()}.</b> {e(v)}</p>"
                          for k, v in (res.get("sections") or {"methods and results": res["paragraph"]}).items()))

    def _open_webapp(self):
        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices
        p = _core.webapp_path()
        if not p.exists():
            warn(self, "The web app is not bundled with this installation.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _check_r(self, refresh=True):
        self.r_info.setText("Looking for R …")

        def done(r):
            msg, lme4, tmb = _core.r_summary(r)
            self.r_ready = {"lme4": lme4, "glmmTMB": tmb}
            color = GREEN if lme4 else AMBER
            self.r_info.setText(f"<span style='color:{color}'>{html.escape(msg)}</span>")
            self.models.setEnabled(lme4)
            if not lme4:
                self.models.setChecked(False)
            self._update_fit_button()
            if self.last is not None:  # results shown before R was found: refresh the hint
                self.out.setHtml(self._html(self.last, self.analysed))

        def failed(e):
            self.r_info.setText(html.escape(f"R could not be checked ({e}). " + _core.R_HELP))

        thread(lambda: _core.r_status(refresh=refresh), done, failed)

    def _update_fit_button(self):
        spec = self.specs[self.model.currentIndex()] if getattr(self, "specs", None) and self.model.currentIndex() >= 0 else None
        ready = bool(spec) and self.r_ready.get(spec.get("engine"), False)
        self.fit_btn.setEnabled(ready and not getattr(self, "_fitting", False))
        if spec and not ready:
            self.fit_btn.setToolTip(f"Needs R with {'glmmTMB' if spec.get('engine') == 'glmmTMB' else 'lme4 and lmerTest'}")

    def _fit(self):
        if self.last is None or not getattr(self, "specs", None):
            warn(self, "Run Analyse first; it proposes the model.")
            return
        if self.analysed != self._choice():  # the model and the test on the panel are of the same analysis
            label = self.model.currentText()
            self._analyse()
            if self.model.findText(label) < 0:
                if self.last is not None:
                    warn(self, "The choices changed and other models are now proposed. Select one and fit again.")
                return
            self.model.setCurrentIndex(self.model.findText(label))
        spec = self.specs[self.model.currentIndex()]
        if not self.r_ready.get(spec.get("engine")):
            warn(self, "R is not ready for this model. " + _core.R_HELP)
            return
        shown, ch = self.last, self.analysed
        design = shown["design"]
        self.fit_p = None
        self._fitting = True
        self.fit_btn.setEnabled(False)
        self.fit_btn.setText("Fitting …")

        def done(t):
            self._fitting = False
            self._update_fit_button()
            self.fit_btn.setText("Fit in R")
            if self.last is not shown:  # another table or analysis since: this fit does not belong to it
                return
            rows = t[t["term"].astype(str).str.startswith("hs_group")] if "term" in t else t
            e = html.escape
            from hierscope.report import effect_text
            body = "".join(
                f"<tr><td>{e(str(r.term).replace('hs_group', ''))}</td><td align='right'>{e(effect_text(r.estimate, scale=spec.get("transform"), family=spec.get("family")))}</td>"
                f"<td align='right'>{fmt(r.lo, '.3g')} to {fmt(r.hi, '.3g')}</td><td align='right'>{fmt(r.df, '.1f')}</td>"
                f"<td align='right'><b>{fmt(r.p, '.3g')}</b></td></tr>" for r in rows.itertuples())
            first = t.iloc[0]
            rec = self.last.get("recommendation")
            if rec is not None and spec is rec.primary and len(rows) and bool(rows.iloc[0].get("converged", False)) and not spec.get("bootstrap"):
                r0 = rows.iloc[0]
                self.fit_p = {"estimate": r0["estimate"], "lo": r0["lo"], "hi": r0["hi"], "p": r0["p"], "family": spec.get("family")}
            from hierscope.html_report import fit_diagnostics
            notes = fit_diagnostics(first)
            if bool(first.get("singular", False)):
                notes.append("singular fit (a variance estimated as zero)")
            if not bool(first.get("converged", True)):
                notes.append("did not converge")
            if isinstance(first.get("message"), str) and first.get("message"):
                notes.append(first["message"])
            if spec.get("bootstrap"):
                notes.append(f"the parametric bootstrap LRT (B = {int(spec['bootstrap'])}) of this recommendation is "
                             "not run here; " + (_core.REPORT_BOOTSTRAP if self.specs and spec is self.specs[0]
                                                 else "run hierscope.stats.bootstrap_test in Python"))
            from hierscope.html_report import model_label
            self.fit_html = (f"<p><b>{e(model_label(spec['label'], first.get('df_method')))}</b> ({e(str(first.get('engine', '')))}, "
                             f"{int(first.get('n_unit', 0))} units, {int(first.get('n_obs', 0))} rows; df: "
                             f"{e(str(first.get('df_method', '')))})</p><table cellpadding='3'><tr><th align='left'>Group</th>"
                             "<th>Effect scale / ratio</th><th>95% CI (coefficient scale)</th><th>df</th><th>p</th></tr>" + body + "</table>"
                             + (f"<p style='color:{AMBER}'>{e('; '.join(notes))}</p>" if notes else ""))
            self.out.setHtml(self._html(self.last, ch))

        def failed(exc):
            self._fitting = False
            self._update_fit_button()
            self.fit_btn.setText("Fit in R")
            warn(self, f"The model could not be fitted in R: {exc}")

        thread(lambda: _core.fit_model(self.df, design, ch["response"], spec), done, failed)

    def _report(self):
        if self.df is None:
            warn(self, "Open a table first.")
            return
        ch = self._choice()
        if self.analysed != ch:  # the panel shows the analysis that is saved
            self._analyse()
            if self.analysed != ch:
                return
        p, _ = QFileDialog.getSaveFileName(self, "Save report", f"hierscope_{ch['response']}.html", "HTML (*.html)")
        if not p:
            return
        from hierscope import Design
        design = Design(unit=ch["unit"], group=ch["group"], subunit=ch["subunit"], reference=ch["reference"])
        self.report_btn.setEnabled(False)

        def done(_):
            self.report_btn.setEnabled(True)
            open_folder(p)  # shows the report in the browser

        def failed(exc):
            self.report_btn.setEnabled(True)
            warn(self, f"The report failed: {exc}")

        # the scale that was chosen, not that of the main result, which can differ from it
        thread(lambda: _core.html_report(self.df, design, ch["response"], p, ch["transform"], self.models.isChecked(), offset=ch.get("offset")),
               done, failed)
