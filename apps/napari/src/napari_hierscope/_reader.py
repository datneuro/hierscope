"""Reader: confocal stacks (OME-TIFF, ImageJ TIFF, Zeiss LSM, Leica LIF, Zeiss CZI) as one layer per channel."""

from __future__ import annotations

from . import _core


def get_reader(path):
    if isinstance(path, list):
        if not all(_core.is_supported(p) for p in path):
            return None
    elif not _core.is_supported(path):
        return None
    return read


def read(path):
    paths = path if isinstance(path, list) else [path]
    out = []
    for p in paths:
        scenes = _core.list_scenes(p) if str(p).lower().endswith((".lif", ".czi")) else []
        chosen = choose_scenes(p, scenes) if len(scenes) > 1 else None
        if chosen == []:  # the user cancelled
            continue
        out.extend(_core.layer_data(p, chosen))
    return out or [(None,)]  # napari's "nothing to add" value


def choose_scenes(path, scenes: list):
    """Ask which scenes of a multi-image file to open; without a Qt window, open the default scene.

    Returns a list of scene indices, or [] when the user cancels.
    """
    default = _core.default_scenes(scenes)
    try:
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import (QAbstractItemView, QApplication, QDialog, QDialogButtonBox, QLabel,
                                    QListWidget, QListWidgetItem, QPushButton, QVBoxLayout)
    except Exception:  # no Qt binding: not interactive
        return default
    if QApplication.instance() is None:
        return default
    from pathlib import Path

    dlg = QDialog()
    dlg.setWindowTitle(f"hierscope · {Path(str(path)).name}")
    lay = QVBoxLayout(dlg)
    n3 = sum((s.get("sizes") or {}).get("Z", 2) > 1 for s in scenes)
    lay.addWidget(QLabel(f"This file holds {len(scenes)} images ({n3} with several z-planes). "
                         "Choose the images to open; each opens as its own set of channel layers."))
    lst = QListWidget()
    lst.setSelectionMode(QAbstractItemView.ExtendedSelection)
    for s in scenes:
        it = QListWidgetItem(_core.scene_label(s))
        it.setData(Qt.UserRole, s["index"])
        lst.addItem(it)
        it.setSelected(s["index"] in default)
    lst.setMinimumWidth(560)
    lay.addWidget(lst)
    all3d = QPushButton("Select all 3D stacks")
    all3d.clicked.connect(lambda: [lst.item(i).setSelected((scenes[i].get("sizes") or {}).get("Z", 2) > 1)
                                   for i in range(lst.count())])
    lay.addWidget(all3d)
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    lay.addWidget(bb)
    if not dlg.exec_():
        return []
    return [lst.item(i).data(Qt.UserRole) for i in range(lst.count()) if lst.item(i).isSelected()]


def sample_data():
    arr, meta = _core.synthetic_sample()
    kwargs = {
        "channel_axis": 0,
        "name": [f"synthetic · {n}" for n in meta["channel_names"]],
        "colormap": ["blue", "green", "magenta"],
        "blending": "additive",
        "scale": meta["voxel_size_um"],
        "metadata": {"hierscope": meta},
    }
    return [(arr, kwargs, "image")]
