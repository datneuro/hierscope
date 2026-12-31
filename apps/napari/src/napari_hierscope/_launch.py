"""``hierscope-napari [files…]``: open napari with the two hierscope panels docked (tabbed) and the given stacks.

This is the program behind the desktop shortcut of the stand-alone installer. It puts the hierscope icon on the
window and in the Dock or task bar (napari would otherwise show its own icon); the Dock name comes from the app bundle.
"""

from __future__ import annotations

import sys
from pathlib import Path

ICON = Path(__file__).with_name("resources") / "hierscope_icon.png"


def open_window(files=()):
    """The napari viewer with the two panels docked, sized so that the image is visible beside them."""
    import napari
    from qtpy.QtGui import QIcon
    from qtpy.QtWidgets import QApplication

    viewer = napari.Viewer(title="hierscope")
    if ICON.exists():  # replaces napari's own icon in the Dock / task bar and on the window
        icon = QIcon(str(ICON))
        QApplication.instance().setWindowIcon(icon)
        viewer.window._qt_window.setWindowIcon(icon)
    docks = []
    for name in ("Quantify images", "Statistics"):
        try:
            dock, _ = viewer.window.add_plugin_dock_widget("napari-hierscope", name)
        except Exception:  # plugin not registered (e.g. a broken plugin manager): attach the widget directly
            from ._widget import QuantifyWidget, StatisticsWidget
            w = (QuantifyWidget if name == "Quantify images" else StatisticsWidget)(viewer)
            dock = viewer.window.add_dock_widget(w, name=name, area="right")
        docks.append(dock)
    try:
        viewer.window._qt_window.tabifyDockWidget(docks[0], docks[1])
        docks[0].raise_()
    except Exception:  # layout only; never fail on it
        pass
    win = viewer.window._qt_window
    area = win.screen().availableGeometry()
    if win.width() < min(1200, area.width()):  # in napari's default window the panels leave no room for the image
        size = min(1500, int(0.92 * area.width())), min(950, int(0.92 * area.height()))
        win.resize(*size)
        win.move(area.x() + (area.width() - size[0]) // 2, area.y() + (area.height() - size[1]) // 2)
    for path in files:
        try:
            viewer.open(path, plugin="napari-hierscope")
        except Exception:
            from ._reader import read
            for data, kw, _ in read(path):
                viewer.add_image(data, **kw)
    return viewer


def main(argv=None) -> None:
    import napari

    open_window(sys.argv[1:] if argv is None else argv)
    napari.run()


if __name__ == "__main__":
    main()
