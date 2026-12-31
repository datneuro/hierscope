<div align="center">

<img src="https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/banner.svg" alt="hierscope: analysis of nested microscopy data and prediction of type I error rates" width="100%">

<a href="https://pypi.org/project/napari-hierscope/"><img src="https://img.shields.io/pypi/v/napari-hierscope?style=flat-square&label=PyPI&color=0072B2" alt="PyPI version"></a>
<img src="https://img.shields.io/badge/napari-plugin-D55E00?style=flat-square" alt="napari plugin">
<a href="https://github.com/datneuro/hierscope/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--or--later-1F2A44?style=flat-square" alt="License: GPL-3.0-or-later"></a>

</div>

---

# napari-hierscope

napari plugin for [hierscope](https://github.com/datneuro/hierscope): measure confocal stacks and compare groups with
the animal or donor, not the cell, as the experimental unit. No programming is needed.
See the [step-by-step guide with screenshots](https://hierscope.nguyenhuudat.com/guide.html).

| Quantify images | Statistics |
|---|---|
| ![Quantify images panel with HeLa cells in 3D](https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/app/14_hela_3d.png) | ![Statistics panel with the result of a group comparison](https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/app/17_result.png) |

Images: HeLa cells ([doi:10.5281/zenodo.17235949](https://doi.org/10.5281/zenodo.17235949)) and CellColoc example data
([doi:10.5281/zenodo.21603005](https://doi.org/10.5281/zenodo.21603005)), both CC BY 4.0.

## 🧭 Panels

- **Quantify images**: open a stack, check the channel and z order, set thresholds and object rules such as
  `marker_a & marker_b`, preview the objects on the image, then run all images of a project.
- **Statistics**: open the project's results or any CSV table; design audit, test on animal means, predicted
  false-positive rates, HTML report, and mixed models in R (optional).

A project is saved as a hierscope configuration, so `hierscope run config.yaml` gives the same tables without napari.

## 📦 Install and start

```bash
pip install "napari-hierscope[qt]"
hierscope-napari
```

In an existing napari: Plugins ▸ Install/Uninstall Plugins, then Plugins ▸ hierscope. Installers for macOS (Apple
silicon) and Windows that need no Python are on the [releases page](https://github.com/datneuro/hierscope/releases).

## 📜 License

Copyright (C) 2026 Huu Dat Nguyen and Thi Len Ho. [GPL-3.0-or-later](https://github.com/datneuro/hierscope/blob/main/LICENSE), without any warranty.
