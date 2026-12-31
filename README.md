<div align="center">

<img src="https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/banner.svg" alt="hierscope: analysis of nested microscopy data and prediction of type I error rates" width="100%">

<a href="https://pypi.org/project/hierscope/"><img src="https://img.shields.io/pypi/v/hierscope?style=flat-square&label=PyPI&color=0072B2&cacheSeconds=3600" alt="PyPI version"></a>
<img src="https://img.shields.io/badge/Python-3.10%E2%80%933.13-56B4E9?style=flat-square&logo=python&logoColor=white" alt="Python 3.10 to 3.13">
<a href="https://github.com/datneuro/hierscope/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--or--later-1F2A44?style=flat-square" alt="License: GPL-3.0-or-later"></a>
<a href="https://doi.org/10.5281/zenodo.25833849"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25833849-0072B2?style=flat-square" alt="DOI: 10.5281/zenodo.25833849"></a>
<br>
<a href="https://github.com/datneuro/hierscope/actions/workflows/windows.yml"><img src="https://img.shields.io/github/actions/workflow/status/datneuro/hierscope/windows.yml?branch=main&style=flat-square&label=Windows&logo=data:image%2Fsvg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0yIDJoOS41djkuNUgyek0xMi41IDJIMjJ2OS41aC05LjV6TTIgMTIuNWg5LjVWMjJIMnpNMTIuNSAxMi41SDIyVjIyaC05LjV6Ii8%2BPC9zdmc%2B&logoColor=white" alt="Tests on Windows"></a>
<a href="https://github.com/datneuro/hierscope/actions/workflows/macos.yml"><img src="https://img.shields.io/github/actions/workflow/status/datneuro/hierscope/macos.yml?branch=main&style=flat-square&label=macOS&logo=apple&logoColor=white" alt="Tests on macOS"></a>
<a href="https://github.com/datneuro/hierscope/actions/workflows/linux.yml"><img src="https://img.shields.io/github/actions/workflow/status/datneuro/hierscope/linux.yml?branch=main&style=flat-square&label=Linux&logo=linux&logoColor=white" alt="Tests on Linux"></a>

<a href="https://github.com/datneuro/hierscope/releases/download/v0.1.9/hierscope-0.1.9-MacOSX-arm64.pkg"><img src="https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/download_macos.svg" alt="Download for macOS (Apple silicon)" height="56"></a>
&nbsp;
<a href="https://github.com/datneuro/hierscope/releases/download/v0.1.9/hierscope-0.1.9-Windows-x86_64.exe"><img src="https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/download_windows.svg" alt="Download for Windows (x86-64)" height="56"></a>

<p>
  <a href="#-overview">Overview</a> ·
  <a href="#-features">Features</a> ·
  <a href="#-installation">Installation</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-documentation">Documentation</a> ·
  <a href="#-citation">Citation</a>
</p>

</div>

---

## 🔬 Overview

In microscopy, thousands of cells may come from just a few animals or donors. Treating every cell or image as an
independent replicate (pseudoreplication) can raise the false-positive (type I error) rate far above the nominal 5%.

**hierscope** links image quantification to the choice of the statistical test. You declare the design once
(group, animal or donor, image, object). hierscope then

- measures 3D image stacks, or reads a table from another program;
- recommends an analysis from the design and the outcome type;
- predicts how often each alternative analysis of the same experiment would find a difference by chance;
- writes a report with the result, the design and a methods paragraph.

With the napari plugin or the desktop installers, no programming is needed.

<p align="center"><img src="https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/workflow.svg" alt="Workflow: image stacks or a measurement table, the design declared once, then audit, predicted error rates, group comparison, planning and report" width="100%"></p>

## ✨ Features

| Part | What it does |
|---|---|
| **Image entry** | CZI, LIF, LSM, OME-TIFF and ImageJ TIFF stacks; channel and z-order check |
| **Objects** | Thresholds or Cellpose; rules such as `A & B & ~C`; sizes in µm |
| **Colocalisation** | Pearson and Manders coefficients; distances between objects in 3D |
| **Design audit** | Intraclass correlations, design effect, effective sample size |
| **Error rates** | Predicted type I error rate of each analysis, with 90% intervals where available |
| **Group comparison** | Unit-level and permutation tests; mixed and Bayesian models through R |
| **Planning and report** | Power by numbers of animals and images; HTML report |

<table>
  <tr>
    <td width="50%"><img src="https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/app/14_hela_3d.png" alt="Quantify images panel in napari with HeLa cells in 3D"></td>
    <td width="50%"><img src="https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/app/17_result.png" alt="Statistics panel in napari with the result of a group comparison"></td>
  </tr>
  <tr>
    <td align="center"><b>Quantify images</b>: from a 3D stack to objects</td>
    <td align="center"><b>Statistics</b>: result, design and predicted error rates</td>
  </tr>
</table>

<sub>Images: HeLa cells ([doi:10.5281/zenodo.17235949](https://doi.org/10.5281/zenodo.17235949)) and CellColoc example
data ([doi:10.5281/zenodo.21603005](https://doi.org/10.5281/zenodo.21603005)), both CC BY 4.0.</sub>

> [!NOTE]
> Predicted rates are estimates. With few animals or donors they are imprecise and tend to be too low for tests that
> ignore the animal and for mixed models without the unit-by-group term. Read the interval, not only the point estimate.

## 📦 Installation

| You want to | Use |
|---|---|
| work without programming | **Desktop installer**: use the buttons above, or the [releases](https://github.com/datneuro/hierscope/releases). It contains Python, napari, hierscope, the plugin and the browser application. The installers are not code-signed; the [app guide](https://hierscope.nguyenhuudat.com/guide.html) shows how to open them. |
| add hierscope to napari | `pip install "napari-hierscope[qt]"`, then run `hierscope-napari` |
| use Python or the command line | `pip install "hierscope[all]"` (Python 3.10 to 3.13; Linux, macOS, Windows) |

Mixed models are optional and need [R](https://cran.r-project.org/) 4.2 or later with these packages:

```r
install.packages(c("jsonlite", "lme4", "lmerTest", "glmmTMB"))
```

`hierscope check-r` shows what was found. Bayesian models also need brms and CmdStan; see the
[Python and R guide](https://hierscope.nguyenhuudat.com/python.html#3-bayesian-engine-optional).

<details>
<summary><b>What each version can do</b></summary>

| Feature | Python package (pip; Linux, macOS, Windows) | macOS installer (Apple silicon) | Windows installer (x86-64) | Browser application |
|---|---|---|---|---|
| Statistics from a table: audit, predicted false-positive rates, unit-level tests | yes | yes (plugin) | yes (plugin) | yes |
| HTML report, methods and results text | yes | yes | yes | result box only |
| Image entry: OME-TIFF, ImageJ TIFF, LSM | yes | yes | yes | no |
| Leica LIF (own reader, plane order) | yes | yes | yes | no |
| Zeiss CZI, Cellpose | with the `czi` / `cellpose` extras | no | no | no |
| Plugin panel in numbered steps (*Quantify images*) | with the plugin | yes | yes | no |
| Mixed and Bayesian models | with R (and CmdStan for brms) | with R | with R | no |

</details>

<details>
<summary><b>Dependencies and their licences</b></summary>

| Component | Packages | Licence |
|---|---|---|
| Core (installed with hierscope) | numpy >= 1.24, scipy >= 1.10, pandas >= 2.0, scikit-image >= 0.21, tifffile >= 2023.1, PyYAML >= 6 | BSD / MIT |
| `[czi]` Zeiss CZI | pylibCZIrw >= 4 | LGPL-3 |
| `[plot]` plots | matplotlib >= 3.7 | PSF-based |
| `[cellpose]` segmentation | cellpose >= 3 | BSD-3 |
| `[dev]` tests | pytest >= 7 | MIT |
| R mixed models | R >= 4.2, jsonlite, lme4, lmerTest; optional glmmTMB | GPL / AGPL-3 (glmmTMB) |
| R Bayesian engine | brms, posterior, cmdstanr + CmdStan (or rstan) | GPL / BSD-3 |

R and the optional packages are installed separately.

</details>

## 🚀 Quick start

Step-by-step guides are on the website: **[hierscope.nguyenhuudat.com](https://hierscope.nguyenhuudat.com)**

[Desktop application](https://hierscope.nguyenhuudat.com/guide.html) · [Python and R](https://hierscope.nguyenhuudat.com/python.html) · [Browser application](https://hierscope.nguyenhuudat.com/app.html)

## 📚 Documentation

| Guide | Content |
|---|---|
| [Website](https://hierscope.nguyenhuudat.com/) | Overview, downloads and all guides |
| [Desktop app guide](https://hierscope.nguyenhuudat.com/guide.html) | Installation and every step in napari and the browser application, with screenshots |
| [Python and R guide](https://hierscope.nguyenhuudat.com/python.html) | Python functions, configuration file, R and Bayesian models |
| [Changelog](https://github.com/datneuro/hierscope/blob/main/CHANGELOG.md) | Changes by version |
| [Issues](https://github.com/datneuro/hierscope/issues) | Questions, bug reports and suggestions |

## 👥 Authors

**Huu Dat Nguyen**, Eng., PhD<sup>1,2,*</sup> <a href="https://orcid.org/0000-0003-2491-5566" title="ORCID"><sup><img src="https://orcid.org/assets/vectors/orcid.logo.icon.svg" alt="ORCID" width="14"></sup></a>, Thi Len Ho, Eng., PhD<sup>1,2</sup>, Young Eun Kim, MD, PhD<sup>3</sup>, Thi-Hiep Nguyen, PhD<sup>1,2</sup>

<sup>1</sup> School of Biomedical Engineering, International University, VNU-HCM, Ho Chi Minh City, Vietnam<br>
<sup>2</sup> Vietnam National University Ho Chi Minh City, Vietnam<br>
<sup>3</sup> Department of Neurology, Hallym University Sacred Heart Hospital, Hallym University College of Medicine, Anyang, Republic of Korea<br>
<sup>*</sup> Corresponding author: [nhdat@hcmiu.edu.vn](mailto:nhdat@hcmiu.edu.vn)

## 📖 Citation

Please cite the software with the **Cite this repository** button on GitHub or
[`CITATION.cff`](https://github.com/datneuro/hierscope/blob/main/CITATION.cff), and add the DOI of the version you used:

- version 0.1.9: [10.5281/zenodo.25833850](https://doi.org/10.5281/zenodo.25833850)
- all versions: [10.5281/zenodo.25833849](https://doi.org/10.5281/zenodo.25833849)

The article is in preparation:

> *hierscope: Analysis of nested microscopy data and prediction of type I error rates*

## 📜 License

Copyright (C) 2026 Huu Dat Nguyen and Thi Len Ho. Released under the
[GNU General Public License, version 3 or later](https://github.com/datneuro/hierscope/blob/main/LICENSE), without any warranty.
