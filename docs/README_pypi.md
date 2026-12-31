<img src="https://raw.githubusercontent.com/datneuro/hierscope/main/docs/images/banner.svg" alt="hierscope: analysis of nested microscopy data and prediction of type I error rates" width="100%">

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

## 📦 Installation

```bash
pip install "hierscope[all]"           # Python package and command line
pip install "napari-hierscope[qt]"     # napari with both hierscope panels
```

Python 3.10 to 3.13 on Linux, macOS and Windows. Mixed models are optional and need R 4.2 or later.
[Installers](https://github.com/datneuro/hierscope/releases) for macOS (Apple silicon) and Windows (x86-64) need no Python.

## 🚀 Quick start

```python
import pandas as pd
from hierscope import Design, predict_error_rates
from hierscope.stats import recommend

df = pd.read_csv("cells.csv")                  # one row per cell or image
d = Design(unit="mouse", group="treatment", subunit="image", reference="control")

print(recommend(df, d, "area"))                # recommended analysis
print(predict_error_rates(df, d, "area"))      # false-positive rate of each analysis
```

More examples, the configuration file and all commands are in the [Python and R guide](https://hierscope.nguyenhuudat.com/python.html).

## 📚 Links

[Website](https://hierscope.nguyenhuudat.com) · [Source code](https://github.com/datneuro/hierscope) · [Desktop app guide](https://hierscope.nguyenhuudat.com/guide.html) ·
[Python and R guide](https://hierscope.nguyenhuudat.com/python.html) · [Issues](https://github.com/datneuro/hierscope/issues)

## 📜 Authors and license

Copyright (C) 2026 Huu Dat Nguyen and Thi Len Ho. Released under the
[GNU General Public License, version 3 or later](https://github.com/datneuro/hierscope/blob/main/LICENSE), without any warranty.
