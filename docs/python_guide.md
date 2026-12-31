# hierscope: Python and R guide

Installation options, the R back-ends, the Python functions, the image configuration and the command line. For the
desktop application see [user_guide_app.md](user_guide_app.md).

## Installation

hierscope is a Python package. The R back-end is optional: it is needed only for mixed models
(`fit`, `bootstrap_test`) and Bayesian models (`bayes_test`).

### 1. Python package (Windows, macOS, Linux)

Python 3.10 to 3.13:

```bash
pip install "hierscope[all]"     # core + CZI reader + plots (LIF is read by the core package)
```

Or choose the extras you need: `pip install hierscope` (core, includes OME-TIFF, ImageJ TIFF, LSM and LIF),
`"hierscope[czi]"`, `"hierscope[plot]"`, `"hierscope[cellpose]"`.

Development version (with the tests and examples):

```bash
git clone https://github.com/datneuro/hierscope.git
cd hierscope
pip install -e ".[all,dev]"
python -m pytest
```

### 2. R back-end for mixed models (optional)

Install R (>= 4.2) from [CRAN](https://cran.r-project.org/), then in R:

```r
install.packages(c("jsonlite", "lme4", "lmerTest", "glmmTMB"))
```

### 3. Bayesian engine (optional)

brms compiles each model with Stan, so it needs a C++ toolchain:

| OS | Toolchain |
|---|---|
| Windows | [Rtools](https://cran.r-project.org/bin/windows/Rtools/) matching your R version |
| macOS | Xcode command line tools: `xcode-select --install` |
| Linux | `build-essential` (Debian/Ubuntu) or the equivalent compiler package |

Then in R:

```r
install.packages(c("brms", "posterior"))
install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos")))
cmdstanr::install_cmdstan()      # downloads and builds CmdStan once (about 10 min)
```

### 4. Check the set-up

```bash
hierscope check-r
```

This prints the R version, the R packages that were found, the CmdStan path and whether the C++
toolchain works (`ready_lme4`, `ready_glmmtmb`, `ready_bayes`).

### Platforms and features

The installers, attached to the [releases](https://github.com/datneuro/hierscope/releases), bundle Python, napari,
hierscope, the napari plugin and the browser application; they are not code-signed. All parts have the same version number, 0.1.9. The napari plugin is also installed with pip
(`pip install "napari-hierscope[qt]"`, started with `hierscope-napari`) or with the napari plugin manager.

| Feature | Python package (pip; Linux, macOS, Windows) | macOS installer (Apple silicon) | Windows installer (x86-64) | Browser application |
|---|---|---|---|---|
| Statistics from a table: audit, predicted false-positive rates, unit-level tests | yes | yes (plugin) | yes (plugin) | yes |
| HTML report, methods and results text | yes | yes | yes | result box only |
| Image entry: OME-TIFF, ImageJ TIFF, LSM | yes | yes | yes | no |
| Leica LIF (own reader, plane order) | yes | yes | yes | no |
| Zeiss CZI, Cellpose | with the `czi` / `cellpose` extras | no | no | no |
| Plugin panel in numbered steps (*Quantify images*) | with the plugin | yes | yes | no |
| Mixed and Bayesian models | with R (and CmdStan for brms) | with R | with R | no |

Fallback when an installer lacks a feature or does not start: install the Python package with `pip` (its tests run
on Linux, macOS and Windows) and, for the napari plugin, `pip install "napari-hierscope[qt]"`
(the plugin tests are run locally, not in CI).

Step-by-step guide to the desktop app, with screenshots of every function on public images:
[user_guide_app.md](user_guide_app.md).

### Environment variables (only if R is not found automatically)

| Variable | Use |
|---|---|
| `HIERSCOPE_RSCRIPT` | path to `Rscript` for mixed models (otherwise `PATH`, then the usual install folders; on Windows the newest R that has the packages) |
| `HIERSCOPE_RLIB` | extra R library placed first in `.libPaths()` |
| `HIERSCOPE_RSCRIPT_BAYES`, `HIERSCOPE_RLIB_BAYES` | the same for the Bayesian engine, if brms lives in another R installation |
| `HIERSCOPE_TMPDIR` | working folder for Stan compilation; Windows only, when the default temporary path contains spaces |
| `CMDSTAN` | CmdStan folder, if it was not installed with `cmdstanr::install_cmdstan()` |

## Dependencies

| Component | Packages | Licence |
|---|---|---|
| Core (installed with hierscope) | numpy >= 1.24, scipy >= 1.10, pandas >= 2.0, scikit-image >= 0.21, tifffile >= 2023.1, PyYAML >= 6 | BSD / MIT |
| `[czi]` Zeiss CZI | pylibCZIrw >= 4 | LGPL-3 |
| `[plot]` plots | matplotlib >= 3.7 | PSF-based |
| `[cellpose]` segmentation | cellpose >= 3 | BSD-3 |
| `[dev]` tests | pytest >= 7 | MIT |
| R mixed models | R >= 4.2, jsonlite, lme4, lmerTest; optional glmmTMB | GPL / AGPL-3 (glmmTMB) |
| R Bayesian engine | brms, posterior, cmdstanr + CmdStan (or rstan) | GPL / BSD-3 |

Formats that are not read directly (Nikon ND2, Olympus OIR, ...) can be converted to OME-TIFF with
Bio-Formats `bfconvert` or Fiji. Optional dependencies are installed separately and are not
distributed with hierscope.

## Getting started

Runnable scripts are in [`examples/`](https://github.com/datneuro/hierscope/tree/main/examples). Each one runs on simulated data, so no download
is needed:

- `01_table_entry.py`: audit, test and plot a table;
- `02_image_entry.py`: synthetic 3D stacks through the image pipeline;
- `03_bayes.py`: the Bayesian engine.

### Table entry: one row per field of view

```python
import numpy as np
import pandas as pd
from hierscope import Design, audit
from hierscope.stats import recommend, unit_level_test, fit, bootstrap_test

df = pd.read_csv("fov.csv")            # columns: condition, donor, field, n_objects, ...
d = Design(unit="donor", group="condition", subunit="field", reference="control")

print(audit(df, d, "n_objects"))          # ICC, design effect, effective n, warnings
print(recommend(df, d, "n_objects"))      # model chosen from outcome type and design
print(unit_level_test(df, d, "n_objects", transform=np.log1p))   # donor-level Welch t
print(fit(df, d, "n_objects", family="poisson"))                 # GLMM, between-within df (R)
print(bootstrap_test(df, d, "n_objects", family="poisson", nsim=1000))  # parametric bootstrap LRT (R)
```

With few units, count GLMMs are anti-conservative with the Wald test (7–19% false positives at a
nominal 5% with 3–8 units per group) and, to a lesser degree, with between-within df (3–12%); the
parametric bootstrap likelihood-ratio test keeps them at 3–7% (see the manuscript).
`recommend()` therefore makes the unit-level test primary for counts with eight or fewer units per
group and lists the GLMMs with a parametric bootstrap (`fit(..., bootstrap=1000)` or
`bootstrap_test()`) as the model-based alternative. `fit(..., df_method="wald")` returns the
p-values exactly as lme4 or glmmTMB report them.

The bootstrap p-value uses every refit that returned a finite statistic. A fit (observed or
bootstrap) that fails or reports a convergence problem is repeated with other optimizers
(Nelder-Mead and nloptwrap for lme4, BFGS for glmmTMB) and the largest log-likelihood is kept
(`boot_retry=True`); the reported fit is retried in the same way (`retry=True`, column
`optimizer`). Singular (boundary) fits, in which a variance is estimated as zero, are
common with few units and are not counted as convergence problems. The result gives the number
of failed refits, of refits retried and of refits with a remaining convergence problem,
`p_converged` (converged refits only) and `p_first_attempt` (first attempt of each refit; in the
table returned by `fit(..., bootstrap=B)` the columns are `p_boot_converged` and `p_boot_first_attempt`;
`boot_retry=False` gives the procedure without retry), and warns when more than 5% of
the refits failed or had problems.

Rows with missing values, a non-finite response after the transform or a non-positive offset are
dropped before fitting, with a warning, so that the model, the degrees of freedom and `n_obs` use
the same rows. Outcomes with only 0 and 1 are treated as binary by `recommend()` (pass
`kind="count"` if they are counts); with an offset, the unit-level tests compare counts, so compute
the per-subunit rate first if rates are of interest.

### Bayesian model

```python
from hierscope.stats import bayes_test

r = bayes_test(df, d, "n_objects", family="poisson")      # flat prior on the group effect
r["estimate"], r["lo"], r["hi"], r["pd"], r["ratio"]   # median, 95% CrI, prob. of direction, rate ratio
r["diagnostics"], r["ppc"], r["sensitivity"], r["flags"]
```

The result contains:

- the priors that were used;
- convergence diagnostics: R-hat, bulk and tail ESS, divergent transitions and tree depth;
- posterior predictive checks, including the SD of unit means;
- a prior sensitivity analysis.

`flags` lists every check that failed.

### Several regions or markers, and a report paragraph

```python
from hierscope.report import report
from hierscope.stats import compare_by, unit_level_test

compare_by(df, d, "n_objects", by="region", method="holm")   # one unit-level test per region, Holm-adjusted p_adj
print(report(audit(df, d, "n_objects", transform=np.log1p), unit_level_test(df, d, "n_objects", transform=np.log1p)))
```

`report()` writes a methods and results paragraph with the experimental unit, the numbers of units and rows,
the scale of the analysis (taken from the audit; on a log scale the difference is also given as a ratio of
geometric means), the ICCs, the design effect, the smallest attainable permutation p-value and the test;
`report_sections()` returns the methods and the results separately. The HTML report (`hierscope report`) opens
with a summary of the recommended analysis, its p-value and the predicted false-positive rates. On the command line:
`hierscope fit ... --engine unit --report`, or `--by region --padj fdr_bh`.

### Plots

```python
from hierscope.plot import superplot, compare_methods, audit_plot, power_plot, posterior_plot, ppc_plot

superplot(df, d, "n_objects")      # fields small, donors large, interval computed from donors
posterior_plot(r); ppc_plot(r)
```

All functions return Matplotlib axes, so that panels can be combined.

| Function | What it shows |
|---|---|
| `superplot()` | SuperPlot convention (Lord et al. 2020; Goedhart 2021): rows or subunit means as small points, unit means as large points coloured by unit (connected by lines in within-unit designs), and the mean of the unit means with its *t*-based interval computed from the units |
| `compare_methods()` | Forest plot of the estimates and intervals obtained by several analyses of the same contrast |
| `audit_plot()` | Shares of variance at each level, with the design effect and the effective sample size |
| `power_plot()` | Power of the unit-level test |
| `posterior_plot()`, `ppc_plot()` | Posterior distribution of the group effect and posterior predictive checks |

### Sample-size planning from pilot data

`power_table()` and `power_plot()` compute the power of the unit-level test from the variance components of a pilot
study. The HTML report includes them when the groups are compared between units. The ICC of a small pilot study is uncertain: plan with the limits of
its interval (`icc_interval()`), not only with the point estimate.

### Analysis scope and exposure

HTML and napari default to the recommended scale (log for positive skewed measurements, log1p for counts).
Pass `transform=None` to the HTML API or choose “none” in napari to audit the original scale explicitly.
With counts and `offset="exposure"`, Python, napari and the browser compare row-level count/exposure rates,
averaged within subunits then equally within units; exposures must be finite and positive. The rate test's
calibration is extrapolated. Offset Poisson/NB models estimate conditional log rate ratios, reported with ratios.
Binary models estimate log odds ratios. These estimands have separate labels and forest axes.

Every recommendation displays a scope status and reasons. Below four paired units the paired unit-level t
is primary. Binary/proportion outcomes, 9–11 units for counts and within-unit counts above eight units are
extrapolated; >2 groups are outside validated scope. Status describes the simulated method settings, not
validation of automatic type/scale selection. For three units per independent group an exact two-sided
permutation test cannot attain p<0.05 (minimum 0.10).

The workflow audit uses the FPR unweighted-means decomposition with GPQ ICC intervals where supported.
`audit(..., intervals=..., interval_method="bootstrap")` remains optional and warns of undercoverage.
Nonconverged or undocumented-convergence mixed models cannot become the HTML headline; diagnostics and
bootstrap attempted/failed/warning counts and converged-only p-values remain visible. napari's “Fit in R”
does not run a recommended bootstrap; use the HTML export with R models for it.

### Image entry: raw stacks

Every experiment-specific choice lives in a YAML file. See
[`examples/config_example.yaml`](https://github.com/datneuro/hierscope/blob/main/examples/config_example.yaml) for the full set of options:

```yaml
design: {unit: case_id, group: condition, subunit: image_id, reference: control}
manifest: manifest.csv            # image_id, path, [scene], condition, case_id, ...
acquisition: {channels: [dna, marker_a, marker_b], sequential_mode: auto}
masks:
  marker_a: {channel: marker_a, method: otsu, factor: 0.7}
  marker_b: {channel: marker_b, method: otsu, factor: 0.7}
  dna:      {channel: dna,      method: otsu, background_subtracted: false}
objects:
  double_positive: {rule: "marker_a & marker_b & dna", tolerance_vox: 1, min_volume_um3: 5}
```

```bash
hierscope verify-channels stack.czi --out check.png   # confirm channel and z order first
hierscope run config.yaml                              # object, field and spatial tables
```

The resulting field table goes straight into the table entry above.

## Example output

`audit()` on simulated counts with 5 donors per group and 8 fields per donor:

```text
Audit of 'n_objects'
  experimental unit: donor  (n = 10)
  rows: 80   effective n if rows were treated as independent: 16.8
  ICC unit = 0.538
  design effect = 4.77
  - Inference on 'condition' rests on 10 donor units (control: 5, treated: 5), not on 80 rows.
  - Rows from the same donor are correlated (ICC = 0.54); a row-level test would overstate
    the information about 4.8-fold.
```

## Command line

```bash
hierscope audit fov.csv --response n_objects --unit donor --group condition --subunit field
hierscope recommend fov.csv --response n_objects --unit donor --group condition --subunit field
hierscope fit fov.csv --response n_objects --unit donor --group condition --subunit field --family poisson --bootstrap 1000
hierscope plan --icc-unit 0.11 --icc-subunit 0.22 --effect 0.8
hierscope scenes stack.lif                       # list the images of a multi-image file
hierscope verify-channels stack.lif --scene 3 --out check.png
hierscope run config.yaml
hierscope check-r
```

## Predicted false-positive rates

```python
from hierscope import Design, predict_error_rates, icc_interval

d = Design(unit="mouse", group="region", subunit="scan")
predict_error_rates(cells, d, "area")   # rate of each analysis with a 90% uncertainty interval
icc_interval(cells, d, "area")          # ICC with a 95% interval
```

The rates are exact for t-tests of normal data with known variance components (any nested design) and approximate for
LMMs without the unit x group effect and for count GLMMs (`hierscope.fpr.fpr_glmm`). For tests that ignore one or two
levels of nesting they reproduce Scariano and Davenport (1987) and Hedges (2009). Without a Python installation, open
`webapp/hierscope_fpr.html` in a browser; all calculations run on your device.

## Modules

- `design`: `Design`.
- `acquisition`: profiles, frame-sequential re-ordering and the z-continuity check.
- Image processing: `io`, `preprocess`, `segment`, `objects`.
- `coloc`: PCC, Manders and the 3D block-scrambling test.
- `spatial`: nearest-target distance with a mask-conditional Monte Carlo null (weighted by a reference channel, or
  uniform), the two-radius displacement statistic D(R) (exploratory; chosen explicitly when there is no reference channel),
  centroid or surface distance, and cross-K.
- `audit`, `plan`, `simulate`.
- `stats`: `engines`, `rbridge` (`fit`, `bootstrap_test`, `bayes_test`, `check_r`) and `recommend`.
- `plot`, `pipeline`, `cli`.
