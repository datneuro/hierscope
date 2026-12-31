# hierscope app: user guide

This guide shows every function of the desktop app (napari with the hierscope panels) and of the hierscope web app
on public confocal stacks. Every step ends with **Expected**: what you should see. When something differs, see
[Reporting a problem](#11-reporting-a-problem).

Version described: 0.1.9 (app, Python package and web app). The screenshots were taken on macOS; the panels are the same on Windows.

![Neutrophils with Candida albicans in 3D, and the Quantify images panel](images/app/03_view_3d.png)

Human neutrophils with *Candida albicans*: DNA in blue, citrullinated histone H3 in orange (maximum projection in 3D).
Sources and licences of all images: [Example images](#12-example-images-sources-and-licences).

## Contents

1. [What the app does](#1-what-the-app-does)
2. [Install, start and remove](#2-install-start-and-remove)
3. [Open a stack](#3-open-a-stack)
4. [Channels, voxel size and channel / z order](#4-channels-voxel-size-and-channel--z-order)
5. [Masks, objects and preview](#5-masks-objects-and-preview)
6. [Colocalisation and distances](#6-colocalisation-and-distances)
7. [Project: all images of an experiment](#7-project-all-images-of-an-experiment)
8. [A second example: three channels](#8-a-second-example-three-channels)
9. [Statistics: the result to report](#9-statistics-the-result-to-report)
10. [Web app](#10-web-app)
11. [Reporting a problem](#11-reporting-a-problem)
12. [Example images: sources and licences](#12-example-images-sources-and-licences)
13. [Current limitations](#13-current-limitations)

---

## 1. What the app does

Microscopy data are nested: cells or objects within images, images within animals or donors. The groups are
compared between animals, so the **animal (or donor) is the experimental unit**, not the cell. hierscope

* quantifies confocal stacks: masks, objects defined by rules over channels, counts, densities, intensities,
  colocalisation and distances;
* collects the images of an experiment with their group and animal;
* reports the **p-value of the recommended analysis** with the animal as the unit, and predicts how often the usual
  cell-level analyses would report a difference that does not exist.

| Panel | Use it for |
|---|---|
| **Quantify images** | settings, preview of masks and objects on the image, project of all images, run |
| **Statistics** | any table (the project results or your own CSV): result to report, mixed models in R, report |

All calculations are those of the hierscope Python package. The settings are saved as a hierscope configuration
file, so the same analysis can be repeated without the app.

## 2. Install, start and remove

### macOS (Apple silicon)

1. Double-click `hierscope-0.1.9-MacOSX-arm64.pkg`.
2. The installer is not signed with an Apple Developer ID, so macOS first refuses to open it. Press **Done**, open
   System Settings ▸ Privacy & Security, scroll to *Security*, press **Open Anyway** next to the message about this
   file, confirm with your password, then open the file again. (On macOS 14 and earlier, right-click the file and
   choose **Open** instead.)
3. Follow the installer. It installs for your user account only.

**Expected:** after about 3 minutes, `hierscope` is in the **Applications** folder of your home folder (Finder ▸ Go ▸
Home ▸ Applications); the program is in `~/Library/hierscope-0.1.9` (about 1.6 GB).

**Remove:** delete `~/Applications/hierscope.app` and `~/Library/hierscope-0.1.9`. Each version has its own folder.

### Windows (x86-64)

1. Double-click `hierscope-0.1.9-Windows-x86_64.exe`.
2. The installer is not signed: if Windows shows *Windows protected your PC*, press **More info ▸ Run anyway**.
3. Follow the installer. No administrator rights are needed; the program goes to `%LOCALAPPDATA%\hierscope-0.1.9`
   (about 2.1 GB).

**Expected:** a shortcut *hierscope 0.1.9* in the Start menu and on the desktop.

**Remove:** Settings ▸ Apps ▸ hierscope ▸ Uninstall.

### Start

Open **hierscope**. The first start takes longer than the next ones.

**Expected:** a window titled *hierscope* with the image area in the middle, napari's layer controls on the left and
two tabs on the right, *Quantify images* and *Statistics*.

![The window after the start](images/app/01_start.png)

### R (optional)

Only the **Fit in R** button needs R. To use it, install R 4.2 or newer from <https://cran.r-project.org>, then in R:

```r
install.packages(c("lme4", "lmerTest", "glmmTMB", "jsonlite"))
```

The Statistics panel looks for R by itself and says what is missing.

### Licences

hierscope is GPL-3.0-or-later. The installation also contains Python, napari, Qt and other open-source components;
their licences and source addresses are in the folder `THIRD_PARTY_LICENSES` of the installation (start with
`README.txt`).

## 3. Open a stack

The *Quantify images* panel is a list of numbered steps; the sections below follow them. An orange frame in the
screenshots marks the part of the panel described.

1. In **1 · Project folder**, press **Choose…** and select an empty folder for a new experiment, or an existing
   project, whose settings are then filled into the form.
2. In **2 · Image**, press **Open…** and choose a file. Dragging a file into the window works too; if napari asks
   which reader to use, choose **hierscope**.

![Project folder and image](images/app/02_open.png)

**Expected:**

* one layer per channel, named `<image> · <channel>`, with the scale of the file in microns;
* the line below **Stack** gives the channels, the voxel size and the format, here *3 channels (dna, histone, cith3);
  voxel 0.25, 0.414388, 0.414388 µm; ome-tiff*. If it says that the voxel size is *not in the file*, enter the real
  size in step 3;
* the image just opened is the current one: its name is in **Stack** and in **Image ID** (step 9).

**Files:** OME-TIFF, ImageJ/Fiji TIFF hyperstacks, Zeiss LSM and Leica LIF. Zeiss CZI needs a reader that the
installer does not include; convert these files to OME-TIFF with Fiji or bfconvert. A LIF file usually holds several
images: hierscope lists them (name, channels × planes, size, bit depth) and opens those you select. In a project, the
index of the image is written to the column `scene` of `manifest.csv`.

**No data at hand?** File ▸ Open Sample ▸ hierscope ▸ *Synthetic stack (nuclei and two markers)*.

### Make the image clear

These controls, on the left, change the display only, never the numbers.

| Control | Use |
|---|---|
| eye in the layer list | show or hide a channel |
| **contrast limits** | raise the lower limit until the background is black; lower the upper limit until the structures are bright. Right-click the slider to type the values |
| **gamma** | leave at 1. Other values change the brightness non-linearly and are not suitable for images in a publication |
| **colormap** | colour of the channel; choose colours that differ in brightness too |
| **interpolation** | *linear* smooths the pixels of a zoomed image |
| slider below the image | z plane |
| square / cube button (bottom left) | 2D plane or 3D volume; drag to rotate, scroll to zoom |
| house button | whole image again |

Use linear adjustments only (lower and upper limit), apply them to the whole image, and give all images that are compared
the same limits. The images of this guide were adjusted in this way: gamma is 1 everywhere, the four neutrophil images
share the same limits, and values above the upper limit appear saturated. Interpolation is *linear*.

## 4. Channels, voxel size and channel / z order

![Channels, voxel size and the order check](images/app/04_channels.png)

| Field of step 3 | What to enter |
|---|---|
| Channel names | one short name per channel, separated by commas (e.g. `dna, histone, cith3`); used in the masks and rules |
| Voxel z, y, x (µm) | filled from the file when known |
| Bit depth | *auto* reads it from LIF files and derives it from the values otherwise; enter 8, 12 or 16 when known, so that intensities are comparable between images |
| Sequential mode | *none*, *frame* or *auto*; see below |
| Normalise | *bitdepth* (recommended when thresholds are compared between images), *percentile* or *minmax* (per image) |

The settings are kept when the next image is opened, as long as it has as many channels. If the channel names of the
new file differ from those in the form, an amber line *Check the channel names (step 3)* appears.

**Channel / z order.** With frame-sequential acquisition, some readers return channels and planes interleaved: the
colours are wrong and change from plane to plane. Press **Check channel / z order**. hierscope compares how
continuous the planes are as read and re-ordered.

**Expected** for the neutrophils: *z continuity as read 0.81, re-ordered 0.70: stored correctly; no re-ordering.*

The next two images show a file whose planes were interleaved on purpose, before and after the check. The message is
*z continuity as read 0.32, re-ordered 0.54: frame-sequential: channels and planes were interleaved; re-ordered*, the
mode changes to *frame*, and the analysis uses the corrected order.

| As read: wrong colours | After **Check channel / z order** |
|---|---|
| ![Interleaved file](images/app/04a_interleaved.png) | ![Order restored](images/app/04b_reordered.png) |

If the message says *uncertain*, switch the mode between *none* and *frame*: in the correct order, each channel changes
smoothly from plane to plane.

## 5. Masks, objects and preview

![Tissue mask, channel masks and objects](images/app/05_masks_objects.png)

**Step 4 · Tissue mask:** the region in which objects are counted and densities computed. Choose the channel (usually
the nuclear stain), the threshold method, the smoothing (µm), the smallest piece to keep (µm³) and whether to fill
holes.

**Step 5 · Channel masks:** each row turns one channel into a binary mask.

| Column | Meaning |
|---|---|
| Mask | name used in the rules |
| Channel | channel thresholded |
| Threshold | *otsu*, *li*, *triangle*, *yen*, *mean_sd*, *percentile* or *fixed* |
| Factor | multiplies the automatic threshold (0.7 is more permissive); for *percentile* the percentile; for *fixed* the threshold itself (normalised intensity, 0–1) |
| In tissue | threshold computed and applied inside the tissue mask only |
| Bkg σ µm | removes background smoother than this size before thresholding (0 = none) |

**Step 6 · Objects:** press **Add object**, then give a name, a rule and the smallest volume (µm³). A rule combines
masks with `&` (and), `|` (or) and `~` (not). Each connected piece is one object: pieces that touch at a face, an edge
or a corner count as one; the smallest volume applies to pieces connected through faces. *Measure channels*
(optional) adds the mean intensity of these channels to each object.

**Settings of the example**

| Step | Setting |
|---|---|
| 4 | channel `dna`, *triangle*, smoothing 1 µm, smallest piece 20 µm³, fill holes |
| 5 | `dna` and `cith3`: *fixed* 0.1, *In tissue* off |
| 6 | `chromatin_cit` = `dna & cith3`; `dna_only` = `dna & ~cith3`; smallest volume 20 µm³; measure `cith3` |

**Step 8 · Preview:** press **Preview masks and objects**.

![Preview of the objects](images/app/06_preview.png)

**Expected:** *chromatin_cit: 11 objects, dna_only: 13 objects. Tissue 5.38e-05 mm³. Thresholds (normalised): dna 0.1,
cith3 0.1.* New label layers appear: `… · objects <name>` (visible) and `… · tissue`, `… · mask <name>` (hidden; press
the eye to show them).

To compare objects and signal, set **contour** to 2 in the layer controls (outlines), or hide the channels:

![Objects only, one colour per object](images/app/07_objects_only.png)

**Part of the image.** *z-planes* limits the planes, both ends included. For a part of the field, add a Shapes layer in
napari, draw a rectangle, keep that layer selected and tick *Only inside a rectangle*.

![Preview inside a rectangle](images/app/09_rectangle.png)

**Expected** for this rectangle: 4 `chromatin_cit` and 5 `dna_only` objects.

Painting on the label layers changes the display only. The numbers always come from the settings, so that the same
settings give the same numbers when the project is run again.

## 6. Colocalisation and distances

Step 7 is optional; its results are written when the project is run.

![Colocalisation and distances](images/app/08_coloc_distances.png)

* **Add pair:** colocalisation of two channels inside the tissue (Pearson, Manders and a permutation test).
  *Above threshold* computes the Manders coefficients over the pixels above the other channel's threshold.
* **Add distance:** distance from each object of one type (*Events*) to the nearest object of another (*Targets*), by
  *centroid* or *surface*, compared with a null distribution:

| Null | Meaning |
|---|---|
| *weighted* (recommended) | null points follow a reference *Channel* that shares the density of events and targets (e.g. the nuclear stain) |
| *displacement* | reports D(R), with R given in *R (µm)* or, when R is 0, one eighth of the density scale of *Channel*. In Simulation G, the rejection rate reached 14.5% when 15% of the mask was empty. These rows are marked *exploratory* in `spatial.csv` |
| *uniform* | assumes a homogeneous density |

Without a reference channel there is no default: choose *displacement* or *uniform* yourself. *Null sets* is the number
of null draws.

## 7. Project: all images of an experiment

A project is one folder for the whole experiment: `config.yaml` (settings), `manifest.csv` (images with group and
animal) and, after a run, `results/`.

1. In **9 · Add images to the project**, fill in **Image ID** (filled from the file name), **Group** and **Animal** (the
   animal or donor, the experimental unit). Press **Add this image**.
2. Open the next image and repeat. To take one out, select its row and press **Remove selected**. The same ID cannot
   be used for two different files.

![Four images in the project](images/app/10_project.png)

*The archive does not state the donor of each image; donor1–donor4 are placeholders that show the steps.*

3. In **10 · Run all images and compare groups**, press **Save settings and run all images**. If the settings differ from
   those saved earlier, the app asks before using the new ones for every image.

![After the run](images/app/11_run.png)

**Expected:** *Done: 4 images, 134 objects*, and these values in `results/`:

| Image | `chromatin_cit` | `dna_only` | Pearson dna–cith3 | mean distance (µm) |
|---|---|---|---|---|
| candida_wildtype | 11 | 13 | 0.257 | 16.2 |
| candida_ece1_deleted | 13 | 29 | 0.540 | 6.3 |
| candida_ece1_restored | 18 | 19 | 0.320 | 8.4 |
| uninfected | 16 | 15 | 0.581 | 3.1 |

One image per condition shows how the app works; it does not support a comparison of the conditions.

| File | Content |
|---|---|
| `fov.csv` | one row per image: counts, densities, tissue volume, colocalisation, group, animal |
| `objects.csv` | one row per object: volume, position, intensities |
| `spatial.csv` | distances between object types (when set in step 7) |
| `log.csv` | the status of each image; errors are listed here and in the panel |
| `run_provenance.json` | versions and settings of the run |

If you used a rectangle or a z range, the analysed part of that image is saved in `images/` and used by the run.
**Show folder** opens the project folder. **Analyse the results in Statistics →** passes `fov.csv` to the Statistics
panel with the columns filled in.

**Without the app.** The same tables are produced on the command line:

```bash
~/Library/hierscope-0.1.9/bin/hierscope run <project folder>/config.yaml
```

(on Windows `%LOCALAPPDATA%\hierscope-0.1.9\Scripts\hierscope.exe run …`; with the Python package installed, `hierscope
run …`).

**Advanced: settings as YAML.** The button at the bottom shows the settings as a hierscope configuration. Tick *Use the
text below instead of the form* only for options without a field in the form (e.g. Cellpose or the tolerance of a rule;
see `examples/config_example.yaml` in the source). When a project with such options is opened, the panel switches to the
text by itself.

![The settings as text](images/app/12_yaml.png)

## 8. A second example: three channels

The same steps on HeLa cells: mitochondria (TOM20, red), tubulin (green) and DNA (blue).

![HeLa cells, one plane](images/app/13_hela.png)

![HeLa cells in 3D](images/app/14_hela_3d.png)

Settings: tissue from `tubulin`; masks `dna` (*otsu*, factor 0.7) and `tom20` (*otsu*, factor 1), *In tissue* off;
objects `nuclei` = `dna` (smallest 200 µm³) and `mitochondria` = `tom20 & ~dna` (smallest 1 µm³).

![Outlines of nuclei and mitochondria](images/app/15_hela_objects.png)

**Expected:** 7 nuclei and 96 mitochondrial objects. An object is a connected piece: at this resolution, a
mitochondrial network counts as one object, not as many mitochondria.

## 9. Statistics: the result to report

The example is a table of 1,263 microglia from hippocampal area CA1 of 8 mice (4 tamoxifen, 4 vehicle), one row per
cell.

1. Load a table: **Project results…** (a project folder) or **Any CSV…** (your own table, one row per cell, object or
   image, with columns for the group and the animal).
2. Check the columns: **Measurement**, **Animal (unit)**, **Group**, **Reference group**, **Image (subunit)** (optional)
   and, for counts, **Exposure** (e.g. the tissue volume).
3. Leave **Transform** on *recommended* and press **Analyse**.

![Table and columns](images/app/16_statistics_table.png)

![Result to report](images/app/17_result.png)

**Expected:** *p = 0.633; unit-level Welch t: difference on the log scale 0.126 (95% CI −0.488 to 0.74); ratio of
geometric means 1.13 (95% CI 0.614 to 2.1)*.

How to read it:

| Part | In the example |
|---|---|
| **Result to report** | the p-value with the animal as the unit, the difference and its 95% CI |
| recommended analysis | the areas have a long right tail, so they are analysed on the log scale |
| **Design** | 1,263 cells but 8 mice; 44% of the variance is between mice (ICC 0.44), so the cells carry the information of about 12 independent ones |
| **Predicted false-positive rate** | a t-test on all cells would report a difference that does not exist in about 83 of 100 such experiments (90% range 78–88%) |
| **Methods and results** | a paragraph for the manuscript; **Copy paragraph** copies it |

On the same table, a t-test on all cells gives p < 0.0001. This is the error that the app is made to prevent.

**Mixed model in R.** The box says whether R and its packages were found. Choose the recommended model and press **Fit in
R**. The result to report then shows the fitted model.

![Mixed model fitted in R](images/app/18_fit_in_r.png)

**Expected:** *LMM on log(y) (1|unit) + (1|subunit): p = 0.621, ratio 1.14 (95% CI 0.618 to 2.1)*. With counts or 0/1
values and eight or fewer animals per group, the recommended analysis is the animal-level test, which does not need R.

**Report.** **Save HTML report…** writes a self-contained report; tick *Include R models in the report* to add the mixed
models.

## 10. Web app

A single HTML file that runs in any browser, offline; no data leave the computer. Open it with the button *Web app* at the
top of the Statistics panel, or on its own (`webapp/hierscope_fpr.html` in the source).

**1 Analyse my table.** Paste or open a table, check the columns, press **Analyse**.

![Web app: analysis of the microglia table](images/app/19_web_analyse.png)

**Expected:** the same *p = 0.633* as in the app. The web app shows the difference *vehicle − tamoxifen*, so its sign is
opposite. It does not fit mixed models.

**2 Plan a study.** The false-positive rate of common analyses for a planned design, the effect of more images or more
animals, and the number of animals for the valid analysis.

![Web app: planning](images/app/20_web_plan.png)

**3 Why it happens.** The rules behind the predictions.

![Web app: explanation](images/app/21_web_why.png)

**4 Check a published result.** What a reported p-value would be with the animal as the unit, for plausible intraclass
correlations.

![Web app: published p-value](images/app/22_web_published.png)

## 11. Reporting a problem

For each problem, note:

1. the step of this guide;
2. what you did and what you expected;
3. what happened: the message (copy the text) or a screenshot;
4. the file type, its size (channels, planes, pixels) and, if it can be shared, the file;
5. for project runs, `results/log.csv` and `config.yaml`.

When the app closes or freezes: on macOS, start it from Terminal, which prints the messages; on Windows, send
`%LOCALAPPDATA%\hierscope\hierscope.log`.

```bash
~/Library/hierscope-0.1.9/bin/hierscope-napari
```

A checklist for a first test:

| Section | Expected | OK / problem |
|---|---|---|
| 2 Start | window *hierscope*, two tabs | |
| 3 Open your own stack | one layer per channel, correct scale | |
| 4 Check channel / z order | message; correct order on screen | |
| 5 Preview | plausible counts; labels on the objects | |
| 7 Project of 4 or more images, run | *Done: … images*; `results/fov.csv` | |
| 9 Statistics on the project | *Result to report* with p-value | |
| 9 Fit in R (if installed) | p-value of the mixed model | |
| 9 Save HTML report | the report opens in the browser | |
| 10 Web app, your table | same p-value as section 9 without R | |

## 12. Example images: sources and licences

All images are 3D confocal stacks published under the
[Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/). They were converted to OME-TIFF
without changing pixel values. In the screenshots, colours were assigned, contrast limits were set linearly (gamma 1) and object
labels were added.

| Used in | Source |
|---|---|
| Sections 3–7, neutrophils | Unger L. et al., *EMBO Reports* 2023;24(11):e57571, [doi:10.15252/embr.202357571](https://doi.org/10.15252/embr.202357571); BioImage Archive [S-BIAD849](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD849), images of figure 8A |
| Sections 4 and 8, HeLa cells | Peredo N. 2025, *Python for Bioimage Analysis Example Dataset*, Zenodo, [doi:10.5281/zenodo.17235949](https://doi.org/10.5281/zenodo.17235949). The interleaved file of section 4 was made from it |
| Sections 9–10, microglia (image and table) | Musacchio F. et al. 2026, *CellColoc example data*, Zenodo, [doi:10.5281/zenodo.21603005](https://doi.org/10.5281/zenodo.21603005) |

The results shown describe the software, not the biology of these studies.

## 13. Current limitations

* Installers exist for macOS on Apple silicon and for Windows x86-64. On Intel Macs and Linux, use the Python package.
* The installers are not signed (see section 2).
* Zeiss CZI is not read by the installed app, and Cellpose is not included; both are available in the Python package with
  its optional extras.
* Tile scans in LIF files are not stitched: the first tile is read, with a warning.
* The app displays images; it does not denoise or deconvolve them.
* Edits painted on label layers are not used in the numbers (by design, for reproducibility).
* Some notes in the Statistics panel are written for Python users (they mention function names).
* The web app does not fit mixed models; it reports the animal-level test.
