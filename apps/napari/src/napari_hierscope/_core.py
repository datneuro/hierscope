"""Computations behind the napari widgets, without any Qt or napari import (testable on its own).

The plugin never re-implements the analysis. Every setting made in the widgets is written into a hierscope
configuration (the YAML schema of ``hierscope run``), and the numbers come from ``hierscope.pipeline``:

* the preview of one image calls the same building blocks as :func:`hierscope.pipeline.process_stack`
  (normalisation, background subtraction, tissue mask, thresholds, object rules), and a test checks that the
  object counts of the preview equal those of ``process_stack``;
* a project (a folder with ``config.yaml`` and ``manifest.csv``) is run with :func:`hierscope.pipeline.run`, so
  that ``hierscope run config.yaml`` on the command line gives the same tables.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from hierscope import Design, __version__ as HIERSCOPE_VERSION
from hierscope.acquisition import AcquisitionProfile
from hierscope.io import TIFF_SUFFIXES, list_scenes as _list_scenes, load_image, read_image, write_ome_tiff
from hierscope.objects import build_objects
from hierscope.pipeline import process_stack, run as run_pipeline
from hierscope.preprocess import guess_bit_depth, normalize, subtract_background
from hierscope.segment import threshold, tissue_mask

SUFFIXES = tuple(TIFF_SUFFIXES) + (".lif", ".czi")
THRESHOLD_METHODS = ("otsu", "li", "triangle", "yen", "mean_sd", "percentile", "fixed")
NORMALIZE_MODES = ("bitdepth", "percentile", "minmax")
SEQUENTIAL_MODES = ("none", "frame", "auto")
COLORMAPS = ("blue", "green", "magenta", "yellow", "cyan", "red", "gray")
DESIGN = {"unit": "animal", "group": "group", "subunit": "image_id"}


# ---------------------------------------------------------------- reading

def is_supported(path) -> bool:
    p = str(path).lower()
    return p.endswith(".ome.tif") or p.endswith(".ome.tiff") or Path(p).suffix in SUFFIXES


SCENE_SEP = "#scene="


def make_key(path, scene=None) -> str:
    """Identifier of one image: the file path, plus the scene index for multi-image files (LIF, CZI)."""
    return str(path) if scene is None else f"{path}{SCENE_SEP}{int(scene)}"


def split_key(key) -> tuple[str, Optional[int]]:
    key = str(key)
    if SCENE_SEP in key:
        path, scene = key.rsplit(SCENE_SEP, 1)
        return path, int(scene)
    return key, None


def list_scenes(path) -> list:
    """Images of a file (hierscope.io.list_scenes); one entry for single-image files."""
    return _list_scenes(path)


def default_scenes(scenes: list) -> list:
    """Scenes opened when the user does not choose: the first one with several z-planes, else the first."""
    stacks = [s["index"] for s in scenes if (s.get("sizes") or {}).get("Z", 2) > 1]
    return stacks[:1] or [scenes[0]["index"]]


def scene_label(scene: dict) -> str:
    """One line per scene for the scene chooser."""
    s = scene.get("sizes") or {}
    dims = f"{s['C']} ch × {s['Z']} z · {s['Y']}×{s['X']}" if {"C", "Z", "Y", "X"} <= set(s) else ""
    extra = "".join(f" · {k}={v}" for k, v in s.items() if k not in ("C", "Z", "Y", "X"))
    kind = "" if not s else (" · 3D" if s.get("Z", 1) > 1 else " · single plane")
    return " · ".join(x for x in (str(scene["index"]), scene.get("path") or scene.get("name", ""), dims,
                                  scene.get("dtype", "")) if x) + kind + extra


def read_for_display(path, scene: Optional[int] = None) -> tuple[np.ndarray, dict]:
    """(C, Z, Y, X) array and metadata as stored in the file; voxel size may be unknown (None)."""
    arr, meta = read_image(path, scene)
    vox = meta.get("voxel_size_um")
    if vox is None or any(v is None for v in vox):
        meta["voxel_known"] = False
        meta["voxel_size_um"] = tuple(1.0 if v is None else float(v) for v in (vox or (None, None, None)))
    else:
        meta["voxel_known"] = True
        meta["voxel_size_um"] = tuple(float(v) for v in vox)
    names = meta.get("channel_names") or [f"c{i + 1}" for i in range(arr.shape[0])]
    meta["channel_names"] = [str(n) for n in names]
    meta["path"] = str(path)
    meta["scene"] = scene if scene is not None else meta.get("scene")
    meta["key"] = make_key(path, scene)
    return arr, meta


def layer_data(path, scenes: Optional[list] = None) -> list:
    """napari layer data tuples: one image layer per channel, scaled in microns, for each chosen scene.

    ``scenes`` lists scene indices of a multi-image file; ``None`` opens :func:`default_scenes`.
    """
    multi = list_scenes(path) if Path(str(path)).suffix.lower() in (".lif", ".czi") else []
    if len(multi) > 1:
        chosen = list(scenes) if scenes is not None else default_scenes(multi)
    else:
        chosen = [None]
    out = []
    for sc in chosen:
        arr, meta = read_for_display(path, sc)
        names = meta["channel_names"]
        stem = image_id_from_key(meta["key"], meta.get("scene_name"))
        kwargs = {
            "channel_axis": 0,
            "name": [f"{stem} · {n}" for n in names],
            "colormap": [COLORMAPS[i % len(COLORMAPS)] for i in range(len(names))],
            "blending": "additive",
            "scale": meta["voxel_size_um"],
            "metadata": {"hierscope": {k: v for k, v in meta.items() if k != "source"}},
        }
        out.append((arr, kwargs, "image"))
    return out


BAD_ID_CHARS = '<>:"/\\|?*'  # not allowed in Windows file names; the image ID names the saved crop


def image_id_from_path(path) -> str:
    name = Path(path).name
    stem = Path(name).stem
    for suf in (".ome.tiff", ".ome.tif"):
        if name.lower().endswith(suf):
            stem = name[: -len(suf)]
    return "".join("_" if ch in BAD_ID_CHARS else ch for ch in stem)  # possible in macOS and Linux file names


def image_id_from_key(key, scene_name: Optional[str] = None) -> str:
    """Default image id: the file stem, plus the scene name (or index) for one scene of a multi-image file."""
    path, scene = split_key(key)
    stem = image_id_from_path(path)
    if scene is None:
        return stem
    tag = (scene_name or f"scene{scene}").split("/")[-1]
    tag = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in tag)
    return f"{stem}_{scene}_{tag}"


# ---------------------------------------------------------------- configuration

def default_config(channel_names, voxel_size_um=None, bit_depth=None) -> dict:
    """A configuration with one Otsu mask per channel and no object rule yet."""
    names = list(channel_names)
    return {
        "design": dict(DESIGN, reference=None),
        "manifest": "manifest.csv",
        "output": "results",
        "seed": 0,
        "acquisition": {"name": "napari", "channels": names, "sequential_mode": "none",
                        "voxel_size_um": list(voxel_size_um) if voxel_size_um else None, "bit_depth": bit_depth},
        "preprocess": {"normalize": "bitdepth" if bit_depth else "percentile", "background_sigma_um": {}},
        "tissue": {"channel": names[0], "method": "triangle", "smooth_um": 2.0, "min_object_um3": 50.0, "fill_holes": True},
        "masks": {n: {"channel": n, "method": "otsu", "factor": 1.0} for n in names},
        "objects": {},
        "coloc": [],
        "spatial": [],
    }


def dump_config(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


def parse_config(text: str) -> dict:
    cfg = yaml.safe_load(text) or {}
    check_config(cfg)
    return cfg


def check_config(cfg: dict) -> None:
    """Raise ValueError with a readable message for the mistakes a user can make in the widget."""
    names = list((cfg.get("acquisition") or {}).get("channels") or [])
    if not names:
        raise ValueError("acquisition.channels: give one name per channel")
    tc = (cfg.get("tissue") or {}).get("channel")
    if tc not in names:
        raise ValueError(f"tissue.channel {tc!r} is not one of the channels {names}")
    for m, mc in (cfg.get("masks") or {}).items():
        if mc.get("channel") not in names:
            raise ValueError(f"mask {m!r}: channel {mc.get('channel')!r} is not one of {names}")
        if mc.get("method", "otsu") not in THRESHOLD_METHODS + ("cellpose",):
            raise ValueError(f"mask {m!r}: unknown method {mc.get('method')!r}")
        if mc.get("method") == "fixed" and mc.get("value") is None:
            raise ValueError(f"mask {m!r}: method 'fixed' needs a value")
    for cc in cfg.get("coloc") or []:
        for k in ("a", "b"):
            if cc.get(k) not in names:
                raise ValueError(f"colocalisation: channel {cc.get(k)!r} is not one of {names}")
    objects = set((cfg.get("objects") or {}))
    for sc in cfg.get("spatial") or []:
        for k in ("events", "targets"):
            if sc.get(k) not in objects:
                raise ValueError(f"distances: {k} {sc.get(k)!r} is not one of the objects {sorted(objects)}")
        for k in ("null_weight_channel", "density_channel"):
            if sc.get(k) is not None and sc.get(k) not in names:
                raise ValueError(f"distances: channel {sc.get(k)!r} is not one of {names}")
    from hierscope.objects import rule_names  # local: only needed here
    for o, oc in (cfg.get("objects") or {}).items():
        missing = [n for n in rule_names(oc.get("rule", "")) if n not in (cfg.get("masks") or {})]
        if missing:
            raise ValueError(f"object {o!r}: rule {oc.get('rule')!r} uses masks that are not defined: {missing}")


def profile_of(cfg: dict) -> AcquisitionProfile:
    return AcquisitionProfile.from_dict(cfg["acquisition"])


def load_for_analysis(path, cfg: dict, scene: Optional[int] = None) -> tuple[np.ndarray, dict]:
    """Read a stack exactly as ``hierscope run`` does (acquisition profile applied)."""
    return load_image(path, profile_of(cfg), scene)


def crop(arr: np.ndarray, z=None, y=None, x=None) -> np.ndarray:
    """Crop a (C, Z, Y, X) array; each range is (start, stop) in voxels or None."""
    sl = [slice(None)]
    for r, n in zip((z, y, x), arr.shape[1:]):
        sl.append(slice(None) if r is None else slice(max(0, int(r[0])), min(n, int(r[1]))))
    return arr[tuple(sl)]


# ---------------------------------------------------------------- preview of one image

def preview(arr: np.ndarray, meta: dict, cfg: dict) -> dict:
    """Tissue mask, channel masks and object labels of one stack, with the steps of ``process_stack``.

    Returns {"tissue": bool array, "masks": {name: bool array}, "objects": {name: label array},
    "thresholds": {name: float}, "bit_depth": int}.
    """
    check_config(cfg)
    voxel = tuple(float(v) for v in meta["voxel_size_um"])
    names = meta.get("channel_names") or cfg["acquisition"]["channels"]
    if len(names) != arr.shape[0]:
        raise ValueError(f"{arr.shape[0]} channels in the image but {len(names)} names in the configuration")
    pre = cfg.get("preprocess", {}) or {}
    mode = pre.get("normalize", "bitdepth")
    bit_depth = meta.get("bit_depth") or pre.get("bit_depth")
    if mode == "bitdepth" and not bit_depth:
        bit_depth = guess_bit_depth(arr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = {n: normalize(arr[i], mode, bit_depth) for i, n in enumerate(names)}
    bg = dict(raw)
    for n, sig in (pre.get("background_sigma_um") or {}).items():
        bg[n] = subtract_background(raw[n], sig, voxel)
    tc = cfg.get("tissue", {}) or {}
    tissue = tissue_mask(raw[tc.get("channel", names[0])], voxel, method=tc.get("method", "triangle"),
                         smooth_um=tc.get("smooth_um", 2.0), min_object_um3=tc.get("min_object_um3", 50.0),
                         fill_holes=tc.get("fill_holes", True))
    masks, thr = {}, {}
    for m, mc in (cfg.get("masks") or {}).items():
        if mc.get("method") == "cellpose":
            raise ValueError(f"mask {m!r}: Cellpose masks are computed only when the project is run")
        src = bg[mc["channel"]] if mc.get("background_subtracted", True) else raw[mc["channel"]]
        within = tissue if mc.get("within_tissue", True) else None
        t = threshold(src, mc.get("method", "otsu"), mask=within, factor=mc.get("factor", 1.0), k=mc.get("k", 2.0),
                      q=mc.get("q", 99.0), value=mc.get("value"))
        thr[m] = t
        masks[m] = (src > t) & tissue if within is not None else src > t
    objects = {}
    for o, oc in (cfg.get("objects") or {}).items():
        objects[o] = build_objects(oc["rule"], masks, voxel, tolerance_vox=oc.get("tolerance_vox", 0),
                                   tolerance_masks=oc.get("tolerance_masks"),
                                   min_volume_um3=oc.get("min_volume_um3", 0.0),
                                   closing_radius_um=oc.get("closing_radius_um", 0.0), within=tissue,
                                   morphology_mode=oc.get("morphology", "physical"))
    return {"tissue": tissue, "masks": masks, "objects": objects, "thresholds": thr, "bit_depth": bit_depth}


def quantify(arr: np.ndarray, meta: dict, cfg: dict, image_id: str = "", seed: int = 0) -> dict:
    """Tables of one stack from ``hierscope.pipeline.process_stack`` (objects, fov, spatial)."""
    check_config(cfg)
    return process_stack(arr, meta, cfg, image_id=image_id, seed=seed)


# ---------------------------------------------------------------- project folder

class Project:
    """A folder holding ``config.yaml``, ``manifest.csv`` and, after a run, ``results/``.

    The folder is a complete hierscope image-entry project: ``hierscope run <folder>/config.yaml`` reproduces the
    tables without napari.
    """

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    @property
    def config_path(self) -> Path:
        return self.folder / "config.yaml"

    @property
    def manifest_path(self) -> Path:
        return self.folder / "manifest.csv"

    def config(self) -> Optional[dict]:
        return yaml.safe_load(self.config_path.read_text(encoding="utf-8")) if self.config_path.exists() else None

    def save_config(self, cfg: dict) -> None:
        check_config(cfg)
        cfg = copy.deepcopy(cfg)
        cfg["manifest"] = "manifest.csv"
        cfg.setdefault("output", "results")
        self.config_path.write_text(f"# hierscope {HIERSCOPE_VERSION} image entry, written by napari-hierscope\n"
                                    + dump_config(cfg), encoding="utf-8")

    def manifest(self) -> pd.DataFrame:
        if self.manifest_path.exists():
            return pd.read_csv(self.manifest_path, dtype=str)
        return pd.DataFrame(columns=["image_id", "path", DESIGN["group"], DESIGN["unit"]])

    def add_image(self, path, image_id: str, group: str, animal: str, arr_cropped: Optional[np.ndarray] = None,
                  meta: Optional[dict] = None, extra: Optional[dict] = None, scene: Optional[int] = None) -> pd.DataFrame:
        """Add one image, or replace the entry of the same image.

        A cropped stack is saved as OME-TIFF in ``images/`` so that the run can read it.
        An image ID already used for another file is refused: it would silently replace that image.
        ``scene`` is written to the manifest for one image of a multi-image file (LIF, CZI).
        """
        if not image_id or not group or not animal:
            raise ValueError("image, group and animal are all needed")
        bad = [ch for ch in BAD_ID_CHARS if ch in image_id]
        if bad:
            raise ValueError(f"image ID {image_id!r}: {' '.join(bad)} cannot be used in a file name; use letters, "
                             "digits, - or _ instead")
        path = Path(path)
        if arr_cropped is not None:
            out = self.folder / "images" / f"{image_id}.ome.tif"
            out.parent.mkdir(exist_ok=True)
            write_ome_tiff(out, arr_cropped, meta["voxel_size_um"], meta.get("channel_names"))
            rel = out.relative_to(self.folder).as_posix()
        else:
            try:
                rel = path.resolve().relative_to(self.folder.resolve()).as_posix()
            except ValueError:
                rel = str(path.resolve())
        m = self.manifest()
        same = m[m["image_id"] == image_id]
        if len(same) and arr_cropped is None and not str(same.iloc[0]["path"]).startswith("images/"):
            old = (same.iloc[0]["path"], "" if pd.isna(same.iloc[0].get("scene")) else str(same.iloc[0].get("scene")))
            if old != (rel, "" if scene is None else str(int(scene))):  # two files with the same name, not an update
                raise ValueError(f"image ID {image_id!r} is already used in this project for {old[0]}; give this image "
                                 "another ID, or remove the other one first")
        m = m[m["image_id"] != image_id]
        row = {"image_id": image_id, "path": rel, DESIGN["group"]: group, DESIGN["unit"]: animal, **(extra or {})}
        if scene is not None and arr_cropped is None:  # a saved crop is a single image: no scene
            row["scene"] = int(scene)
        m = pd.concat([m, pd.DataFrame([row])], ignore_index=True)
        m.to_csv(self.manifest_path, index=False)
        return m

    def remove_image(self, image_id: str) -> pd.DataFrame:
        m = self.manifest()
        m = m[m["image_id"] != image_id]
        m.to_csv(self.manifest_path, index=False)
        return m

    def run(self) -> dict:
        """Run every image of the manifest with ``hierscope.pipeline.run`` (same as ``hierscope run``)."""
        if not self.config_path.exists():
            raise ValueError("save the settings to the project first")
        if self.manifest().empty:
            raise ValueError("the project has no images yet")
        return run_pipeline(self.config_path)

    def table(self, name: str = "fov") -> Optional[pd.DataFrame]:
        cfg = self.config() or {}
        p = self.folder / cfg.get("output", "results") / f"{name}.csv"
        return pd.read_csv(p) if p.exists() else None


# ---------------------------------------------------------------- statistics on a table

def numeric_columns(df: pd.DataFrame, exclude=()) -> list:
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]


_TRANSFORMS = {"log": np.log, "log1p": np.log1p}
_SCALE_OF_KIND = {"positive_skewed": "log", "count": "log1p"}


def analyse_table(df: pd.DataFrame, response: str, unit: str, group: Optional[str], subunit: Optional[str],
                  reference: Optional[str] = None, transform: Optional[str] = "recommended", predict: bool = True,
                  offset: Optional[str] = None, kind: Optional[str] = None) -> dict:
    """Use the shared report workflow so estimates, scales, scope and GPQ audit agree."""
    from hierscope.html_report import collect, headline
    from hierscope.report import report_sections
    design = Design(unit=unit, group=group or None, subunit=subunit or None, reference=reference or None)
    result = collect(df, design, response, transform=transform, offset=offset, kind=kind, models=False, intervals=200)
    _, test, scale = headline(result)
    sections = report_sections(result["audit"], test, scale=scale)
    return {"design": design, "audit": result["audit"], "test": test, "sections": sections,
            "paragraph": f"{sections['methods']} {sections['results']}",
            "rates": result["fpr"] if predict else None,
            "rates_error": "; ".join(result["errors"]) or None,
            "recommendation": result["recommendation"], "scale": scale, "offset": offset}


def html_report(df: pd.DataFrame, design: Design, response: str, out, transform: Optional[str] = "recommended",
                models: bool = False, offset: Optional[str] = None) -> str:
    from hierscope.html_report import html_report as _html
    return _html(df, design, response, out=out, transform=transform, models=models, offset=offset)


def synthetic_sample(seed: int = 0) -> tuple[np.ndarray, dict]:
    """The synthetic three-channel stack of the hierscope examples (nuclei, two markers)."""
    from hierscope.simulate import synthetic_stack
    arr, truth = synthetic_stack(rng=seed)
    meta = {"voxel_size_um": (1.0, 0.4, 0.4), "channel_names": ["nuc", "m1", "m2"], "voxel_known": True,
            "path": "", "format": "synthetic"}
    return arr, meta


# ---------------------------------------------------------------- channel / z order of frame-sequential stacks

def check_order(arr_raw: np.ndarray) -> dict:
    """z-continuity of the stack as read and re-ordered (hierscope.acquisition.suggest_sequential_mode)."""
    from hierscope.acquisition import suggest_sequential_mode
    return suggest_sequential_mode(arr_raw)


def in_order(arr_raw: np.ndarray, mode: str) -> tuple[np.ndarray, str]:
    """The stack as it will be analysed for a sequential mode; returns (array, mode actually used).

    Same rule as hierscope.acquisition.apply_profile: 'auto' re-orders only when the suggestion is certain.
    """
    from hierscope.acquisition import reorder_frame_sequential
    if mode == "auto":
        s = check_order(arr_raw)
        mode = "none" if s["uncertain"] else s["suggested"]
    return (reorder_frame_sequential(arr_raw) if mode == "frame" else arr_raw), mode


# ---------------------------------------------------------------- mixed models in R (optional)

_R_STATUS = None


def r_status(refresh: bool = False) -> dict:
    """hierscope.stats.check_r(), cached (it starts R once, a few seconds)."""
    global _R_STATUS
    if _R_STATUS is None or refresh:
        from hierscope.stats import check_r
        try:
            _R_STATUS = check_r()
        except Exception as exc:  # never let a missing R break the panel
            _R_STATUS = {"error": str(exc), "ready_lme4": False, "ready_glmmtmb": False, "ready_bayes": False}
    return _R_STATUS


R_HELP = ("Mixed models need R (4.2 or newer, free from https://cran.r-project.org) with the packages lme4, "
          "lmerTest and jsonlite, and glmmTMB for counts. After installing R, run in R: "
          "install.packages(c(\"lme4\", \"lmerTest\", \"glmmTMB\", \"jsonlite\")). "
          "Then press Check R again. Everything else in hierscope works without R.")


def r_summary(r: dict) -> tuple[str, bool, bool]:
    """(message, lme4 ready, glmmTMB ready) for the panel, in plain words."""
    if not r.get("rscript"):
        return "R was not found on this computer. " + R_HELP, False, False
    if r.get("error") and not r.get("r"):
        return f"R was found ({r['rscript']}) but could not be started: {str(r['error'])[:160]}. " + R_HELP, False, False
    pk = r.get("packages", {})
    missing = [n for n in ("jsonlite", "lme4", "lmerTest", "glmmTMB") if not pk.get(n)]
    head = f"{r.get('r') or 'R'} found."
    if missing:
        names = ", ".join(f'"{m}"' for m in missing)
        head = (f"{r.get('r') or 'R'} found ({r['rscript']}). Missing R packages: {', '.join(missing)}. In R, run "
                f"install.packages(c({names})), then press Check R again. If they are installed in another R on this "
                "computer, set the environment variable HIERSCOPE_RSCRIPT to the Rscript of that R.")
    else:
        head += " lme4, lmerTest and glmmTMB are installed" + (", and brms for Bayesian models." if pk.get("brms") else ".")
    return head, bool(r.get("ready_lme4")), bool(r.get("ready_glmmtmb"))


def recommend_model(df: pd.DataFrame, design: Design, response: str, kind: Optional[str] = None):
    from hierscope.stats import recommend
    return recommend(df, design, response, kind=kind)


REPORT_BOOTSTRAP = "the HTML report runs it when 'Include R models in the report' is ticked"


def fit_label(spec: dict, in_report: bool = False) -> str:
    """Name of a recommended model in the model list, without the bootstrap test, which "Fit in R" does not run.
    ``in_report``: the model is the one the HTML report fits (the first mixed model of the recommendation), which
    runs the bootstrap when R models are included."""
    import re
    label = re.sub(r",?\s*parametric bootstrap LRT \(B = \d+\)", "", str(spec.get("label", ""))).strip().rstrip(",")
    return label + (" (bootstrap: HTML report with R models)" if spec.get("bootstrap") and in_report else "")


def fit_model(df: pd.DataFrame, design: Design, response: str, spec: dict) -> pd.DataFrame:
    """Fit a recommended R model (spec = Recommendation.primary or an alternative with engine lme4/glmmTMB)."""
    from hierscope.stats import fit
    if spec.get("engine") not in ("lme4", "glmmTMB"):
        raise ValueError(f"{spec.get('label')}: not a mixed model in R")
    return fit(df, design, response, family=spec.get("family", "gaussian"), engine=spec["engine"],
               transform=spec.get("transform"), offset=spec.get("offset"), df_method=spec.get("df_method", "auto"))


def webapp_path() -> Path:
    """The hierscope web app (planning a study, checking a published result), bundled with the plugin."""
    return Path(__file__).with_name("resources") / "hierscope_fpr.html"
