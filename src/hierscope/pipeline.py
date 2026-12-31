"""Image entry (A): configuration-driven processing of a batch of stacks.

Writes three tidy tables that carry the design columns of the manifest:

* ``objects.csv`` - one row per object (any object type defined by a rule);
* ``fov.csv``     - one row per field of view (counts, densities, colocalisation);
* ``spatial.csv`` - one row per field of view and event/target pair. ``diff`` is the per-field statistic for the
  null used: observed minus null mean distance (uniform or weighted null) or D(R) (displacement null, exploratory;
  without ``null_weight_channel`` the null must be chosen). ``null_status`` marks D(R) rows as exploratory.

See ``examples/config_example.yaml`` for all options.
"""

from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import gaussian_filter

from . import __version__
from .acquisition import AcquisitionProfile
from .coloc import coloc_metrics
from .design import Design
from .io import load_image
from .objects import build_objects, measure_objects
from .preprocess import guess_bit_depth, normalize, subtract_background
from .segment import segment_cellpose, threshold, tissue_mask
from .spatial import cross_k, density_scale, fov_association, fov_shift_association


def load_config(path) -> tuple[dict, Path]:
    path = Path(path)
    return yaml.safe_load(path.read_text(encoding="utf-8")), path.parent


def process_stack(arr: np.ndarray, meta: dict, cfg: dict, image_id: str = "", seed: int = 0) -> dict:
    """Process one (C, Z, Y, X) stack according to ``cfg``. Returns objects, fov and spatial records."""
    voxel = tuple(float(v) for v in meta["voxel_size_um"])
    names = meta.get("channel_names") or cfg["acquisition"]["channels"]
    if len(names) != arr.shape[0]:
        raise ValueError(f"{image_id}: {arr.shape[0]} channels in image but {len(names)} names")
    pre = cfg.get("preprocess", {}) or {}
    norm_mode = pre.get("normalize", "bitdepth")
    bit_depth = meta.get("bit_depth") or pre.get("bit_depth")
    bit_depth_source = "metadata or profile" if bit_depth else ("guessed" if norm_mode == "bitdepth" else "not used")
    if norm_mode == "bitdepth" and not bit_depth:
        bit_depth = guess_bit_depth(arr)
        warnings.warn(f"{image_id}: bit depth not given; guessed {bit_depth} bit for the whole stack. "
                      "Set bit_depth in the acquisition profile", stacklevel=2)
    raw = {n: normalize(arr[i], norm_mode, bit_depth) for i, n in enumerate(names)}
    bg = dict(raw)
    for n, sig in (pre.get("background_sigma_um") or {}).items():
        bg[n] = subtract_background(raw[n], sig, voxel)

    tcfg = cfg.get("tissue", {}) or {}
    tissue = tissue_mask(
        raw[tcfg.get("channel", names[0])],
        voxel,
        method=tcfg.get("method", "triangle"),
        smooth_um=tcfg.get("smooth_um", 2.0),
        min_object_um3=tcfg.get("min_object_um3", 50.0),
        fill_holes=tcfg.get("fill_holes", True),
    )
    vox_vol = float(np.prod(voxel))

    masks, cellpose_used = {}, {}
    for mname, mc in (cfg.get("masks") or {}).items():
        src = bg[mc["channel"]] if mc.get("background_subtracted", True) else raw[mc["channel"]]
        within = tissue if mc.get("within_tissue", True) else None
        if mc.get("method") == "cellpose":
            used = {}
            lab = segment_cellpose(src, voxel, diameter_um=mc.get("diameter_um", 15.0), do_3d=mc.get("do_3d", False),
                                   pretrained_model=mc.get("cellpose_model"), info=used,
                                   **(mc.get("cellpose_eval") or {}))
            masks[mname] = lab > 0
            cellpose_used[f"{mname}_cellpose"] = f"{used['model']} (Cellpose {used['cellpose_version']})"
            continue
        thr = threshold(src, mc.get("method", "otsu"), mask=within, factor=mc.get("factor", 1.0),
                        k=mc.get("k", 2.0), q=mc.get("q", 99.0), value=mc.get("value"))
        m = src > thr
        masks[mname] = m & tissue if within is not None else m

    obj_tables, labels = [], {}
    for oname, oc in (cfg.get("objects") or {}).items():
        lab = build_objects(
            oc["rule"], masks, voxel,
            tolerance_vox=oc.get("tolerance_vox", 0),
            tolerance_masks=oc.get("tolerance_masks"),
            min_volume_um3=oc.get("min_volume_um3", 0.0),
            closing_radius_um=oc.get("closing_radius_um", 0.0),
            within=tissue,
            morphology_mode=oc.get("morphology", "physical"),
        )
        labels[oname] = lab
        meas = measure_objects(
            lab, voxel,
            intensities={c: bg[c] for c in oc.get("measure_channels", [])},
            overlap_masks={m: masks[m] for m in oc.get("overlap_masks", [])},
            solidity=oc.get("solidity", True),
        )
        meas.insert(0, "object_type", oname)
        obj_tables.append(meas)
    objects = pd.concat(obj_tables, ignore_index=True) if obj_tables else pd.DataFrame()

    field_area_mm2 = arr.shape[2] * arr.shape[3] * voxel[1] * voxel[2] / 1e6
    tissue_mm3 = tissue.sum() * vox_vol / 1e9
    fov = {"field_area_mm2": field_area_mm2, "tissue_volume_mm3": tissue_mm3, "n_z": arr.shape[1],
           "bit_depth": bit_depth, "bit_depth_source": bit_depth_source, **cellpose_used}
    for k in ("sequential_mode_used", "sequential_uncertain", "z_continuity_none", "z_continuity_frame"):
        if k in meta:
            fov[k] = meta[k]
    for oname, lab in labels.items():
        n = int(lab.max())
        fov[f"n_{oname}"] = n
        fov[f"{oname}_per_mm2"] = n / field_area_mm2 if field_area_mm2 > 0 else np.nan
        fov[f"{oname}_per_mm3_tissue"] = n / tissue_mm3 if tissue_mm3 > 0 else np.nan
    for cc in cfg.get("coloc", []) or []:
        try:
            res = coloc_metrics(bg[cc["a"]], bg[cc["b"]], tissue, voxel, n_perm=cc.get("n_perm", 200),
                                block_um=tuple(cc.get("block_um", (2.0, 3.0, 3.0))), method=cc.get("method", "otsu"),
                                seed=seed, thresholded_denominator=bool(cc.get("thresholded_denominator", False)))
        except ValueError as exc:  # keep the field; report why this analysis is missing
            res = {"error": str(exc)}
        for k, v in res.items():
            fov[f"{cc['a']}_{cc['b']}_{k}"] = v

    spatial = []
    for sc in cfg.get("spatial", []) or []:
        ev = objects[objects.object_type == sc["events"]][["cz_um", "cy_um", "cx_um"]].to_numpy()
        tg_df = objects[objects.object_type == sc["targets"]]
        tg = tg_df[["cz_um", "cy_um", "cx_um"]].to_numpy()
        row = {"events": sc["events"], "targets": sc["targets"], "distance": sc.get("distance", "centroid")}
        try:
            null = spatial_null(sc)
        except ValueError as exc:  # no null chosen: report it for this analysis, keep the field
            spatial.append({**row, "null": "not chosen", "error": str(exc)})
            continue
        row["null"] = {"weighted": f"weighted by {sc.get('null_weight_channel')}", "uniform": "uniform",
                       "displacement": "two-radius displacement D(R)"}[null]
        # D(R) missed both calibration criteria in Simulation G: its results are flagged, not hidden
        row["null_status"] = ("exploratory" if null == "displacement" else "calibrated" if null == "weighted"
                              else "assumes homogeneous density")
        try:
            if null == "displacement":
                res = _displacement_row(sc, ev, tg, labels[sc["targets"]] > 0, tissue, voxel, raw, seed)
            else:
                if null == "weighted" and not sc.get("null_weight_channel"):
                    raise ValueError("null: weighted needs null_weight_channel")
                res = fov_association(
                    ev, tissue, voxel,
                    targets_um=tg,
                    target_mask=labels[sc["targets"]] > 0,
                    distance=sc.get("distance", "centroid"),
                    n_sets=sc.get("n_sets", 199),
                    weights=bg[sc["null_weight_channel"]] if null == "weighted" else None,
                    seed=seed,
                )
        except ValueError as exc:  # e.g. empty tissue mask or zero null weights: report, keep the field
            spatial.append({**row, "error": str(exc)})
            continue
        row.update(res)
        if sc.get("cross_k_radii_um"):
            # optional cross-K score (uniform null): SUM of L_obs(r) - L_null(r) over the given radii (um). It
            # depends on the radius grid, so compare it only between fields analysed with the same radii.
            ck = cross_k(ev, tg, tissue, voxel, sc["cross_k_radii_um"], n_sim=sc.get("n_sets", 199), seed=seed)
            row["cross_k_abc"] = float(ck["L_diff"].sum()) if ck["L_diff"].notna().any() else np.nan
        spatial.append(row)
    return {"objects": objects, "fov": fov, "spatial": spatial}


NO_NULL_CHOSEN = ("no reference channel (null_weight_channel) and no null chosen: set null_weight_channel to a channel "
                  "marking the population that shares the density of events and targets (weighted null, recommended), "
                  "or choose explicitly null: displacement with shift_radius_um or density_channel (exploratory: D(R) "
                  "missed both calibration criteria in Simulation G), or null: uniform if the density is known to be "
                  "homogeneous")


def spatial_null(sc: dict) -> str:
    """Null of one ``spatial`` entry: ``weighted`` when a reference channel is named; otherwise it must be chosen.

    A reference channel that marks the population sharing the density of events and targets gives the weighted
    null. Without one there is no default: the two-radius displacement statistic D(R) needs no density model but
    is exploratory (in Simulation G it missed both the level and the power criterion), and a uniform null is biased
    when events and targets share an inhomogeneous density. ``null: displacement`` (or giving ``shift_radius_um`` or
    ``density_channel``, which only D(R) uses) chooses D(R); ``null: uniform`` the uniform null.
    """
    null = sc.get("null")
    if not null:
        if sc.get("null_weight_channel"):
            null = "weighted"
        elif sc.get("shift_radius_um") is not None or sc.get("density_channel"):
            null = "displacement"
        else:
            raise ValueError(NO_NULL_CHOSEN)
    if null not in ("weighted", "uniform", "displacement"):
        raise ValueError(f"spatial null must be weighted, uniform or displacement, not {null!r}")
    return null


def _displacement_row(sc, ev, tg, target_mask, tissue, voxel, raw, seed) -> dict:
    """D(R) for one field; R from ``shift_radius_um`` or one eighth of the density scale of ``density_channel``."""
    radius = sc.get("shift_radius_um")
    out = {}
    if radius is None:
        ref = sc.get("density_channel")
        if ref is None:
            raise ValueError("the displacement null D(R) needs shift_radius_um (at most one eighth of the scale on which "
                             "the density changes, above the expected interaction distance) or a density_channel "
                             "from which that scale is estimated")
        img = gaussian_filter(raw[ref].astype(np.float64), sigma=[sc.get("density_smooth_um", 5.0) / v for v in voxel])
        L = density_scale(img, tissue, voxel, max_lag_um=sc.get("density_max_lag_um", 80.0))
        if not np.isfinite(L):
            raise ValueError(f"density scale of {ref!r} could not be estimated; set shift_radius_um for this analysis")
        radius = L / 8
        out.update({"density_channel": ref, "density_scale_um": L})
    res = fov_shift_association(ev, tissue, voxel, float(radius), targets_um=tg, target_mask=target_mask,
                                distance=sc.get("distance", "centroid"), n_sets=sc.get("n_sets", 40), seed=seed)
    out.update(res)
    out["diff"] = out.get("D", np.nan)  # the per-field statistic analysed at the unit level
    return out


TABLES = ("objects", "fov", "spatial", "log")


def _check_writable(out_dir: Path) -> None:
    """Stop before any image is processed when a table of an earlier run cannot be replaced.

    The tables are written at the end; on Windows a table open in Excel is locked and the run would be lost.
    """
    for k in TABLES:
        p = out_dir / f"{k}.csv"
        if p.exists():
            try:
                open(p, "a").close()  # changes nothing in the file
            except OSError as exc:
                raise PermissionError(f"cannot write {p} ({exc.strerror or exc}). If the file is open in another "
                                      "program (e.g. Excel), close it there and run again") from exc


def run(config_path, limit: Optional[int] = None) -> dict:
    """Run the image entry on every manifest row and write the three tables."""
    cfg, base = load_config(config_path)
    design = Design.from_dict(cfg["design"])
    profile = AcquisitionProfile.from_dict(cfg["acquisition"])
    manifest = pd.read_csv(base / cfg["manifest"])
    exclude = set(map(str, cfg.get("exclude_images", []) or []))
    out_dir = base / cfg.get("output", "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_writable(out_dir)
    keep_cols = [c for c in manifest.columns if c not in ("path", "scene", "channels")]
    objs, fovs, sps, log = [], [], [], []
    rows = manifest.itertuples(index=False)
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            break
        r = row._asdict()
        image_id = str(r["image_id"])
        if image_id in exclude:
            log.append({"image_id": image_id, "status": "excluded"})
            continue
        try:
            path = Path(r["path"])
            path = path if path.is_absolute() else base / path
            scene = r.get("scene") if "scene" in r and pd.notna(r.get("scene")) else None
            if scene is not None:  # index (also when pandas read it as 3.0) or name
                sv = str(scene).strip()
                scene = int(float(sv)) if sv.replace(".", "", 1).isdigit() else sv
            arr, meta = load_image(path, profile, scene)
            if "channels" in r and pd.notna(r.get("channels")):  # per-image channel order overrides the profile
                meta["channel_names"] = [c.strip() for c in str(r["channels"]).split("|")]
            res = process_stack(arr, meta, cfg, image_id, seed=cfg.get("seed", 0) + i)
        except Exception as exc:  # keep going, report at the end
            log.append({"image_id": image_id, "status": f"error: {exc}"})
            continue
        info = {c: r[c] for c in keep_cols}
        o = res["objects"]
        for c, v in reversed(list(info.items())):
            o.insert(0, c, v)
        objs.append(o)
        fovs.append({**info, **res["fov"]})
        sps.extend({**info, **s} for s in res["spatial"])
        log.append({"image_id": image_id, "status": "ok"})
    tables = {
        "objects": pd.concat(objs, ignore_index=True) if objs else pd.DataFrame(),
        "fov": pd.DataFrame(fovs),
        "spatial": pd.DataFrame(sps),
        "log": pd.DataFrame(log),
    }
    sp = tables["spatial"]
    if "density_scale_um" in sp.columns and sp["density_scale_um"].notna().sum() > 1:
        L = sp["density_scale_um"].dropna()
        if L.max() > 2 * L.min():
            warnings.warn(f"D(R): density scale estimated per field ranges {L.min():.1f}-{L.max():.1f} um, so R differs "
                          f"between fields; consider fixing shift_radius_um (median L/8 = {L.median() / 8:.2f} um)",
                          stacklevel=2)
    for k, t in tables.items():
        t.to_csv(out_dir / f"{k}.csv", index=False)
    prov = {
        "hierscope_version": __version__,
        "python": platform.python_version(),
        "config": cfg,
        "design": design.to_dict(),
    }
    (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2, default=str), encoding="utf-8")
    return tables
