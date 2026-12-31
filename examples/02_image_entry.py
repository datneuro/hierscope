"""Image entry: synthetic 3D stacks -> acquisition profile -> Boolean objects -> tables -> donor-level test.

Writes eight synthetic 3-channel OME-TIFF stacks (two groups x two donors x two fields), half of
them with a frame-sequential channel/z scramble, and runs the whole pipeline from a YAML
configuration, as one would for LIF, CZI or OME-TIFF files from a microscope.

    python examples/02_image_entry.py
"""

import tempfile
from pathlib import Path

import pandas as pd
import yaml

from hierscope import Design
from hierscope.acquisition import scramble_frame_sequential
from hierscope.io import write_ome_tiff
from hierscope.pipeline import run
from hierscope.simulate import synthetic_stack
from hierscope.stats import unit_level_test

root = Path(tempfile.mkdtemp(prefix="hierscope_example_"))
rows, k = [], 0
for g in ("HC", "PD"):
    for donor in range(2):
        for fov in range(2):
            arr, _ = synthetic_stack(n_objects=2 + (g == "PD"), rng=k)
            img = f"{g}{donor}_f{fov}"
            write_ome_tiff(root / f"{img}.ome.tif", scramble_frame_sequential(arr), (1.0, 0.4, 0.4))
            rows.append({"image_id": img, "path": f"{img}.ome.tif", "condition": g, "case_id": f"{g}{donor}"})
            k += 1
pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)

cfg = {
    "design": {"unit": "case_id", "group": "condition", "subunit": "image_id", "reference": "HC"},
    "manifest": "manifest.csv",
    "acquisition": {"name": "synthetic", "channels": ["nuc", "m1", "m2"], "sequential_mode": "frame",
                    "voxel_size_um": [1.0, 0.4, 0.4]},
    "preprocess": {"normalize": "minmax"},
    "tissue": {"channel": "nuc", "method": "triangle", "smooth_um": 0, "fill_holes": False, "min_object_um3": 0},
    "masks": {c: {"channel": c, "method": "otsu", "within_tissue": False} for c in ("nuc", "m1", "m2")},
    "objects": {"triple": {"rule": "m1 & m2 & nuc", "min_volume_um3": 5.0, "measure_channels": ["m2"]}},
    "coloc": [{"a": "m1", "b": "m2", "n_perm": 19}],
    "output": "results",
}
(root / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
tables = run(root / "config.yaml")
print(tables["fov"][["image_id", "condition", "case_id", "n_triple"]])
d = Design(unit="case_id", group="condition", subunit="image_id", reference="HC")
print(unit_level_test(tables["fov"], d, "n_triple"))
print("tables written to", root / "results")
