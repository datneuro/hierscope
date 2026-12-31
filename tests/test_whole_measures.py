"""Whole-number measurements (volumes in voxels, areas in pixels) are not counts."""

import numpy as np
import pandas as pd

from hierscope import Design
from hierscope.stats import infer_kind, recommend


def _volumes(seed=0, mu=10.0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in ("ctl", "trt"):
        for a in range(4):
            ua = rng.normal(0, 0.3)
            for f in range(3):
                for _ in range(15):
                    rows.append({"group": g, "plate": f"{g}{a}", "field": f"f{f}",
                                 "nuclear_volume": float(np.round(np.exp(mu + ua + rng.normal(0, 0.4)))),
                                 "v": float(np.round(np.exp(mu + ua + rng.normal(0, 0.4)))),
                                 "n_puncta": int(rng.poisson(4))})
    return pd.DataFrame(rows)


def test_whole_number_measurements_are_not_counts():
    df = _volumes()
    big = df["v"]                                  # median about 22000 voxels, no name hint
    small = np.round(np.exp(np.random.default_rng(1).normal(3, 0.5, 300)))   # median about 20
    assert infer_kind(big) == "positive_skewed"
    assert infer_kind(small) == "count"            # small whole numbers stay counts without a name
    assert infer_kind(small, name="area_px") == "positive_skewed"
    assert infer_kind(small, name="nuclear_volume") == "positive_skewed"
    assert infer_kind(big, name="cell_count") == "count"   # the word "count" wins
    assert infer_kind(df["n_puncta"], name="n_puncta") == "count"
    assert infer_kind([0, 1, 1, 0], name="volume") == "binary"


def test_recommend_for_integer_volumes():
    df = _volumes()
    d = Design(unit="plate", group="group", subunit="field", reference="ctl")
    rec = recommend(df, d, "nuclear_volume")
    assert rec.kind == "positive_skewed" and rec.primary["transform"] == "log"
    assert "Poisson" not in rec.primary["label"]
    assert any("whole numbers" in n for n in rec.notes)
    assert recommend(df, d, "nuclear_volume", kind="count").kind == "count"   # a declared type still wins
    assert not any("whole numbers" in n for n in recommend(df, d, "n_puncta").notes)
