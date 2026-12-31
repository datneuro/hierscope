import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hierscope.calibration import MEASURED, measured_accuracy


def test_measured_accuracy_text():
    m = measured_accuracy
    assert "3.3 points too low" in m("t-test on rows", 4, "between")
    assert "4.0 points too low" in m("t-test on rows", 4, "within")
    assert "nearest simulated number below 5" in m("t-test on rows", 5, "between")
    assert "8 units, the nearest" in m("LMM without unit x group", 20, "within")
    assert "within 0.5 points" in m("paired t-test on units", 6, "within")
    assert m("t-test on rows", 2, "between").startswith("not calibrated below 3")
    assert m("unknown analysis", 4, "between") is None
    assert m("t-test on rows", None, "between") is None


def test_between_and_within_designs_are_not_pooled():
    # opposite signs: pooled, they cancelled to "within 0.5 points" (regression)
    assert "1.4 points too low" in measured_accuracy("t-test on subunit means", 4, "between")
    assert "0.8 points too high" in measured_accuracy("t-test on subunit means", 4, "within")


def test_outcome_type_is_stated_and_not_borrowed():
    m = measured_accuracy
    assert "0/1 outcomes" in m("t-test on rows", 4, "between", "binary")
    assert m("t-test on rows", 4, "between", "positive_skewed") == m("t-test on rows", 4, "between")
    assert m("t-test on rows", 4, "within", "binary").startswith("not in the calibration study")
    assert m("t-test on rows", 4, "between", "proportion").startswith("not in the calibration study")
    assert m("t-test on subunit means", 5, "between", "count").startswith("not calibrated below 9")
    assert "exposure rates" in m("t-test on subunit means", 10, "between", "count", exposure=True)


def test_no_interval_advice_for_fixed_unit_level_predictions():
    assert "rely on the 90% interval" in measured_accuracy("t-test on rows", 3, "between")
    assert "rely on the 90% interval" not in measured_accuracy("t-test on units", 3, "between")


def test_browser_app_gives_the_same_text():
    """webapp/fpr.js holds the same table and wording as hierscope.calibration."""
    node, js = shutil.which("node"), Path(__file__).resolve().parents[1] / "webapp" / "fpr.js"
    if node is None or not js.exists():
        pytest.skip("node or webapp/fpr.js not available")
    names = sorted({a for t in MEASURED.values() for d in t.values() for a in d}) + ["unknown analysis"]
    cases = [[a, n, lay, k, e] for a in names for n in (2, 3, 5, 8, 9, 12) for lay in ("between", "within")
             for k in ("continuous", "positive_skewed", "count", "binary", "proportion") for e in (False, True)]
    code = ("require(process.argv[1]); const c = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
            "console.log(JSON.stringify(c.map(x => globalThis.FPR.measuredAccuracy(...x))));")
    out = subprocess.run([node, "-e", code, str(js)], input=json.dumps(cases), capture_output=True, text=True, encoding="utf-8", check=True)
    assert json.loads(out.stdout) == [measured_accuracy(*c) for c in cases]


def test_report_shows_measured_accuracy(tmp_path):
    from hierscope.design import Design
    from hierscope.html_report import html_report
    rng = np.random.default_rng(3)
    rows = []
    for g in ("A", "B"):
        for u in range(4):
            mu = rng.normal(0, 0.5)
            for f in range(3):
                mf = mu + rng.normal(0, 0.3)
                rows += [{"group": g, "unit": f"{g}{u}", "field": f"{g}{u}f{f}", "y": mf + rng.normal()} for _ in range(8)]
    df = pd.DataFrame(rows)
    out = tmp_path / "r.html"
    html_report(df, Design(unit="unit", group="group", subunit="field"), "y", out, models=False)
    txt = out.read_text(encoding="utf-8")
    assert "Measured accuracy with estimated components" in txt
    assert "calibration study:" in txt
    assert "continuous outcomes, groups between units, 4 units per group" in txt
