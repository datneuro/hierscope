"""Rows without an outcome do not count towards the design, and ties of the permutation test are found on any scale."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hierscope import Design, audit, icc_interval, predict_error_rates
from hierscope.design import usable_rows
from hierscope.html_report import collect, headline, html_report
from hierscope.stats import compare_by, permutation_test, recommend, unit_level_test

ROOT = Path(__file__).resolve().parents[1]
D = Design(unit="u", group="g")
SCALES = [(0, 1.0), (1e3, 1.0), (1e5, 1.0), (1e6, 1.0), (0, 1e-14), (0, 1e9)]


def web_p(tables):
    """Permutation p-values of the browser application for a list of tables."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not found")
    code = ("require('./webapp/fpr.js'); const T = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
            "console.log(JSON.stringify(T.map(t => globalThis.FPR.analyse(t, false).perm.p)))")
    return json.loads(subprocess.check_output([node, "-e", code], cwd=ROOT, text=True, encoding="utf-8",
                                              input=json.dumps([t.to_dict("records") for t in tables])))


def between(k, base, scale, n):
    return pd.DataFrame({"u": range(len(k)), "g": ["A"] * n + ["B"] * (len(k) - n), "y": base + scale * np.asarray(k) / 100})


def within(k, base, scale):
    n = len(k)
    return pd.DataFrame({"u": list(range(n)) * 2, "g": ["A"] * n + ["B"] * n,
                         "y": np.r_[np.full(n, base), base + scale * np.asarray(k) / 100]})


@pytest.mark.parametrize("base,scale", SCALES)
def test_permutation_p_equals_integer_enumeration(base, scale):
    rng = np.random.default_rng(1)
    tables, exact = [], []
    for sizes in ((4, 4), (3, 5), (5, 5)):
        for _ in range(15):
            n, m = sizes
            k = rng.integers(0, 60, n + m)  # hundredths: every comparison of sums is exact in integers
            stat = [abs(sum(c) * (n + m) - int(k.sum()) * n) for c in combinations(k.tolist(), n)]
            tables.append(between(k, base, scale, n))
            exact.append(np.mean(np.array(stat) >= stat[0]))
    for n in (5, 6, 8):
        for _ in range(15):
            k = rng.integers(-30, 60, n)
            stat = [abs(sum(s * int(v) for s, v in zip(signs, k))) for signs in product((1, -1), repeat=n)]
            tables.append(within(k, base, scale))
            exact.append(np.mean(np.array(stat) >= stat[0]))
    assert [permutation_test(t, D, "y")["p"] for t in tables] == pytest.approx(exact, abs=1e-12)
    assert web_p(tables) == pytest.approx(exact, abs=1e-12)


def test_large_values_do_not_hide_differences():
    """Integers, so that every sum is exact: a tolerance relative to the largest value took different sums for ties."""
    y = [0, 1, 2, 3, 4, 5, 6, 10**9]
    t = pd.DataFrame({"u": range(8), "g": list("AAAABBBB"), "y": y})
    pairs = pd.DataFrame({"u": list(range(6)) * 2, "g": ["A"] * 6 + ["B"] * 6, "y": [0] * 6 + [1, 2, 3, 4, 5, 6]})
    unused = pd.concat([pairs, pd.DataFrame({"u": [6], "g": ["A"], "y": [10**14]})], ignore_index=True)
    base = pairs.assign(y=pairs.y + np.where(pairs.u == 0, 10**14, 0))  # a complete pair at a high level
    tables, exact = [t, pairs, unused, base], [2 / 70, 2 / 64, 2 / 64, 2 / 64]
    assert [permutation_test(x, D, "y")["p"] for x in tables] == exact
    assert web_p(tables) == pytest.approx(exact, abs=1e-12)


def test_ties_after_a_log_transform():
    # 1.1 * 1.2 = 1.32 * 1: the sums of the logs are equal, although one of the values has log 0
    t = pd.DataFrame({"u": range(4), "g": list("AABB"), "y": [1.1, 1.2, 1.32, 1.0]})
    assert permutation_test(t, D, "y", transform=np.log)["p"] == 1


def test_random_rearrangements_also_find_ties():
    k = np.array([81, 85, 55, 97, 0, 11, 72, 31])
    p = [permutation_test(between(k, b, 1.0, 4), D, "y", n_perm=60, seed=2)["p"] for b in (0, 1e5)]
    q = [permutation_test(within(k, b, 1.0), D, "y", n_perm=60, seed=2)["p"] for b in (0, 1e5)]
    assert p[0] == p[1] and q[0] == q[1]


def test_equal_values_give_p_one():
    for t in (between([7] * 8, 1e5, 1.0, 4), within([0] * 6, 0.1, 1.0), between([0] * 8, 0, 1.0, 4)):
        assert permutation_test(t, D, "y")["p"] == 1 and web_p([t]) == [1]


def nested(seed=0, within_units=False):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(8):
        e = rng.normal(0, 0.6)
        for g in ("A", "B") if within_units else ("AB"[u % 2],):
            for s in range(3):
                f = rng.normal(0, 0.4)
                rows += [{"u": f"m{u}", "g": g, "s": f"{g}{s}", "y": 5 + e + f + rng.normal()} for _ in range(6)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("within_units", [False, True])
def test_rows_without_outcome_change_nothing(within_units):
    d = Design(unit="u", group="g", subunit="s")
    full = nested(within_units=within_units)
    full.loc[np.random.default_rng(3).choice(len(full), 14, replace=False), "y"] = np.nan
    full.loc[5, "y"] = np.inf
    kept = full[np.isfinite(full.y)]
    pd.testing.assert_frame_equal(predict_error_rates(full, d, "y", B=50), predict_error_rates(kept, d, "y", B=50))
    assert icc_interval(full, d, "y", B=200) == icc_interval(kept, d, "y", B=200)
    assert recommend(full, d, "y") == recommend(kept, d, "y")
    a, b = (collect(t, d, "y", models=False, intervals=20) for t in (full, kept))
    pd.testing.assert_frame_equal(a["comparison"], b["comparison"])
    pd.testing.assert_frame_equal(a["fpr"], b["fpr"])
    assert a["audit"].variance == b["audit"].variance and a["audit"].summary == b["audit"].summary
    assert a["recommendation"] == b["recommendation"]


def test_empty_row_in_the_other_group_keeps_the_design():
    t = between([81, 85, 55, 97, 0, 11, 72, 31], 0, 1.0, 4)
    extra = pd.concat([t] + [pd.DataFrame({"u": [u], "g": [g], "y": [np.nan]}) for u, g in ((0, "B"), (5, "A"))])
    for fn in (unit_level_test, permutation_test):
        assert fn(extra, D, "y") == fn(t, D, "y")
    assert recommend(extra, D, "y") == recommend(t, D, "y")
    by = compare_by(pd.concat([extra.assign(region="x"), t.assign(region="z")]), D, "y", "region", test=permutation_test)
    assert by.p.nunique() == 1


@pytest.mark.parametrize("column", ["u", "g", "s"])
@pytest.mark.parametrize("blank", [None, "", "  "])
def test_blank_labels_are_missing(column, blank):
    d = Design(unit="u", group="g", subunit="s", reference="A")
    t = nested()
    t[column] = t[column].astype(object)
    rows = t.index[[0, 20]]  # one row of each group
    kept = t.drop(rows)
    t.loc[rows, column] = blank
    for fn in (unit_level_test, permutation_test):
        assert fn(t, d, "y") == fn(kept, d, "y")
    a, b = (collect(x, d, "y", models=False, intervals=10) for x in (t, kept))
    assert a["audit"].summary == b["audit"].summary and a["recommendation"] == b["recommendation"]
    pd.testing.assert_frame_equal(a["comparison"], b["comparison"])


def test_white_space_around_labels_does_not_make_new_units():
    d = Design(unit="u", group="g", subunit="s", reference="A ")
    t = nested()
    messy = t.assign(**{c: [v + " " if i % 3 == 0 else v for i, v in enumerate(t[c])] for c in ("u", "g", "s")})
    assert unit_level_test(messy, d, "y") == unit_level_test(t, d, "y")
    assert d.summary(messy) == d.summary(t)


@pytest.mark.parametrize("transform", ["recommended", None, "log", "log1p"])
def test_main_result_keeps_zero_counts_on_every_chosen_scale(transform):
    """The recommended test on log(1 + count) must not lose the zeros because the log scale was chosen for the rest."""
    t = pd.DataFrame({"g": np.repeat(["A", "B"], 16), "u": np.repeat(range(8), 4),
                      "count": [v for x in range(4, 8) for v in (0, 0, 0, x)] + list(np.repeat(range(4, 8), 4))})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = collect(t, D, "count", transform=transform, models=False, intervals=10)
    kind, test, scale = headline(r)
    assert (kind, scale) == ("primary", "log1p")
    assert test["p"] == unit_level_test(t, D, "count", transform=np.log1p)["p"] < 0.001
    assert r["audit"].n_rows == (20 if transform == "log" else 32)
    text = " ".join(r["audit"].messages)
    assert ("12 of 32 rows were left out" in text and "with 32 rows" in text) == (transform == "log")


def test_log_of_zero_counts_as_missing_for_the_layout():
    t = between([81, 85, 55, 97, 10, 11, 72, 31], 0, 1.0, 4)
    extra = pd.concat([t, pd.DataFrame({"u": [0], "g": ["B"], "y": [0.0]})])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in (unit_level_test, permutation_test):
            assert fn(extra, D, "y", transform=np.log) == fn(t, D, "y", transform=np.log)


def test_no_p_value_without_units_to_rearrange():
    # unit 0 has both groups in different rows only: no unit is complete once its missing values are removed
    t = pd.DataFrame({"u": [0, 0, 1, 2], "g": ["A", "B", "A", "B"], "y": [1.0, np.nan, 2.0, 3.0]})
    assert permutation_test(t, D, "y")["method"] == "unit-level permutation"
    empty = pd.DataFrame({"u": [0, 1, 2, 3], "g": ["A", "A", "B", "B"], "y": [1.0, 2.0, np.nan, np.nan]})
    with pytest.warns(UserWarning, match="no values in group 'B'"):
        r = permutation_test(empty, D, "y")
    assert np.isnan(r["p"]) and np.isnan(r["min_p"])
    with pytest.raises(ValueError, match="no rows left"):
        usable_rows(empty.assign(y=np.nan), D, "y")


def test_report_states_the_rows_left_out():
    d = Design(unit="u", group="g", subunit="s")
    t = nested()
    t.loc[[1, 2, 3], "y"] = np.nan
    assert "3 of 144 rows were left out" in html_report(t, d, "y", models=False, intervals=20)
    assert any("3 of 144 rows" in m for m in audit(t, d, "y", intervals=0).messages)
    assert not any("left out" in m for m in audit(nested(), d, "y", intervals=0).messages)


def test_archived_source_of_the_calibration_study_is_unchanged():
    """Fails in a clone in which Git converted line endings (see .gitattributes)."""
    folder = ROOT / "benchmarks" / "gd2_calibration"
    if not folder.is_dir():
        pytest.skip("benchmarks are not included")
    sums = [line.split() for line in (folder / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if line[0] != "#"]
    files = [(h, folder / name.replace("hierscope/", "source_as_run/", 1)) for h, name in sums]
    assert len(files) == 8
    assert not [str(f) for h, f in files if hashlib.sha256(f.read_bytes()).hexdigest() != h]


@pytest.mark.parametrize("level", [10**5, 2 * 10**14, 10**15])
def test_whole_numbers_at_a_high_level_are_compared_exactly(level):
    t = pd.DataFrame({"u": range(8), "g": list("AAAABBBB"), "y": [level + i for i in range(8)]})
    # three rows per unit: the unit means are fractions
    rows = pd.DataFrame([dict(u=u, g="A" if u < 4 else "B", y=level + 3 * u + k) for u in range(8) for k in (0, 0, 1)])
    # paired, each unit at its own level
    pairs = pd.DataFrame([dict(u=u, g=g, y=u * level + (u + 1) * (g == "B")) for u in range(6) for g in "AB"])
    tables, exact = [t, rows, pairs], [2 / 70, 2 / 70, 2 / 64]
    assert [permutation_test(x, D, "y")["p"] for x in tables] == exact
    assert web_p(tables) == pytest.approx(exact, abs=1e-12)


def test_recommended_counts_when_a_whole_group_is_zero_and_log_was_chosen(tmp_path):
    t = pd.DataFrame({"g": np.repeat(["A", "B"], 16), "u": np.repeat(range(8), 4), "count": [0] * 16 + list(np.repeat(range(4, 8), 4))})
    exact = unit_level_test(t, D, "count", transform=np.log1p)["p"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = collect(t, D, "count", transform="log", models=False, intervals=10)
        html_report(t, D, "count", tmp_path / "r.html", transform="log", models=False, intervals=10)
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    kind, test, scale = headline(r)
    assert (kind, scale, r["audit"].n_rows) == ("primary", "log1p", 16)
    assert test["p"] == exact < 0.001
    assert "with 32 rows" in " ".join(r["audit"].messages) and "with 32 rows" in page


# the browser application itself, with the few parts of a page that it needs
PAGE = r"""
global.window = global; const els = {};
const el = id => els[id] = els[id] || { addEventListener() {}, querySelector() { return {}; },
  elements: new Proxy({ k: { value: "between" }, tr: { value: "auto" } }, { get(o, k) { return o[k] || (o[k] = { value: "" }); } }) };
global.document = { getElementById: el, querySelectorAll() { return []; }, querySelector() { return { value: "r" }; }, addEventListener() {} };
require("./webapp/fpr.js"); require("./webapp/app.js");
console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(0, "utf8")).map(([csv, scale]) => {
  el("data").elements.tr.value = scale; window.hierscope.openTable(csv, "t.csv");
  if (el("derr").textContent) throw Error(el("derr").textContent);
  const r = el("code").textContent; document.querySelector = () => ({ value: "py" });
  window.hierscope.openTable(csv, "t.csv"); const py = el("code").textContent; document.querySelector = () => ({ value: "r" });
  return [el("dout").innerHTML, r, py]; })));
"""
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
AREA = [1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 5.5]
CLEAN = "mouse,group,image,area\n" + "".join(
    f"m{i},{'A' if i < 4 else 'B'},{s},{y + d:.2f}\n" for i, y in enumerate(AREA) for s, d in (("a", 0), ("a", 0.05), ("b", 0.02)))
EXTRA = {"blank ID": ",A,a,0\n", "white space": '"  ",A,a,0\n', "NA": "NA,A,a,0\n", "blank group": "m1,,a,0\n", "blank image": "m1,A,,0\n",
         "no value": "m1,A,a,\n", "text value": "m1,A,a,NA\n", "short row": "Total\n"}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not found")
def test_browser_application_and_its_exported_code_leave_out_the_same_rows(tmp_path):
    """Rows without a label must not change the scale, the number of animals or p, in the page and in the code it exports."""
    cases = [(CLEAN, "auto")] + [(CLEAN + x, "auto") for x in EXTRA.values()]
    cases += [(CLEAN + "".join(EXTRA.values()), s) for s in ("id", "log", "log1p")]
    cases += [(CLEAN + "m1,A,a,0\n", "log"), ((CLEAN + EXTRA["blank ID"]).replace(",", ";"), "auto"),
              (CLEAN.replace("m1,A", '" m1 ","A "') + EXTRA["NA"], "auto")]
    out = json.loads(subprocess.check_output(["node", "-e", PAGE], cwd=ROOT, input=json.dumps(cases), text=True, encoding="utf-8"))
    shown = [re.search(r'<p class="big">p = ([^<]+)', page).group(1) for page, _, _ in out]
    assert len(set(shown[:9])) == 1 and set(shown[-3:]) == {shown[0]}  # the log scale each time
    for (page, _, _), extra in zip(out[1:9], EXTRA):
        assert "1 rows without a usable value were left out" in page, extra
    rscript = shutil.which("Rscript")
    for (csv, _), p, (_, r, py) in zip(cases, shown, out):
        (tmp_path / "t.csv").write_text(csv, encoding="utf-8")
        text = subprocess.run([sys.executable, "-c", py.split("print(audit(")[0] + "print(unit_level_test(df, d, "
                               + re.search(r"unit_level_test\(df, d, (.+?)\)", py).group(1) + ')["p"])'],
                              cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", check=True, env=ENV).stdout
        assert float(text) == pytest.approx(float(p), abs=6e-4 if float(p) >= 0.1 else 6e-5)
        if rscript:
            unit = r.split("# 2. mixed model")[0].replace("library(lmerTest)\n", "")
            (tmp_path / "unit.R").write_text(unit + 'cat("UNITS", nrow(ani))\n', encoding="utf-8")
            text = subprocess.run([rscript, "--vanilla", "unit.R"], cwd=tmp_path,
                                  capture_output=True, text=True, encoding="utf-8", check=True).stdout
            assert "UNITS 8" in text
            assert float(re.search(r"p-value = ([.0-9]+)", text).group(1)) == pytest.approx(float(p), abs=6e-4)


@pytest.mark.skipif(not (shutil.which("node") and shutil.which("Rscript")), reason="Needs Node.js and R")
def test_web_r_welch_contrast_and_interval(tmp_path):
    """Use the same B minus A contrast for the unit test and the regression coefficient."""
    [(page, r, _)] = json.loads(subprocess.check_output(
        ["node", "-e", PAGE], cwd=ROOT, input=json.dumps([(CLEAN, "id")]), text=True, encoding="utf-8"))
    assert "Difference B − A" in page
    (tmp_path / "t.csv").write_text(CLEAN, encoding="utf-8")
    unit = r.split("# 2. mixed model")[0].replace("library(lmerTest)\n", "")
    (tmp_path / "unit.R").write_text(unit, encoding="utf-8")
    (tmp_path / "run.R").write_text('z <- source("unit.R", encoding = "UTF-8")$value\n'
                                    'cat(sprintf("%.14g", c(z$statistic, z$conf.int, z$p.value)))\n', encoding="utf-8")
    got = subprocess.check_output(["Rscript", "--vanilla", "run.R"], cwd=tmp_path, text=True, encoding="utf-8")
    d = Design(unit="mouse", group="group", subunit="image", reference="A")
    test = unit_level_test(pd.read_csv(tmp_path / "t.csv"), d, "area")
    assert test["estimate"] > 0
    assert [float(x) for x in got.split()] == pytest.approx(
        [test[k] for k in ("statistic", "lo", "hi", "p")])


@pytest.mark.skipif(not shutil.which("node"), reason="Needs Node.js")
def test_web_cannot_save_an_old_result_after_error():
    script = PAGE.split("console.log(JSON.stringify(")[0] + r"""
const good = require("fs").readFileSync(0, "utf8");
const app = window.hierscope;
for (const bad of ["mouse,group,area\nm1,A,2\nm2,B,4\nm3,A,5", "bad header", ""]) {
  app.openTable(good, "first.csv");
  if (!app.hasResult()) throw Error("Missing initial result");
  app.openTable(bad, "second.csv");
  if (app.hasResult() || el("dout").innerHTML.includes('class="big"') || app.reportHTML() !== null)
    throw Error("A failed analysis left a previous result visible or exportable");
}
"""
    subprocess.run(["node", "-e", script], cwd=ROOT, input=CLEAN, text=True, encoding="utf-8", check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Needs Node.js")
def test_web_shows_the_last_file_that_was_chosen():
    """Files are read in the background: a large first file must not replace the second one when it is ready later."""
    script = PAGE.split("console.log(JSON.stringify(")[0] + r"""
const good = require("fs").readFileSync(0, "utf8"), ready = {};
const file = (name, size) => ({ name, size: size || 1, text: () => new Promise((yes, no) => { ready[name] = { yes, no }; }) });
const choose = f => el("file").onchange.call({ files: [f] }), app = window.hierscope, tick = () => new Promise(r => setTimeout(r));
const check = (ok, what) => { if (!ok) { console.error(what); process.exit(1); } };
(async () => {
  choose(file("first.csv")); choose(file("second.csv"));
  ready["second.csv"].yes(good); await tick();
  ready["first.csv"].yes("mouse,group,area\nm1,A,2\nm2,B,4"); await tick();
  check(app.hasResult() && el("code").textContent.includes("second.csv"), "the first file replaced the second");
  choose(file("large.csv", 6e7)); check(!app.hasResult() && /50 MB/.test(el("derr").textContent), "result kept after a file that is too large");
  app.openTable(good, "third.csv"); choose(file("broken.csv")); ready["broken.csv"].no(Error()); await tick();
  check(!app.hasResult() && /could not be read/.test(el("derr").textContent), "result kept after a file that cannot be read");
})();
"""
    subprocess.run(["node", "-e", script], cwd=ROOT, input=CLEAN, text=True, encoding="utf-8", check=True)
