"""check_r reports the R set-up; skipped when no R is installed."""

import os
import sys

import pytest

from hierscope import Design
from hierscope.simulate import simulate_continuous
from hierscope.stats import RError, check_r, find_rscript, fit, rbridge


@pytest.mark.skipif(find_rscript() is None, reason="no Rscript found")
def test_check_r_reports_packages():
    r = check_r(find_rscript())
    assert r["r"].startswith("R version")
    assert {"jsonlite", "lme4", "brms", "cmdstanr"} <= set(r["packages"])
    assert isinstance(r["ready_bayes"], bool)


def test_check_r_missing_rscript(monkeypatch):
    monkeypatch.delenv("HIERSCOPE_RSCRIPT_BAYES", raising=False)
    r = check_r("this-rscript-does-not-exist")
    assert r["ready_lme4"] is False and "error" in r


def test_newest_r_is_found_in_every_windows_folder(tmp_path, monkeypatch):
    def install(folder, version):
        p = tmp_path / folder / "R" / f"R-{version}" / "bin" / "Rscript.exe"
        p.parent.mkdir(parents=True)
        p.touch()
        return str(p)

    monkeypatch.setenv("ProgramFiles", str(tmp_path / "Program Files"))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "Program Files (x86)"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.delenv("HIERSCOPE_RSCRIPT", raising=False)
    monkeypatch.setattr(rbridge.shutil, "which", lambda name: None)
    old32 = install("Program Files (x86)", "3.6.3")
    assert find_rscript() == old32
    install("Program Files", "4.9.1")
    install("Program Files", "devel")
    new = install("Program Files", "4.10.0")  # newer than 4.9.1, although it sorts before it as text
    assert find_rscript() == new
    user = install("Local/Programs", "4.10.1")  # installed without administrator rights
    assert find_rscript() == user
    # PATH comes before the folders, HIERSCOPE_RSCRIPT before PATH
    monkeypatch.setattr(rbridge.shutil, "which", lambda name: "on-path")
    assert find_rscript() == "on-path"
    monkeypatch.setenv("HIERSCOPE_RSCRIPT", old32)
    assert find_rscript() == old32


@pytest.mark.skipif(find_rscript() is None, reason="no Rscript found")
def test_check_r_without_jsonlite_names_the_missing_packages(monkeypatch):
    # an R without jsonlite is reported as such, not as an R that does not start
    monkeypatch.setattr(rbridge, "_CHECK_R", rbridge._CHECK_R.replace('v <- sapply(pk, function(p) if (', 'v <- sapply(pk, function(p) if (FALSE && '))
    r = check_r(find_rscript())
    assert "error" not in r and r["r"].startswith("R version")
    assert r["packages"]["jsonlite"] == "" and r["packages"]["lme4"] == "" and not r["ready_lme4"]


def test_r_with_the_packages_is_preferred_to_the_newest(monkeypatch):
    lmm, count = ("jsonlite", "lme4", "lmerTest"), ("jsonlite", "glmmTMB")
    have = {}
    started = []

    def fake_check(rscript):
        started.append(rscript)
        return {"packages": {p: "1" for p in have.get(rscript, ())}}

    monkeypatch.delenv("HIERSCOPE_RSCRIPT", raising=False)
    monkeypatch.setattr(rbridge.shutil, "which", lambda name: None)
    monkeypatch.setattr(rbridge, "check_r", fake_check)
    monkeypatch.setattr(rbridge, "_CHOSEN", {})
    r42, r44, r45 = (f"C:/Program Files/R/R-{v}/bin/Rscript.exe" for v in ("4.2.0", "4.4.1", "4.5.3"))
    monkeypatch.setattr(rbridge, "_windows_rscripts", lambda: [r42, r45, r44])
    assert find_rscript() == r45  # none has the packages: the newest
    have[r42] = lmm
    assert find_rscript() == r42  # packages installed in the meantime are seen
    started.clear()
    assert find_rscript() == r42 and not started  # R is not started again for every fit
    rbridge._CHOSEN.clear()
    have[r44] = lmm
    assert find_rscript() == r44  # the newest of those with the same packages
    rbridge._CHOSEN.clear()
    have[r42] = lmm + count
    assert find_rscript() == r42  # both kinds of model
    rbridge._CHOSEN.clear()
    have[r45] = ("lme4", "lmerTest", "glmmTMB")  # unusable without jsonlite
    assert find_rscript() == r42
    monkeypatch.setattr(rbridge, "_windows_rscripts", lambda: [r45])
    started.clear()
    assert find_rscript() == r45 and not started  # a single R needs no comparison


def test_r_messages_are_read_as_utf8(tmp_path):
    msg = "there is no package called \u2018lme4\u2019"
    script = tmp_path / "fake_r.py"  # the last byte is not valid UTF-8 (R before 4.2 on Windows)
    script.write_text(f"import sys\nsys.stderr.buffer.write({msg.encode('utf-8')!r} + b' \\x93')\nsys.exit(1)\n",
                      encoding="utf-8")
    if os.name == "nt":
        fake = tmp_path / "Rscript.bat"
        fake.write_text(f'@"{sys.executable}" "{script}"\n@exit /b %errorlevel%\n')
    else:
        fake = tmp_path / "Rscript"
        fake.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}"\n')
        fake.chmod(0o755)
    df = simulate_continuous(3, 3, 3, rng=0)
    with pytest.raises(RError, match=msg):
        fit(df, Design(unit="unit", group="group", subunit="subunit"), "y", rscript=str(fake))
    assert msg in check_r(str(fake))["error"]
