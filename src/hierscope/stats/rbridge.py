"""Bridge to mixed models in R (lme4/lmerTest, glmmTMB, brms) via Rscript.

Data and a JSON specification are written to a temporary folder, ``hs_fit.R``
fits the model (once, or once per replicate when ``rep`` is given, which makes
simulation studies fast) and writes one row per fixed-effect term.

Configuration through environment variables:

* ``HIERSCOPE_RSCRIPT`` - path to Rscript (otherwise PATH, then the usual install
  locations: ``R/R-*/bin/Rscript.exe`` in the Program Files folders or in
  ``%LOCALAPPDATA%/Programs`` on Windows, where the newest R that has the packages for
  mixed models is taken, or the newest one if none has; the R.framework, Homebrew or
  ``/usr/local/bin`` on macOS, ``/usr/bin`` on Linux);
* ``HIERSCOPE_RLIB``    - extra R library path placed first in ``.libPaths()``.

Small-sample inference. lme4 and glmmTMB report Wald *z* tests for generalized
models, which ignore the uncertainty of the variance components and are
anti-conservative with few units. By default (``df_method="auto"``) the bridge
keeps Satterthwaite degrees of freedom where lmerTest provides them and
otherwise refers the Wald statistic to a *t* distribution with between-within
degrees of freedom (see :func:`between_within_df`). The uncorrected p-value is
kept in ``p_wald``. Because between-within degrees of freedom remove only part
of the excess false positives of count GLMMs with few units, ``bootstrap=B``
adds a parametric bootstrap likelihood-ratio test of the group factor
(:func:`bootstrap_test`).
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import warnings
from collections import Counter
from importlib import resources
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy import stats

from ..design import GROUP, SUBUNIT, UNIT, Design

ENGINES = ("lme4", "glmmTMB", "brms")
FAMILIES = ("gaussian", "poisson", "nbinom2", "nbinom1", "binomial", "beta", "lognormal")
DF_METHODS = ("auto", "wald", "between-within")

# How R is started: its output is read as UTF-8 whatever the locale of Python (R messages have curly quotes), and
# no console window opens on Windows when Python itself has none (napari started with pythonw).
_R_RUN = dict(capture_output=True, text=True, encoding="utf-8", errors="replace",
              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _column_level(x: pd.Series, p: pd.DataFrame, has_subunit: bool) -> str:
    """Highest sampling level at which ``x`` is constant: 'unit', 'subunit' or 'row'."""
    if int(x.groupby(p[UNIT], observed=True).nunique(dropna=False).max()) <= 1:
        return "unit"
    if has_subunit and int(x.groupby(p[SUBUNIT], observed=True).nunique(dropna=False).max()) <= 1:
        return "subunit"
    return "row"


def term_levels(p: pd.DataFrame, design: Design, terms: Iterable[str]) -> dict:
    """Map fixed-effect term names returned by R to the level at which they vary."""
    has_sub = bool(design.subunit)
    sources = {}
    if design.group:
        sources[GROUP] = _column_level(p[GROUP], p, has_sub)
    for c in design.covariates:
        sources[c] = _column_level(p[c], p, has_sub)
    out = {}
    for t in terms:
        if not isinstance(t, str):
            continue
        if t == "(Intercept)":
            out[t] = "unit"
            continue
        match = max((s for s in sources if t.startswith(s)), key=len, default=None)
        out[t] = sources[match] if match else "row"
    return out


def between_within_df(p: pd.DataFrame, design: Design, terms: Iterable[str], subunit_in_model: bool,
                      unit_by_group: bool = False) -> dict:
    """Between-within denominator degrees of freedom for each fixed-effect term.

    A term that is constant within units is tested against the number of units
    minus the number of unit-level fixed effects (intercept included); a term
    that varies between subunits within units, against the number of subunits
    minus units minus subunit-level effects; other terms against the residual
    stratum. This follows the between-within approximation (SAS DDFM=BW;
    Li & Redden 2015, BMC Med Res Methodol 15:38) and is an approximation,
    not an exact small-sample test. With ``unit_by_group`` (a random effect for
    every unit x group cell in within-unit designs), group terms are tested
    against the number of unit x group cells minus the number of units minus
    the number of group terms.
    """
    levels = term_levels(p, design, terms)
    k = Counter(levels.values())
    n_u = int(p[UNIT].nunique())
    n_s = int(p[SUBUNIT].nunique()) if design.subunit else n_u
    n = len(p)
    out = {}
    group_terms = [t for t in levels if design.group and isinstance(t, str) and t.startswith(GROUP)]
    n_ug = int(p.groupby([UNIT, GROUP], observed=True).ngroups) if (unit_by_group and design.group) else 0
    for t, lev in levels.items():
        if unit_by_group and t in group_terms and lev != "unit":
            out[t] = max(int(n_ug - n_u - len(group_terms)), 1)
            continue
        if lev == "unit":
            d = n_u - k["unit"]
        elif lev == "subunit" and subunit_in_model:
            d = n_s - n_u - k["subunit"]
        elif subunit_in_model:
            d = n - n_s - k["row"]
        else:
            d = n - n_u - k["subunit"] - k["row"]
        out[t] = max(int(d), 1)
    return out


def _apply_df(out: pd.DataFrame, p: pd.DataFrame, design: Design, subunit_in_model, rep: Optional[str],
              df_method: str, level: float, unit_by_group: bool = False) -> pd.DataFrame:
    out = out.copy()
    out["p_wald"] = np.nan
    out["df_method"] = np.where(out["df"].notna(), "satterthwaite", "wald")
    if (out["engine"] == "brms").all():
        out["df_method"] = "bayes"
        return out
    if df_method == "wald":
        return out
    parts = {None: p} if not rep else {str(k): g for k, g in p.groupby(rep)}
    for key, g in parts.items():
        idx = out.index if key is None else out.index[out["rep"].astype(str) == key]
        rows = out.loc[idx]
        rows = rows[rows["term"].notna() & rows["statistic"].notna()]
        if df_method == "auto":
            rows = rows[rows["df"].isna()]
        if rows.empty:
            continue
        sub = subunit_in_model.get(key, True) if isinstance(subunit_in_model, dict) else subunit_in_model
        dfs = between_within_df(g, design, rows["term"], bool(sub), unit_by_group=unit_by_group)
        d = rows["term"].map(dfs).astype(float)
        q = stats.t.ppf(0.5 + level / 2, d)
        out.loc[rows.index, "p_wald"] = rows["p"]
        out.loc[rows.index, "df"] = d
        out.loc[rows.index, "p"] = 2 * stats.t.sf(rows["statistic"].abs(), d)
        out.loc[rows.index, "lo"] = rows["estimate"] - q * rows["se"]
        out.loc[rows.index, "hi"] = rows["estimate"] + q * rows["se"]
        out.loc[rows.index, "df_method"] = "between-within"
    return out


class RError(RuntimeError):
    pass


def _rows_per_rep(d: pd.DataFrame, rep: Optional[str]) -> dict:
    if not rep:
        return {None: len(d)}
    return {str(k): int(v) for k, v in d.groupby(rep, dropna=True).size().items()}


def model_rows(p: pd.DataFrame, response: str, cols: list, transform: Optional[str] = None,
               offset: Optional[str] = None, family: Optional[str] = None) -> pd.DataFrame:
    """Rows that the model can use: no missing value in ``cols``, a finite response after
    ``transform`` (``log`` needs y > 0, ``log1p`` y > -1), a positive finite offset and a
    response in the range of the family (counts >= 0, binomial 0 or 1, lognormal > 0, beta in (0, 1)).

    R would drop or reject the other rows; dropping them here lets the model, the
    between-within degrees of freedom and ``n_obs`` use the same rows. A warning
    reports how many rows were dropped.
    """
    ok = p[cols].notna().all(axis=1)
    y = pd.to_numeric(p[response], errors="coerce")
    ok &= np.isfinite(y)
    if transform == "log":
        ok &= y > 0
    elif transform == "log1p":
        ok &= y > -1
    if offset:
        o = pd.to_numeric(p[offset], errors="coerce")
        ok &= np.isfinite(o) & (o > 0)
    if family in ("poisson", "nbinom2", "nbinom1"):
        ok &= y >= 0
    elif family == "binomial":  # one Bernoulli outcome per row
        ok &= y.isin([0, 1])
    elif family == "lognormal":
        ok &= y > 0
    elif family == "beta":
        ok &= (y > 0) & (y < 1)
    n_drop = int((~ok).sum())
    if n_drop:
        warnings.warn(f"{n_drop} of {len(p)} rows dropped before model fitting (missing values, "
                      f"non-finite response after transform, or non-positive offset)", stacklevel=3)
    return p.loc[ok]


def _windows_rscripts() -> list:
    """Rscript.exe of every R installed for all users or for this user only (no administrator rights)."""
    env = os.environ.get
    roots = (env("ProgramFiles") or "C:/Program Files", env("ProgramFiles(x86)") or "C:/Program Files (x86)",
             os.path.join(env("LOCALAPPDATA") or os.path.expanduser("~/AppData/Local"), "Programs"))
    return [p for r in roots for p in glob.glob(os.path.join(glob.escape(r), "R", "R-*", "bin", "Rscript.exe"))]


def _r_version(rscript: str) -> tuple:
    """Version in the folder name as numbers, so that R-4.10.0 is newer than R-4.9.1; () without one (R-devel)."""
    m = re.match(r"R-(\d+(?:\.\d+)*)", Path(rscript).parent.parent.name)
    return tuple(int(v) for v in m.group(1).split(".")) if m else ()


_MODEL_PACKAGES = (("jsonlite", "lme4", "lmerTest"), ("jsonlite", "glmmTMB"))
_CHOSEN = {}  # the R chosen among several, so that not every fit starts each R; check_r() looks again


def _r_with_packages(cands: list) -> str:
    """Of several installed R, the newest one that can fit the mixed models; the newest one if none can.

    Every R version has its own package library, so the newest R is often one without lme4. An R with the packages
    for both lme4 and glmmTMB models comes before an R with the packages for only one of them.
    """
    cands = sorted(cands, key=_r_version, reverse=True)
    if len(cands) == 1:
        return cands[0]
    key = (*cands, os.environ.get("HIERSCOPE_RLIB"))
    if key not in _CHOSEN:
        best, n_best = cands[0], 0
        for c in cands:
            pk = check_r(c)["packages"]
            n = sum(all(pk.get(p) for p in need) for need in _MODEL_PACKAGES)
            if n > n_best:
                best, n_best = c, n
            if n == len(_MODEL_PACKAGES):
                break
        if not n_best:  # not kept: packages may be installed while Python runs
            return best
        _CHOSEN[key] = best
    return _CHOSEN[key]


def find_rscript() -> Optional[str]:
    env = os.environ.get("HIERSCOPE_RSCRIPT")
    if env and Path(env).exists():
        return env
    which = shutil.which("Rscript")
    if which:
        return which
    # Programs started from a desktop launcher (IDEs on macOS in particular) often
    # do not inherit the shell PATH, so look in the usual install locations too.
    cands = _windows_rscripts()
    if cands:
        return _r_with_packages(cands)
    for c in ("/Library/Frameworks/R.framework/Resources/bin/Rscript", "/opt/homebrew/bin/Rscript",
              "/usr/local/bin/Rscript", "/usr/bin/Rscript"):
        if Path(c).exists():
            return c
    return None


_CHECK_R = r"""
pk <- c("jsonlite", "lme4", "lmerTest", "glmmTMB", "brms", "posterior", "cmdstanr", "rstan")
v <- sapply(pk, function(p) if (requireNamespace(p, quietly = TRUE)) as.character(packageVersion(p)) else "")
cs <- if (nzchar(v[["cmdstanr"]])) tryCatch(cmdstanr::cmdstan_path(), error = function(e) "") else ""
tc <- if (nzchar(cs)) tryCatch({cmdstanr::check_cmdstan_toolchain(quiet = TRUE); "ok"},
                               error = function(e) conditionMessage(e)) else ""
if (nzchar(v[["jsonlite"]])) {
  cat(jsonlite::toJSON(list(r = R.version.string, packages = as.list(v), cmdstan = cs, toolchain = tc),
                       auto_unbox = TRUE))
} else {  # without jsonlite: only names and version numbers, which need no escaping
  cat(sprintf('{"r": "%s", "packages": {%s}, "cmdstan": "", "toolchain": ""}', R.version.string,
              paste(sprintf('"%s": "%s"', pk, v), collapse = ", ")))
}
"""


def check_r(rscript: Optional[str] = None) -> dict:
    """Report which R, R packages and Stan back-end hierscope will use.

    Returns a dict with ``rscript``, ``r`` (version), ``packages`` (name -> version,
    "" when missing), ``cmdstan`` (CmdStan path or "") and ``toolchain`` ("ok", or
    the error from ``cmdstanr::check_cmdstan_toolchain``), plus ``ready_lme4``,
    ``ready_glmmtmb`` and ``ready_bayes``. ``rscript`` defaults to
    ``HIERSCOPE_RSCRIPT_BAYES`` and then :func:`find_rscript`.
    """
    if not rscript:
        _CHOSEN.clear()
        rscript = os.environ.get("HIERSCOPE_RSCRIPT_BAYES") or find_rscript()
    out = {"rscript": rscript, "r": None, "packages": {}, "cmdstan": "", "toolchain": "",
           "ready_lme4": False, "ready_glmmtmb": False, "ready_bayes": False}
    if not rscript:
        out["error"] = "Rscript not found; install R (>= 4.2) or set HIERSCOPE_RSCRIPT"
        return out
    code = _CHECK_R
    if os.environ.get("HIERSCOPE_RLIB"):
        lib = os.environ["HIERSCOPE_RLIB"].replace("\\", "/")
        code = f'.libPaths(c("{lib}", .libPaths()))\n' + code
    with tempfile.TemporaryDirectory(prefix="hierscope_check_") as tmp:
        script = Path(tmp, "check.R")
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run([rscript, "--vanilla", str(script)], timeout=300, **_R_RUN)
        except (OSError, subprocess.TimeoutExpired) as e:
            out["error"] = f"could not run {rscript}: {e}"
            return out
    lines = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not lines:
        out["error"] = proc.stderr[-1500:] or "R stopped without a message"
        return out
    res = json.loads(lines[-1])
    pk = res["packages"]
    out.update(r=res["r"], packages=pk, cmdstan=res["cmdstan"], toolchain=res["toolchain"])
    out["ready_lme4"] = all(pk.get(p) for p in ("jsonlite", "lme4", "lmerTest"))
    out["ready_glmmtmb"] = bool(pk.get("jsonlite") and pk.get("glmmTMB"))
    stan = (pk.get("cmdstanr") and out["cmdstan"] and out["toolchain"] == "ok") or pk.get("rstan")
    out["ready_bayes"] = bool(pk.get("jsonlite") and pk.get("brms") and pk.get("posterior") and stan)
    return out


def _script_path() -> str:
    return str(resources.files("hierscope.stats").joinpath("R/hs_fit.R"))


def _cells(p: pd.DataFrame, by: list) -> pd.DataFrame:
    """Rows and subunits per unit x group cell (per replicate when ``by`` is not empty)."""
    keys = by + [UNIT, GROUP]
    out = p.groupby(keys, observed=True).size().rename("rows").reset_index()
    if SUBUNIT in p.columns:
        s = p.groupby(keys, observed=True)[SUBUNIT].nunique().rename("subunits").reset_index()
        out = out.merge(s, on=keys)
    return out


def within_unit_effects(p: pd.DataFrame, family: str, include_subunit: bool, by: Optional[str] = None) -> dict:
    """Which random effects of a within-unit design can be told apart from the data.

    Returns ``{key: (use_unit_by_group, use_subunit)}`` per value of ``by`` (or ``{None: ...}``).

    * One subunit per unit x group cell (e.g. one image per animal and region): the subunit and
      the unit x group effects have the same levels, so only the unit x group effect is kept.
    * One row per cell and a Gaussian-type family (e.g. a table of animal means): the unit x group
      effect has the same levels as the residual and is dropped; the group effect is then tested
      against the residual, as in a paired t-test.
    """
    gaussian_type = family in ("gaussian", "beta", "lognormal")
    parts = {None: p} if by is None else {str(k): g for k, g in p.groupby(by)}
    out = {}
    for k, g in parts.items():
        c = _cells(g, [])
        use_ug = not (gaussian_type and int(c["rows"].max()) == 1)
        use_sub = include_subunit
        if use_sub and use_ug and "subunits" in c and int(c["subunits"].max()) == 1:
            use_sub = False
        if not use_ug:
            use_sub = False
        out[k] = (use_ug, use_sub)
    return out


def warn_shared_subunits(p: pd.DataFrame, design: Design) -> None:
    """Warn when a subunit label occurs in several groups of the same unit."""
    if not (design.subunit and design.group):
        return
    if int(p.groupby(SUBUNIT, observed=True)[GROUP].nunique().max()) > 1:
        warnings.warn(f"'{design.subunit}' labels occur in more than one level of '{design.group}' within the same "
                      f"'{design.unit}' and are treated as the same subunit; if they are different fields, make the "
                      "labels unique within the unit (e.g. 'CA1_1', 'CTX_1')", stacklevel=3)


def fit(
    df: pd.DataFrame,
    design: Design,
    response: str,
    family: str = "gaussian",
    engine: str = "lme4",
    transform: Optional[str] = None,
    offset: Optional[str] = None,
    include_subunit: bool = True,
    rep: Optional[str] = None,
    brms: Optional[dict] = None,
    level: float = 0.95,
    df_method: str = "auto",
    bootstrap: int = 0,
    seed: int = 1,
    boot_retry: bool = True,
    retry: bool = True,
    optimizer: Optional[str] = None,
    unit_by_group: Optional[bool] = None,
    se_check: bool = True,
    rscript: Optional[str] = None,
    rlib: Optional[str] = None,
    timeout: Optional[float] = None,
    keep_files: bool = False,
) -> pd.DataFrame:
    """Fit ``response ~ group + covariates + (1|unit) [+ (1|subunit)]`` in R.

    ``transform`` is ``None``, ``"log"`` or ``"log1p"``. ``offset`` names a
    column whose log is used as offset (e.g. imaged area for densities).
    ``df_method``: ``"auto"`` (Satterthwaite where lmerTest gives it, otherwise
    between-within *t*), ``"wald"`` (p-values exactly as returned by R) or
    ``"between-within"`` (applied to every frequentist term).
    ``bootstrap``: number of parametric bootstrap samples (0 = none) for a
    likelihood-ratio test of the whole group factor; ``seed`` makes it
    reproducible (replicate ``r`` uses ``seed + r``).
    Returns a DataFrame with one row per fixed-effect term (and per ``rep``);
    ``df_method`` records the reference distribution and ``p_wald`` the
    uncorrected p-value where a correction was applied. With ``bootstrap``,
    group-term rows also carry ``lrt`` (observed likelihood-ratio statistic),
    ``df_lrt``, ``p_boot``, ``n_boot`` (refits with a finite statistic, used for
    ``p_boot``), ``n_boot_attempted``, ``n_boot_failed`` (refits that raised an
    error), ``n_boot_conv_warn`` (finite refits with a convergence warning) and
    ``p_boot_converged`` (the p-value from refits without convergence problems).
    ``p_boot`` is missing when no refit succeeded. With ``boot_retry`` (default),
    a fit that fails or reports a convergence problem - the observed fits and
    every bootstrap refit - is repeated with other optimizers (Nelder-Mead and
    nloptwrap for lme4, BFGS for glmmTMB) and the largest log-likelihood is
    kept; ``n_boot_retried`` counts such refits, ``p_boot_first_attempt``
    is the p-value from the first attempt of each refit (with the same observed
    fits; for the procedure without retry, use ``boot_retry=False``) and ``observed_conv_warn``
    flags a remaining problem in the observed fits.

    The reported fit uses ``optimizer`` (default: the engine default) and,
    with ``retry`` (default), is repeated with other optimizers when it fails
    or reports a convergence problem; the fit with the largest log-likelihood
    is kept and the column ``optimizer`` records which one was used.

    Rows with missing values, a non-finite response after ``transform`` or a
    non-positive offset are dropped before fitting (with a warning), so that R,
    the between-within degrees of freedom and ``n_obs`` use the same rows;
    ``n_dropped`` records how many (per replicate with ``rep``), including
    rows removed by :meth:`Design.prepare` for missing design columns. The
    choice of a subunit effect for one-row-per-subunit data is made after
    this filtering, per replicate with ``rep`` (column ``subunit_in_model``).
    ``converged`` follows the same rule as the bootstrap: optimizer and
    convergence-check problems count, a singular fit (column ``singular``) does not.

    ``unit_by_group`` adds a random intercept for every unit x group cell,
    ``(1|unit:group)``, so that the group effect may vary between units (for a
    two-level group this is a random slope with compound symmetry). The
    default (``None``) adds it when the group varies within units; without it a
    within-unit group effect is tested against the within-unit residual
    variation, which is anti-conservative when the effect differs between units.
    Random effects that the data cannot separate are not fitted together: see
    :func:`within_unit_effects`; the columns ``unit_by_group`` and
    ``subunit_in_model`` record what was fitted.

    ``se_check`` (default): lme4 takes the standard errors of a GLMM from a
    finite-difference Hessian, which can be too small by a factor of 100 when
    the optimizer stops early, so that the Wald p-value is close to zero. The
    standard errors are compared with those from the RX factor of the fit; a
    fit with a discrepancy or a remaining convergence problem is replaced by
    the same model fitted with glmmTMB (or, if that fails, by RX-based standard
    errors). The column ``se_check`` records the outcome.
    """
    if engine == "brms":
        raise ValueError("use bayes_test() for the Bayesian engine: it sets the priors of the manuscript (flat prior "
                         "on the group effect, scaled half-Student-t on the SDs), chooses cmdstanr or rstan and "
                         "reports diagnostics, posterior predictive checks and prior sensitivity")
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    if df_method not in DF_METHODS:
        raise ValueError(f"df_method must be one of {DF_METHODS}")
    if bootstrap and engine == "brms":
        raise ValueError("bootstrap is for frequentist engines (lme4, glmmTMB)")
    if bootstrap and not design.group:
        raise ValueError("bootstrap tests the group factor; the design has no group")
    rscript = rscript or find_rscript()
    if not rscript:
        raise RError("Rscript not found; install R or set HIERSCOPE_RSCRIPT")
    raw_n = _rows_per_rep(df, rep)
    p = df if UNIT in df.columns else design.prepare(df)
    cols = [response, UNIT] + ([SUBUNIT] if design.subunit else []) + ([GROUP] if design.group else [])
    cols += list(design.covariates) + ([offset] if offset else []) + ([rep] if rep else [])
    p = model_rows(p, response, cols, transform, offset, family)
    if p.empty:
        raise ValueError("no rows left for model fitting")
    # one row per subunit (after removing unusable rows): a subunit effect would duplicate the
    # residual of a Gaussian-type model; decided per replicate when ``rep`` is given
    no_sub_reps = []
    if include_subunit and design.subunit and family in ("gaussian", "beta", "lognormal"):
        if rep:
            mx = p.groupby([rep, SUBUNIT], observed=True).size().groupby(level=0).max()
            no_sub_reps = [str(k) for k, v in mx.items() if v == 1]
            if len(no_sub_reps) == len(mx):
                include_subunit, no_sub_reps = False, []
        elif int(p.groupby(SUBUNIT, observed=True).size().max()) == 1:
            include_subunit = False
    kept_n = _rows_per_rep(p, rep)
    if unit_by_group is None:
        unit_by_group = bool(design.group) and design.group_layout(p) == "within"
    unit_by_group = bool(unit_by_group) and bool(design.group)
    no_ug_reps = []
    if unit_by_group:
        warn_shared_subunits(p, design)
        eff = within_unit_effects(p, family, bool(design.subunit) and include_subunit, rep)
        if not any(ug for ug, _ in eff.values()):
            unit_by_group = False
        elif rep:
            no_ug_reps = [k for k, (ug, _) in eff.items() if not ug]
        if not any(s for _, s in eff.values()):
            include_subunit, no_sub_reps = False, []
        elif rep:
            no_sub_reps = sorted(set(no_sub_reps) | {k for k, (_, s) in eff.items() if not s})
    data = p[cols].copy()
    if design.group:
        data[GROUP] = data[GROUP].astype(str)
    spec = {
        "unit_by_group": unit_by_group,
        "response": response,
        "family": family,
        "engine": engine,
        "transform": transform,
        "offset": offset,
        "group": bool(design.group),
        "group_levels": ([c for c in p[GROUP].cat.categories if (p[GROUP] == c).any()]
                         if design.group else None),
        "covariates": list(design.covariates),
        "subunit": bool(design.subunit) and include_subunit,
        "rep": rep,
        "level": level,
        "brms": brms or {},
        "bootstrap": int(bootstrap),
        "boot_retry": bool(boot_retry),
        "retry": bool(retry),
        "se_check": bool(se_check),
        "optimizer": optimizer,
        "no_subunit_reps": no_sub_reps,
        "no_unit_by_group_reps": no_ug_reps,
        "seed": int(seed),
    }
    tmp = tempfile.mkdtemp(prefix="hierscope_")
    try:
        spec["data"] = str(Path(tmp, "data.csv")).replace("\\", "/")
        spec["out"] = str(Path(tmp, "out.csv")).replace("\\", "/")
        data.to_csv(spec["data"], index=False)
        spec_path = Path(tmp, "spec.json")
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        env = os.environ.copy()
        if rlib:
            env["HIERSCOPE_RLIB"] = rlib
        proc = subprocess.run(
            [rscript, "--vanilla", _script_path(), str(spec_path)],
            env=env,
            timeout=timeout,
            **_R_RUN,
        )
        if proc.returncode != 0 or not Path(spec["out"]).exists():
            raise RError(f"R failed (code {proc.returncode}):\n{proc.stderr[-3000:]}")
        out = pd.read_csv(spec["out"])
        if rep:
            key = out["rep"].astype(str)
            out["n_dropped"] = [raw_n.get(k, 0) - kept_n.get(k, 0) for k in key]
        else:
            out["n_dropped"] = raw_n[None] - kept_n[None]
        sub_by_rep = (dict(zip(out["rep"].astype(str), out["subunit_in_model"].astype(bool)))
                      if rep and "subunit_in_model" in out else spec["subunit"])
        out["unit_by_group"] = (~out["rep"].astype(str).isin(no_ug_reps)) if (rep and unit_by_group) else unit_by_group
        from .engines import effect_metadata
        for key, value in effect_metadata(family, transform, offset).items():
            out[key] = value
        out = _apply_df(out, p, design, sub_by_rep, rep, df_method, level, unit_by_group=unit_by_group)
        if family in ("poisson", "nbinom1", "nbinom2", "binomial"):
            out["ratio"] = np.exp(out["estimate"])
            out["ratio_lo"], out["ratio_hi"] = np.exp(out["lo"]), np.exp(out["hi"])
        return out
    finally:
        if not keep_files:
            shutil.rmtree(tmp, ignore_errors=True)


def bootstrap_test(
    df: pd.DataFrame,
    design: Design,
    response: str,
    family: str = "poisson",
    engine: str = "lme4",
    nsim: int = 1000,
    seed: int = 1,
    **kw,
) -> dict:
    """Parametric bootstrap likelihood-ratio test of the group factor.

    The model without the group term is fitted, ``nsim`` new data sets are
    simulated from it (new unit and subunit effects each time), and both models
    are refitted to each; ``p = (1 + #{LR* >= LR}) / (1 + valid refits)``, where
    valid refits returned a finite statistic. The result also reports the number
    of failed refits, of refits with convergence warnings and ``p_converged``,
    the p-value from converged refits only; a warning is raised when more than
    5% of the refits failed or had convergence warnings.
    This is the approach of pbkrtest::PBmodcomp (Halekoh & Højsgaard 2014),
    implemented without the extra dependency. Remaining keyword arguments go
    to :func:`fit` (e.g. ``offset``, ``include_subunit``).
    """
    out = fit(df, design, response, family=family, engine=engine, bootstrap=nsim, seed=seed, **kw)
    g = out[out["term"].astype(str).str.startswith(GROUP)]
    if g.empty:
        msg = "; ".join(out["message"].dropna().astype(str).unique())
        return {"method": "parametric bootstrap LRT", "statistic": np.nan, "df": np.nan, "p": np.nan,
                "n_boot": 0, "n_boot_attempted": nsim, "n_boot_failed": nsim, "n_boot_conv_warn": 0,
                "p_converged": np.nan, "n_boot_retried": 0, "p_first_attempt": np.nan, "observed_conv_warn": False,
                "p_chisq": np.nan, "estimates": {}, "p_t": {}, "message": msg}
    r = g.iloc[0]
    n_ok = int(r["n_boot"])
    n_fail = int(r.get("n_boot_failed", 0) or 0)
    n_warn = int(r.get("n_boot_conv_warn", 0) or 0)
    p_conv = float(r.get("p_boot_converged", np.nan))
    if n_ok == 0:
        warnings.warn("no bootstrap refit succeeded; no p-value", stacklevel=2)
    elif n_fail + n_warn > 0.05 * nsim:
        warnings.warn(f"{n_fail} of {nsim} bootstrap refits failed and {n_warn} had convergence warnings; "
                      f"compare p ({float(r['p_boot']):.4f}) with p_converged ({p_conv:.4f})", stacklevel=2)
    return {
        "method": f"parametric bootstrap LRT ({engine} {family}, {n_ok} of {nsim} refits)",
        "statistic": float(r["lrt"]),
        "df": float(r["df_lrt"]),
        "p": float(r["p_boot"]) if n_ok > 0 else np.nan,
        "n_boot": n_ok,
        "n_boot_attempted": int(r.get("n_boot_attempted", nsim) or nsim),
        "n_boot_failed": n_fail,
        "n_boot_conv_warn": n_warn,
        "p_converged": p_conv,
        "n_boot_retried": int(r.get("n_boot_retried", 0) or 0),
        "p_first_attempt": float(r.get("p_boot_first_attempt", np.nan)),
        "observed_conv_warn": bool(r.get("observed_conv_warn", 0) == 1),
        "p_chisq": float(stats.chi2.sf(r["lrt"], r["df_lrt"])),
        "estimates": dict(zip(g["term"], g["estimate"])),
        "p_t": dict(zip(g["term"], g["p"])),
        "message": "" if pd.isna(r.get("message")) else str(r.get("message")),
    }


BAYES_SCALES = {"gaussian": "difference", "lognormal": "log ratio", "poisson": "log rate ratio",
                "nbinom2": "log rate ratio", "binomial": "log odds ratio", "beta": "logit difference"}


def bayes_test(
    df: pd.DataFrame,
    design: Design,
    response: str,
    family: str = "gaussian",
    transform: Optional[str] = None,
    offset: Optional[str] = None,
    include_subunit: bool = True,
    unit_by_group: Optional[bool] = None,
    prior: str = "flat",
    sensitivity: bool = True,
    chains: int = 4,
    iter: int = 4000,
    warmup: Optional[int] = None,
    cores: Optional[int] = None,
    adapt_delta: float = 0.999,
    max_treedepth: int = 12,
    level: float = 0.95,
    seed: int = 1,
    backend: str = "auto",
    tmpdir: Optional[str] = None,
    rscript: Optional[str] = None,
    rlib: Optional[str] = None,
    timeout: Optional[float] = None,
    keep_files: bool = False,
) -> dict:
    """Bayesian hierarchical model of the group effect (brms), reported to a checklist.

    Model: ``response ~ group + covariates + (1|unit) [+ (1|subunit)]`` with the
    given family. Priors: the group effect has a flat prior (``prior="flat"``,
    the brms default and the closest to a non-informative analysis) or an
    autoscaled weakly informative normal prior (``prior="weakly"``: SD
    2.5 sd(y)/sd(x) on identity links, 2.5/sd(x) on log and logit links), or
    ``normal(0, prior)`` for a number; random-effect SDs get the brms default
    half-Student-t(3, 0, s) prior, because flat priors on variance components
    are improper or unstable with few units.

    Returned dict: posterior ``estimate`` (median), ``mean``, ``sd``, equal-tailed
    ``lo``/``hi``, ``p_positive``, probability of direction ``pd``, ``ratio``
    (exp of median and interval on log/logit scales), ``draws`` of the group
    term, ``diagnostics`` (max R-hat, min bulk/tail ESS, divergent transitions,
    tree-depth saturation) with ``converged`` and a list of ``flags``, posterior
    predictive checks ``ppc`` (Bayesian p-values of the mean, SD, SD of unit
    means, maximum and, for counts, the share of zeros) and, with
    ``sensitivity=True``, refits under an alternative group-effect prior and
    random-effect SD priors scaled by 0.25 and 4.

    ``adapt_delta`` defaults to 0.999: with few units the posterior of the unit
    SD has a funnel shape, and in Simulation B (three donors per group) the share
    of fits with divergent transitions fell from 100% at 0.95 to about 25% at
    0.99 and about 5% at 0.999, at almost no extra computing time.

    ``backend``: ``"auto"`` (cmdstanr when CmdStan is installed, else rstan),
    ``"cmdstanr"`` or ``"rstan"``. Stan models are compiled with Rtools on
    Windows, which fails in folders whose path contains spaces; ``tmpdir`` (or
    ``HIERSCOPE_TMPDIR``) sets a space-free working folder. R is found through
    ``HIERSCOPE_RSCRIPT_BAYES`` (then as in :func:`fit`), and
    ``HIERSCOPE_RLIB_BAYES`` replaces ``HIERSCOPE_RLIB`` for this engine, so
    that brms can live in a different R installation than lme4.
    """
    if family not in BAYES_SCALES:
        raise ValueError(f"family must be one of {tuple(BAYES_SCALES)}")
    if prior not in ("flat", "weakly"):
        try:
            ok_prior = float(prior) > 0
        except (TypeError, ValueError):
            ok_prior = False
        if not ok_prior:
            raise ValueError("prior must be 'flat', 'weakly' or a positive number (SD of a normal(0, SD) prior)")
    if not design.group:
        raise ValueError("bayes_test estimates the group effect; the design has no group")
    rscript = rscript or os.environ.get("HIERSCOPE_RSCRIPT_BAYES") or find_rscript()
    if not rscript:
        raise RError("Rscript not found; install R with brms or set HIERSCOPE_RSCRIPT_BAYES")
    p = df if UNIT in df.columns else design.prepare(df)
    cols = [response, UNIT, GROUP] + ([SUBUNIT] if design.subunit else [])
    cols += list(design.covariates) + ([offset] if offset else [])
    p = model_rows(p, response, cols, transform, offset, family)
    if (include_subunit and design.subunit and family in ("gaussian", "beta", "lognormal")
            and int(p.groupby(SUBUNIT, observed=True).size().max()) == 1):
        include_subunit = False
    if unit_by_group is None:
        unit_by_group = design.group_layout(p) == "within"
    if unit_by_group:
        warn_shared_subunits(p, design)
        unit_by_group, include_subunit = within_unit_effects(p, family, bool(design.subunit) and include_subunit)[None]
    data = p[cols].copy()
    data[GROUP] = data[GROUP].astype(str)
    warmup = warmup or iter // 2
    spec = {
        "unit_by_group": bool(unit_by_group),
        "response": response, "family": family, "transform": transform, "offset": offset,
        "group_levels": [c for c in p[GROUP].cat.categories if (p[GROUP] == c).any()],
        "covariates": list(design.covariates),
        "subunit": bool(design.subunit) and include_subunit, "prior": str(prior),
        "sensitivity": bool(sensitivity), "chains": int(chains), "iter": int(iter), "warmup": int(warmup),
        "cores": int(cores or min(chains, os.cpu_count() or 1)), "adapt_delta": float(adapt_delta),
        "max_treedepth": int(max_treedepth), "level": float(level), "seed": int(seed), "backend": backend,
    }
    tmp_root = tmpdir or os.environ.get("HIERSCOPE_TMPDIR")
    if tmp_root:
        Path(tmp_root).mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="hierscope_bayes_", dir=tmp_root)
    try:
        for k, name in (("data", "data.csv"), ("out", "out.json"), ("draws", "draws.csv")):
            spec[k] = str(Path(tmp, name)).replace("\\", "/")
        data.to_csv(spec["data"], index=False)
        spec_path = Path(tmp, "spec.json")
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        env = os.environ.copy()
        if "HIERSCOPE_RLIB_BAYES" in env:
            env["HIERSCOPE_RLIB"] = env["HIERSCOPE_RLIB_BAYES"]
        if rlib:
            env["HIERSCOPE_RLIB"] = rlib
        if tmp_root:
            for k in ("TMPDIR", "TMP", "TEMP"):
                env[k] = str(Path(tmp_root))
        script = str(resources.files("hierscope.stats").joinpath("R/hs_bayes.R"))
        proc = subprocess.run([rscript, "--vanilla", script, str(spec_path)], env=env, timeout=timeout,
                              **_R_RUN)
        if proc.returncode != 0 or not Path(spec["out"]).exists():
            raise RError(f"R failed (code {proc.returncode}):\n{proc.stderr[-3000:]}")
        res = json.loads(Path(spec["out"]).read_text(encoding="utf-8"))
        draws = pd.read_csv(spec["draws"])
    finally:
        if not keep_files:
            shutil.rmtree(tmp, ignore_errors=True)

    t = res["terms"][0]
    dg = res["diagnostics"]
    flags = []
    if dg["rhat_max"] is None or dg["rhat_max"] > 1.01:
        flags.append(f"max R-hat {dg['rhat_max']:.3f} > 1.01" if dg['rhat_max'] is not None else "R-hat not available")
    if dg["ess_bulk_min"] < 400 or dg["ess_tail_min"] < 400:
        flags.append(f"min ESS (bulk {dg['ess_bulk_min']:.0f}, tail {dg['ess_tail_min']:.0f}) < 400")
    if dg["divergences"] > 0:
        flags.append(f"{int(dg['divergences'])} divergent transitions (raise adapt_delta, e.g. 0.9999, or check the priors)")
    if dg["treedepth_hits"] > 0:
        flags.append(f"{int(dg['treedepth_hits'])} transitions hit max tree depth")
    for c in res["ppc"]:
        if c["ppp"] < 0.025 or c["ppp"] > 0.975:
            flags.append(f"posterior predictive check: {c['statistic']} (ppp = {c['ppp']:.3f})")
    if len(res["terms"]) > 1:
        flags.append(f"group has {len(res['terms']) + 1} levels: the summary is for {t['term']}; "
                     "see 'terms' for all contrasts with the reference level")
    sens = pd.DataFrame(res.get("sensitivity") or [])
    shift = width_ratio = np.nan
    if not sens.empty:
        if "error" in sens:
            for _, r in sens[sens["error"].notna()].iterrows():
                flags.append(f"prior sensitivity refit failed ({r['label']}): {r['error']}")
        ok = sens[sens["median"].notna()] if "median" in sens else sens.iloc[0:0]
        if "term" in ok:
            ok = ok[ok["term"] == t["term"]]
        width = t["hi"] - t["lo"]
        if not ok.empty and width > 0:
            shift = float((ok["median"] - t["median"]).abs().max() / width)
            ratios = ((ok["hi"] - ok["lo"]) / width).astype(float)
            width_ratio = float(ratios.loc[np.log(ratios).abs().idxmax()])
            if shift > 0.25:
                flags.append(f"prior sensitivity: posterior median moves by {shift:.2f} credible-interval widths")
            if width_ratio > 1.5 or width_ratio < 1 / 1.5:
                flags.append(f"prior sensitivity: credible-interval width changes by a factor of {width_ratio:.2f}")
        for _, r in ok.iterrows():
            bad = []
            if pd.notna(r.get("divergences")) and r["divergences"] > 0:
                bad.append(f"{int(r['divergences'])} divergent transitions")
            if pd.notna(r.get("rhat_max")) and r["rhat_max"] > 1.01:
                bad.append(f"max R-hat {r['rhat_max']:.3f}")
            if bad:
                flags.append(f"prior sensitivity refit ({r['label']}): " + ", ".join(bad))
    scale = BAYES_SCALES[family] if not transform else f"difference on {transform} scale"
    log_scale = family in ("poisson", "nbinom2", "lognormal", "binomial") or transform in ("log",)
    col = "b_" + t["term"]
    out = {
        "method": f"Bayesian hierarchical model (brms {family}, prior on group effect: {res['prior_b']['kind']})",
        "term": t["term"], "scale": scale, "level": level,
        "estimate": t["median"], "mean": t["mean"], "sd": t["sd"], "lo": t["lo"], "hi": t["hi"],
        "p_positive": t["p_positive"], "pd": t["pd"],
        "ratio": ({"estimate": float(np.exp(t["median"])), "lo": float(np.exp(t["lo"])), "hi": float(np.exp(t["hi"]))}
                  if log_scale else None),
        "draws": draws[col].to_numpy() if col in draws else draws.iloc[:, 0].to_numpy(),
        "terms": res["terms"],
        "prior_b": res["prior_b"], "prior_sd": res["prior_sd"], "prior_intercept": res.get("prior_intercept"),
        "diagnostics": dg, "converged": not any(f.startswith(("max R-hat", "R-hat", "min ESS")) for f in flags)
        and dg["divergences"] == 0,
        "flags": flags, "ppc": res["ppc"], "sensitivity": sens, "sensitivity_shift": shift,
        "sensitivity_width_ratio": width_ratio,
        "formula": res["formula"], "n": res["n"], "n_units": res["n_units"], "versions": res["versions"],
        "warnings": res.get("warnings") or [],
    }
    from .engines import effect_metadata
    out.update(effect_metadata(family, transform, offset))
    return out
