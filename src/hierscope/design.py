"""Declaration of the experimental design shared by every analysis step.

A design names three columns of a tidy table:

* ``group``   - condition of interest (fixed effect). ``None`` for one-sample
  questions such as "are events closer to targets than expected by chance?".
* ``unit``    - the experimental unit (donor, animal, culture). Inference about
  ``group`` is made at this level.
* ``subunit`` - an optional sampling level nested in the unit (field of view,
  image, section). Subunit labels only need to be unique within a unit; the
  package builds globally unique identifiers.

Rows below the subunit (objects, cells) need no column.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

GROUP = "hs_group"
UNIT = "hs_unit"
SUBUNIT = "hs_subunit"


class DesignError(ValueError):
    """Raised when a table does not match the declared design."""


@dataclass
class DesignSummary:
    n_rows: int
    n_groups: int
    group_layout: str  # "between", "within" or "none"
    units_per_group: dict
    subunits_per_unit: Optional[dict]
    rows_per_subunit: Optional[dict]
    rows_per_unit: dict

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    def __str__(self) -> str:
        lines = [f"rows: {self.n_rows}", f"group layout: {self.group_layout}"]
        if self.units_per_group:
            lines.append(
                "units per group: "
                + ", ".join(f"{k}={v}" for k, v in self.units_per_group.items())
            )
        if self.subunits_per_unit:
            s = self.subunits_per_unit
            lines.append(
                f"subunits per unit: mean {s['mean']:.1f} (min {s['min']}, max {s['max']})"
            )
        if self.rows_per_subunit:
            r = self.rows_per_subunit
            lines.append(
                f"rows per subunit: mean {r['mean']:.1f} (min {r['min']}, max {r['max']})"
            )
        return "\n".join(lines)


def _describe(counts: pd.Series) -> dict:
    return {
        "mean": float(counts.mean()),
        "min": int(counts.min()),
        "max": int(counts.max()),
    }


def clean_labels(s: pd.Series) -> pd.Series:
    """Labels of units, groups or subunits without white space around them; empty text is a missing value.

    ``"m1"`` and ``"m1 "`` are the same animal, and a blank cell is not an animal. The browser application reads
    tables in the same way.
    """
    if pd.api.types.is_numeric_dtype(s) or not any(
        isinstance(v, str) and (not v or v != v.strip()) for v in s
    ):
        return s
    return pd.Series(
        [(v.strip() or np.nan) if isinstance(v, str) else v for v in s],
        index=s.index,
        name=s.name,
        dtype=object,
    )


@dataclass
class Design:
    """Experimental design: ``group`` (fixed), ``unit`` (random), ``subunit`` (random, nested)."""

    unit: str
    group: Optional[str] = None
    subunit: Optional[str] = None
    covariates: tuple = field(default_factory=tuple)
    reference: Optional[str] = None

    # ------------------------------------------------------------------ helpers
    def columns(self) -> list:
        cols = [self.unit]
        if self.group:
            cols.append(self.group)
        if self.subunit:
            cols.append(self.subunit)
        cols.extend(self.covariates)
        return cols

    def prepare(self, df: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
        """Return a copy of ``df`` with canonical design columns added.

        Adds ``hs_unit`` (str), ``hs_subunit`` (``"<unit>::<subunit>"``) and
        ``hs_group`` (categorical, reference level first). Rows with a missing or blank design value are left out:
        rows without an animal ID would otherwise form one animal.
        """
        missing = [c for c in self.columns() if c not in df.columns]
        if missing:
            raise DesignError(f"columns not found in table: {missing}")
        out = df.copy()
        if dropna:
            for c in self.columns():
                out[c] = clean_labels(out[c])
            out = out.dropna(subset=self.columns())
        if out.empty:
            raise DesignError("no rows left after removing missing design values")
        out[UNIT] = out[self.unit].astype(str)
        if self.subunit:
            out[SUBUNIT] = out[UNIT] + "::" + out[self.subunit].astype(str)
        if self.group:
            levels = sorted(out[self.group].astype(str).unique())
            if self.reference is not None:
                ref = str(self.reference).strip()
                if ref not in levels:
                    raise DesignError(f"reference level {ref!r} not in {levels}")
                levels = [ref] + [lv for lv in levels if lv != ref]
            out[GROUP] = pd.Categorical(out[self.group].astype(str), categories=levels)
        return out

    def group_layout(self, prepared: pd.DataFrame) -> str:
        """``between`` if each unit has one group level, ``within`` otherwise."""
        if not self.group:
            return "none"
        per_unit = prepared.groupby(UNIT, observed=True)[GROUP].nunique()
        return "between" if int(per_unit.max()) == 1 else "within"

    def summary(self, df: pd.DataFrame) -> DesignSummary:
        p = df if UNIT in df.columns else self.prepare(df)
        layout = self.group_layout(p)
        if self.group:
            upg = p.groupby(GROUP, observed=True)[UNIT].nunique().to_dict()
            upg = {str(k): int(v) for k, v in upg.items()}
        else:
            upg = {"all": int(p[UNIT].nunique())}
        spu = rps = None
        if self.subunit:
            spu = _describe(p.groupby(UNIT)[SUBUNIT].nunique())
            rps = _describe(p.groupby(SUBUNIT).size())
        rpu = _describe(p.groupby(UNIT).size())
        return DesignSummary(
            n_rows=int(len(p)),
            n_groups=int(p[GROUP].nunique()) if self.group else 0,
            group_layout=layout,
            units_per_group=upg,
            subunits_per_unit=spu,
            rows_per_subunit=rps,
            rows_per_unit=rpu,
        )

    def r_random_terms(self, include_subunit: bool = True) -> str:
        """Random-effect terms for an R mixed-model formula."""
        terms = [f"(1 | {UNIT})"]
        if self.subunit and include_subunit:
            terms.append(f"(1 | {SUBUNIT})")
        return " + ".join(terms)

    def to_dict(self) -> dict:
        return {
            "unit": self.unit,
            "group": self.group,
            "subunit": self.subunit,
            "covariates": list(self.covariates),
            "reference": self.reference,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Design":
        return cls(
            unit=d["unit"],
            group=d.get("group"),
            subunit=d.get("subunit"),
            covariates=tuple(d.get("covariates", ()) or ()),
            reference=d.get("reference"),
        )


def transformed(y: pd.Series, transform=None) -> pd.Series:
    """``transform(y)`` as float with non-finite results (e.g. log(0) = -inf) set to missing.

    A warning reports how many values became missing, so that every summary that
    drops missing values also drops them.
    """
    y = pd.to_numeric(y, errors="coerce").astype(float)
    if transform is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = pd.Series(np.asarray(transform(y), dtype=float), index=y.index)
        bad = int((y.notna() & ~np.isfinite(t)).sum())
        if bad:
            import warnings

            warnings.warn(
                f"{bad} values are not finite after the transform (e.g. log of 0) and are treated as missing",
                stacklevel=3,
            )
        y = t
    return y.where(np.isfinite(y))


def usable_rows(
    df: pd.DataFrame, design: Design, response: str, transform=None
) -> pd.DataFrame:
    """Prepared rows of ``df`` whose ``response`` is a finite number after ``transform``.

    The layout, the number of units and every test must refer to the same rows. A row without a measurement
    would otherwise count towards the design: a single empty row can make a unit appear in both groups and turn
    a comparison between units into a paired one.
    """
    p = df if UNIT in df.columns else design.prepare(df)
    p = p[transformed(p[response], transform).notna().to_numpy()]
    if p.empty:
        raise DesignError(
            f"no rows left with a finite value of {response!r} on the scale analysed"
        )
    return p


def unit_means(
    df: pd.DataFrame, design: Design, response: str, transform=None
) -> pd.DataFrame:
    """Average ``response`` within subunits, then within units (two-stage means).

    Two-stage averaging gives each subunit equal weight inside its unit, which
    is the usual "summary statistics" approach to nested data.
    """
    p = df if UNIT in df.columns else design.prepare(df)
    p = p.assign(_y=transformed(p[response], transform)).dropna(subset=["_y"])
    keys = [UNIT] + ([GROUP] if design.group else [])
    if design.subunit:
        sub = p.groupby(keys + [SUBUNIT], observed=True)["_y"].mean().reset_index()
        out = sub.groupby(keys, observed=True)["_y"].mean().reset_index()
    else:
        out = p.groupby(keys, observed=True)["_y"].mean().reset_index()
    return out.rename(columns={"_y": response})


def as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float)
