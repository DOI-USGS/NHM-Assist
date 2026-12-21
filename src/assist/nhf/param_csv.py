"""Read one per-parameter CSV from a parameter source folder into an array for pyPRMS.

The ``gf_params_parse`` workflows build a PRMS parameter set from a folder of
CSV files, one per parameter. Two layouts are in use:

- **Long**: two columns, an id column and a value column (for example
  ``$id,jh_coef``). For a monthly parameter the value column holds
  ``nhru * 12`` values, month-major (all HRUs for January, then February, ...).
- **Wide** (monthly parameters only): an id column and one column per month,
  ``<param>_m01`` ... ``<param>_m12``, one row per HRU or segment.

Until 2026-12 the workflows read every file with ``pd.read_csv(usecols=[1])``,
which keeps only the second column. For a wide monthly file that is January.
pyPRMS then accepted the length-``nhru`` array and copied it into every month
without a warning, so every monthly parameter silently became its January value.
See ``docs/design/specs/2026-12-20-gf-params-parse-monthly-parameter-bug.md``.

``read_param_csv`` reads both layouts and raises ``ParamCsvLayoutError`` for
anything else, including a monthly parameter supplied with only one value per
HRU, so this cannot happen silently again.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from pyPRMS.constants import NEW_PTYPE_TO_DTYPE

MONTH_DIM = "nmonths"
_MONTH_COL = re.compile(r"_m(\d{1,2})$")


class ParamCsvLayoutError(ValueError):
    """The CSV layout does not match the parameter's dimensions.

    Subclasses ``ValueError`` only for familiarity; the workflows deliberately do
    not catch it, so a bad file stops the run instead of being skipped.
    """


def _month_columns(columns: list[str]) -> list[str]:
    """Return the 12 month columns in month order (by ``_mNN`` suffix when present)."""
    if len(columns) != 12:
        raise ParamCsvLayoutError(f"expected 12 month columns, found {len(columns)}: {columns}")
    found = {}
    for c in columns:
        m = _MONTH_COL.search(str(c))
        if m:
            found[int(m.group(1))] = c
    if len(found) == 12 and set(found) == set(range(1, 13)):
        return [found[k] for k in range(1, 13)]
    if found:
        raise ParamCsvLayoutError(f"month columns are not _m01 ... _m12: {columns}")
    return list(columns)  # no suffixes: take the file order as January ... December


def read_param_csv(cfile, pdb, cname: str) -> np.ndarray:
    """Read the values of parameter ``cname`` from ``cfile`` for assignment to ``pdb.get(cname).data``.

    Parameters
    ----------
    cfile : path-like
        The per-parameter CSV.
    pdb : pyPRMS ``Parameters``
        The parameter set the values are for. ``cname`` must already be added,
        and its dimensions must already exist in ``pdb.dimensions``.
    cname : str
        Parameter name.

    Returns
    -------
    numpy.ndarray
        1-D values for a long file (as before), or a 2-D ``(n, 12)`` array for a
        wide monthly file. pyPRMS accepts either for an ``(n, nmonths)`` parameter.

    Raises
    ------
    ParamCsvLayoutError
        The file has neither layout, or its size does not fit the parameter.
    """
    cfile = Path(cfile)
    param = pdb.get(cname)
    dims = list(param.meta["dimensions"])
    dtype = NEW_PTYPE_TO_DTYPE[param.meta["datatype"]]
    df = pd.read_csv(cfile)
    ncol = df.shape[1]
    monthly = MONTH_DIM in dims
    other = [d for d in dims if d != MONTH_DIM]
    n_other = int(np.prod([pdb.dimensions.get(d).size for d in other])) if other else 1

    if ncol == 2:
        values = df.iloc[:, 1].to_numpy(dtype=dtype)
        if monthly and values.size == n_other:
            raise ParamCsvLayoutError(
                f"{cfile.name}: {cname} is dimensioned {dims} but the file has one value per "
                f"{'/'.join(other)} ({values.size} rows). A monthly parameter needs either "
                f"{n_other * 12} rows (long, month-major) or 12 month columns (wide). "
                "pyPRMS would otherwise copy the single value into all 12 months."
            )
        return values

    if monthly and ncol == 13:
        cols = _month_columns(list(df.columns[1:]))
        if len(df) != n_other:
            raise ParamCsvLayoutError(
                f"{cfile.name}: wide monthly file has {len(df)} rows, expected {n_other} "
                f"(the size of {'/'.join(other)})."
            )
        return df[cols].to_numpy(dtype=dtype)

    raise ParamCsvLayoutError(
        f"{cfile.name}: {ncol} columns for {cname} (dimensions {dims}). Expected 2 columns "
        "(id, value)" + (" or 13 columns (id + 12 months)" if monthly else "") + "."
    )
