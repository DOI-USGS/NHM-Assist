"""Reading per-parameter CSVs for the gf_params_parse workflows (monthly-parameter bug, 2026-12)."""
import numpy as np
import pandas as pd
import pytest
from pyPRMS import Parameters
from pyPRMS.metadata.metadata import MetaData

from assist.nhf.param_csv import ParamCsvLayoutError, read_param_csv

NHRU = 3


@pytest.fixture(scope="module")
def meta():
    return MetaData(verbose=False).metadata


def _pdb(meta, *names):
    p = Parameters(metadata=meta, verbose=False)
    p.dimensions.add("nhru", size=NHRU)
    p.dimensions.add("nmonths", size=12)
    for n in names:
        p.add(n)
    return p


def _assign(pdb, name, values):
    pdb.get(name).data = values
    return np.asarray(pdb.get(name).data)


def test_wide_monthly_file_keeps_every_month(meta, tmp_path):
    vals = np.add.outer(np.arange(NHRU) / 10, np.arange(1, 13) / 1000)  # (nhru, 12), distinct per month
    df = pd.DataFrame(vals, columns=[f"jh_coef_m{m:02d}" for m in range(1, 13)])
    df.insert(0, "hru_id", range(1, NHRU + 1))
    f = tmp_path / "jh_coef.csv"
    df.to_csv(f, index=False)
    pdb = _pdb(meta, "jh_coef")
    stored = _assign(pdb, "jh_coef", read_param_csv(f, pdb, "jh_coef"))
    np.testing.assert_allclose(stored, vals)
    assert np.ptp(stored, axis=1).min() > 0  # not flattened to one month


def test_wide_columns_are_put_in_month_order(meta, tmp_path):
    vals = np.tile(np.arange(1, 13, dtype=float), (NHRU, 1))  # value == month number
    cols = [f"radmax_m{m:02d}" for m in range(1, 13)]
    df = pd.DataFrame(vals, columns=cols)[cols[::-1]]  # columns written December first
    df.insert(0, "hru_id", range(1, NHRU + 1))
    f = tmp_path / "radmax.csv"
    df.to_csv(f, index=False)
    pdb = _pdb(meta, "radmax")
    out = read_param_csv(f, pdb, "radmax")
    np.testing.assert_allclose(out[0], np.arange(1, 13))


def test_long_monthly_file_is_read_as_before(meta, tmp_path):
    vals = np.add.outer(np.arange(12), np.arange(NHRU) / 10)  # (12, nhru): month-major when raveled
    f = tmp_path / "jh_coef.csv"
    pd.DataFrame({"$id": range(1, 12 * NHRU + 1), "jh_coef": vals.ravel()}).to_csv(f, index=False)
    pdb = _pdb(meta, "jh_coef")
    stored = _assign(pdb, "jh_coef", read_param_csv(f, pdb, "jh_coef"))
    np.testing.assert_allclose(stored, vals.T)


def test_one_value_per_hru_for_a_monthly_parameter_is_an_error(meta, tmp_path):
    f = tmp_path / "jh_coef.csv"
    pd.DataFrame({"$id": range(1, NHRU + 1), "jh_coef": [0.01, 0.02, 0.03]}).to_csv(f, index=False)
    pdb = _pdb(meta, "jh_coef")
    with pytest.raises(ParamCsvLayoutError, match="all 12 months"):
        read_param_csv(f, pdb, "jh_coef")


def test_wide_file_with_wrong_month_columns_is_an_error(meta, tmp_path):
    df = pd.DataFrame(np.ones((NHRU, 12)), columns=[f"jh_coef_m{m:02d}" for m in range(0, 12)])
    df.insert(0, "hru_id", range(1, NHRU + 1))
    f = tmp_path / "jh_coef.csv"
    df.to_csv(f, index=False)
    pdb = _pdb(meta, "jh_coef")
    with pytest.raises(ParamCsvLayoutError, match="_m01"):
        read_param_csv(f, pdb, "jh_coef")


def test_unexpected_column_count_is_an_error(meta, tmp_path):
    f = tmp_path / "carea_max.csv"
    pd.DataFrame({"$id": [1, 2, 3], "a": [0.1, 0.2, 0.3], "b": [1, 2, 3]}).to_csv(f, index=False)
    pdb = _pdb(meta, "carea_max")
    with pytest.raises(ParamCsvLayoutError, match="3 columns"):
        read_param_csv(f, pdb, "carea_max")


def test_per_hru_parameter_is_read_as_before(meta, tmp_path):
    f = tmp_path / "carea_max.csv"
    pd.DataFrame({"$id": [1, 2, 3], "carea_max": [0.1, 0.2, 0.3]}).to_csv(f, index=False)
    pdb = _pdb(meta, "carea_max")
    stored = _assign(pdb, "carea_max", read_param_csv(f, pdb, "carea_max"))
    np.testing.assert_allclose(stored, [0.1, 0.2, 0.3])
