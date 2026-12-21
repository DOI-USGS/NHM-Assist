"""Local (incremental-basin) runoff bias factors and donor assignment."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from assist.pest import runoff_bias_local as rbl

# Segments: 1 -> 3, 2 -> 3, 3 -> 4 (outlet). Gage A on segment 1, gage B on segment 3.
# HRUs (nhm_id 1-6): 1 on seg 1, 2 on seg 2, 3 and 4 on seg 3, 5 and 6 on seg 4 (ungaged).
PARAMS = {
    "tosegment": np.array([3, 3, 4, 0]),
    "hru_segment": np.array([1, 2, 3, 3, 4, 4]),
    "poi_gage_segment": np.array([1, 3]),
    "poi_gage_id": np.array(["A", "B"]),
    "nhm_id": np.arange(1, 7),
}
TIME = pd.date_range("2000-01-01", periods=48, freq="MS")
FA = 2.0                                     # true factor in A's basin
FB = pd.Series({m: 0.5 + 0.05 * m for m in range(1, 13)})  # true monthly factor in B's incremental basin


def _targets():
    rng = np.random.default_rng(0)
    vals = rng.uniform(1.0, 3.0, size=(len(TIME), 6))
    return xr.DataArray(vals, coords={"time": TIME, "hru_id": np.arange(1, 7)}, dims=("time", "hru_id"))


def _gage_flows(runoff):
    t = runoff.to_pandas()
    qa = t[1] * FA
    fb = TIME.month.map(FB).to_numpy()
    qb = qa + (t[2] + t[3] + t[4]) * fb
    return pd.DataFrame({"A": qa.to_numpy(), "B": qb.to_numpy()}, index=TIME)


@pytest.fixture
def setup():
    runoff = _targets()
    sets, missing = rbl.gage_hru_sets(["A", "B", "C"], PARAMS)
    basins = rbl.incremental_basins(sets)
    comp = rbl.incremental_comparison(_gage_flows(runoff), runoff, basins)
    return runoff, sets, missing, basins, comp


def test_incremental_basins_subtract_upstream_gages(setup):
    _, sets, missing, basins, _ = setup
    assert missing == ["C"]
    assert sets["B"] == {1, 2, 3, 4}
    assert set(basins.at["B", "incremental"]) == {2, 3, 4}
    assert basins.at["B", "upstream"] == ["A"]
    assert set(basins.at["A", "incremental"]) == {1}


def test_duplicate_gage_sets_keep_the_higher_priority():
    sets = {"X": {1, 2}, "Y": {1, 2}}
    b = rbl.incremental_basins(sets, priority={"X": 10, "Y": 50})
    assert b.at["Y", "status"] == "ok"
    assert b.at["X", "status"].startswith("left out: same HRUs as Y")


def test_local_factors_recover_incremental_factors(setup):
    _, _, _, _, comp = setup
    f = rbl.local_factors(comp, min_months=12, min_years_per_month=3)
    assert f.at["A", "usable"] and f.at["B", "usable"]
    np.testing.assert_allclose(f.loc["A", rbl.MONTHS].astype(float), FA)
    np.testing.assert_allclose(f.loc["B", rbl.MONTHS].astype(float), FB.to_numpy())


def test_month_with_too_few_years_uses_the_annual_factor(setup):
    _, _, _, _, comp = setup
    f = rbl.local_factors(comp, min_months=12, min_years_per_month=5)  # only 4 years of each month
    assert (f.loc["B", [f"source_{m}" for m in rbl.MONTHS]] == "annual").all()
    np.testing.assert_allclose(f.loc["B", rbl.MONTHS].astype(float), f.at["B", "annual_factor"])


def test_negative_incremental_flow_makes_a_basin_unusable(setup):
    runoff, _, _, basins, _ = setup
    flows = _gage_flows(runoff)
    flows["B"] = flows["A"] * 0.5            # downstream gage below the upstream one
    comp = rbl.incremental_comparison(flows, runoff, basins)
    f = rbl.local_factors(comp)
    assert not f.at["B", "usable"] and "not positive" in f.at["B", "status"]


def test_donors_pick_the_most_similar_basin():
    num = pd.DataFrame({"elevation": [100, 900, 120, 880], "precipitation": [50, 80, 52, 79],
                        "peak_swe": [0, 10, 1, 9], "aspect": [10, 200, 20, 190],
                        "x_km": [0, 50, 2, 48], "y_km": [0, 0, 1, 1]}, index=[1, 2, 3, 4])
    lc = rbl.class_fractions(pd.Series(["3", "4", "3", "4"], index=[1, 2, 3, 4]))
    members = {"low": [1], "high": [2]}
    area = pd.Series(1.0, index=[1, 2, 3, 4])
    bnum, bcats = rbl.basin_characteristics(num, {"land_cover": lc}, members, area)
    terms = rbl.dissimilarity_terms(num, {"land_cover": lc}, bnum, bcats, rbl.similarity_scales(num))
    d = rbl.combined_dissimilarity(terms)
    donors = rbl.choose_donors(d, [3, 4], ["low", "high"], terms)
    assert donors.at[3, "donor"] == "low" and donors.at[4, "donor"] == "high"
    assert donors.at[3, "land_cover"] == 0.0
    # aspect is circular: 350 and 10 degrees are 20 degrees apart
    num2 = num.assign(aspect=[350, 200, 10, 190])
    bnum2, _ = rbl.basin_characteristics(num2, {}, members, area)
    t2 = rbl.dissimilarity_terms(num2, {}, bnum2, {}, rbl.similarity_scales(num2))
    assert t2["aspect"].at[3, "low"] == pytest.approx(20 / 180)


def test_hru_factor_table_and_factor_array(setup):
    runoff, _, _, basins, comp = setup
    f = rbl.local_factors(comp)
    donors = pd.DataFrame({"donor": ["B", "A"]}, index=[5, 6])
    tab = rbl.hru_factor_table(range(1, 7), basins, f, donors)
    assert tab.loc[[1, 2, 3, 4], "source"].tolist() == ["gaged"] * 4
    assert tab.at[1, "factor_gage"] == "A" and tab.at[3, "factor_gage"] == "B"
    assert tab.at[5, "source"] == "donor" and tab.at[5, "factor_gage"] == "B"
    fa = rbl.factor_array(tab, runoff)
    assert fa.shape == runoff.shape
    july = fa.sel(time="2001-07-01")
    assert float(july.sel(hru_id=3)) == pytest.approx(FB[7])
    assert float(july.sel(hru_id=1)) == pytest.approx(FA)


def test_leave_one_basin_out_runs_and_own_is_exact(setup):
    runoff, _, _, basins, comp = setup
    f = rbl.local_factors(comp)
    ids = pd.Index([1, 2, 3, 4], name="nhm_id")
    dissim = pd.DataFrame({"A": [0.0, 0.5, 0.5, 0.5], "B": [0.5, 0.0, 0.0, 0.0]}, index=ids)
    per, summary = rbl.leave_one_basin_out(comp, runoff, basins, f, dissim, distance=dissim)
    own = per[per["method"] == "own"]
    np.testing.assert_allclose(own["pbias_pct"], 0.0, atol=1e-9)
    assert {"raw", "own", "median_of_others", "donor", "nearest"} <= set(summary.index)
