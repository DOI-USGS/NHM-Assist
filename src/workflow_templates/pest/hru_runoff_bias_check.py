# %% [markdown]
# # HRU runoff bias check
#
# Compares the **streamflow gage observations** with the **sum of the monthly
# HRU runoff targets** (`hru_streamflow_monthly.nc`) over every HRU that
# contributes to each gage, then shows the bias month by month, per gage.
#
# **Inputs (all already produced by earlier notebooks):**
# - `hru_streamflow_monthly.nc` in `pestpp_ies/observation_data/`, as written by
#   `00_Subset_NHM_baselines_gfv2` (`ensemble_mean`, `lower_bound`, `upper_bound`
#   on `hru_id`). The older `00_Subset_NHM_baselines` layout is not supported.
#   This file sets the model's HRUs and is the file the correction is written to.
# - `runoff_targets.nc`, the full OHM runoff target file that notebook 00 subsets
#   from (`data_dependencies/pestpp_ies_dependencies/OHM_targets/`). With
#   `COMPARISON_PERIOD = "full_record"` (the default) the comparison is made on it.
# - `sf_efc.nc` daily gage discharge (notebook 1, `1_create_streamflow_observations`).
# - `myparam_pest_parval1.param` for the stream network (`tosegment`, `hru_segment`,
#   `poi_gage_segment`, `poi_gage_id`, `nhm_id`).
#
# **Units.** Both quantities are in cfs. The gage value is the mean of the daily
# discharge in each month. The HRU target is a monthly average daily rate in cfs
# per HRU, so summing over HRUs gives cfs. No unit conversion is applied.
#
# **Difference** = HRU runoff sum minus gage observation. Positive = the targets
# are higher than the gage; negative = the targets are low (the case the optional
# bias correction at the end of this notebook is meant to correct).
# `implied_factor` in the tables is the multiplier on the HRU sum that would
# remove the volume bias at each gage (gage total / HRU-sum total).
#
# **Nested gages.** Each gage uses *all* HRUs upstream of it, including HRUs that
# also drain to upstream gages. Gages are cumulative, not independent.
#
# ## Comparison period: as much record as the full ensemble allows
#
# `hru_streamflow_monthly.nc` holds only the calibration years (the odd water
# years of the runoff period in the calibration config table: 72 months for
# SandyRiver, WY2009-WY2019). That is a thin basis for a bias factor, and it
# drops every gage whose record misses those years. The bias is a property of
# the runoff targets, not of the calibration years, so by default this notebook
# compares on the **full OHM runoff target file** instead, over every month in
# which **every ensemble member in use** has a value at every model HRU. In those
# months `ensemble_mean` is the mean of the same members as the calibration
# targets, so it is the same quantity. Each gage is then compared over every one
# of those months that its own record covers: the largest overlap of the
# complete ensemble and the streamflow record.
#
# - **Which members.** All three (ERA5-Land, GLDAS-2.1 Noah, MWBM ClimGrid)
#   unless the basin drops some in `project_config/basin_target_choices.yaml`.
#   Notebook 00 applies the same file when it writes the calibration targets, so
#   the factors fitted here always match the targets they are applied to.
#   **SandyRiver drops GLDAS**: it was discovered during calibration that this
#   creates a better value for the mean (evidence in the YAML entry).
# - The months are found from the data, not set by hand. For the OHM targets
#   checked on 2026-11-23: with all three members, **January 2000 to December
#   2020** (252 months; GLDAS starts in January 2000 and MWBM ends in December
#   2020). With ERA5-Land and MWBM only (SandyRiver), **January 1979 to
#   December 2020** (504 months), which adds calibration gages whose records end
#   before 2000. Months where a member in use is missing are not used, because
#   the mean there would be over fewer members.
# - Calendar months, not whole water years, are kept, because the factors are
#   fitted per calendar month and per gage total. Odd and even water years are
#   both used.
# - The factors are still **applied** to the calibration targets in
#   `hru_streamflow_monthly.nc`; only the period they are estimated from changes.
# - `COMPARISON_PERIOD = "calibration_subset"` gives the previous behaviour,
#   comparing on `hru_streamflow_monthly.nc` itself.

# %%
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import io
from contextlib import redirect_stdout

with redirect_stdout(io.StringIO()):
    import pywatershed as pws

from rich.console import Console
from rich import pretty

warnings.filterwarnings("ignore")
pretty.install()
con = Console()

from assist.workspace.bridge import (
    resolve_workflow_root,
    resolve_project_notebook_context,
)
from assist.workspace.service import get_active_model_root
from assist.common.assist_utilities import load_subdomain_config
from assist.pest import runoff_bias_check as rbc
from assist.pest import runoff_bias_local as rbl

root_dir = resolve_workflow_root(cwd=os.getcwd())
project_context = resolve_project_notebook_context(cwd=os.getcwd(), env=os.environ)
if project_context:
    active_model_root = get_active_model_root(
        project_context["workspace_root"], project_context["project_root"].name
    )
    config_root = active_model_root / "config"
else:
    active_model_root = None
    config_root = root_dir

config = load_subdomain_config(config_root)

# %% [markdown]
# ## Settings
# Edit these and re-run from here.
#
# | Setting | Default | Meaning |
# |---|---|---|
# | `RUNOFF_FACTOR` | `1.0` | Multiplier on the HRU runoff sum. `1.0` compares the raw targets, which shows the bias. Set `1.83` to see the targets as written by `01_Prepare_observations_gfv2`. |
# | `RUNOFF_VARIABLE` | `ensemble_mean` | Which runoff variable to sum. |
# | `COMPARISON_PERIOD` | `"full_record"` | `"full_record"`: compare on the full OHM `runoff_targets.nc`, in every month where at least `MIN_SOURCES` members have a value at every model HRU (see "Comparison period" above). `"calibration_subset"`: compare on `hru_streamflow_monthly.nc` (calibration years only). |
# | `MIN_SOURCES` | `None` | Ensemble members required in a month at every model HRU (`"full_record"` only). `None` = every member in use (see "Which members" above), so the mean is the same quantity as the calibration targets. |
# | `OHM_TARGETS_DIR` | `None` | Folder holding `runoff_targets.nc`. `None` = `data_dependencies/pestpp_ies_dependencies/OHM_targets`, the folder notebook 00 reads. |
# | `SHOW_BOUNDS` | `True` | Also sum `lower_bound` / `upper_bound` (if in the file) and draw them as a band. |
# | `MIN_VALID_DAY_FRACTION` | `0.8` | A gage month needs at least this share of days with data, else it is left out. |
# | `MIN_HRU_COVERAGE` | `1.0` | Share of a gage's contributing HRUs that must have a target. `1.0` skips gages with any contributing HRU outside the target file. Lower it to keep them (the sum then undercounts). |
# | `GAGES` | `None` | `None` = every gage with observations. Or a list of gage ids. Gages on the excluded-gage list (`project_config/runoff_bias_excluded_gages.csv`, see "Excluded gages" below) are always left out. |
#
# **Suggested correction factor** (section near the end; uses the calibration gages only,
# always against the raw targets, whatever `RUNOFF_FACTOR` is):
#
# | Setting | Default | Meaning |
# |---|---|---|
# | `CAL_GAGES` | `None` | `None` = gages with `ohm_cal == "yes"` in `metadata/npoigages_cal_list_<subdomain>.xlsx`, the list notebook 01 uses. Or a list of gage ids. |
# | `MIN_MONTHS_PER_GAGE` | `12` | A calibration gage needs at least this many compared months. 12 is one full seasonal cycle; one year is a weak basis, so raise it (24 or more) if you have the record. |
# | `MAX_MONTHLY_CV` | `0.30` | A calendar month gets its own factor only when the gage-to-gage spread (std / mean of the per-gage factors) is at most this. Other months use the annual factor. |
# | `MIN_GAGES_FOR_MONTHLY` | `3` | Fewest gages needed before a calendar month can have its own factor. |
# | `CURRENT_FACTOR` | `1.83` | A fixed single factor scored alongside the new ones (1.83 was the value formerly hardcoded in `01_Prepare_observations_gfv2`, which no longer applies it). |
# | `MIN_LOO_IMPROVEMENT` | `0.10` | The monthly factors are suggested only if they cut the held-out error (normalized RMSE) by at least this share against the single factor. |
#
# **Applying the correction** (last section before the tables are saved):
#
# | Setting | Default | Meaning |
# |---|---|---|
# | `APPLY_BIAS_CORRECTION` | `False` | `True` writes `adj_mean`, `adj_lower` and `adj_upper` into `hru_streamflow_monthly.nc`, using the factors of `CORRECTION_METHOD`. `False` removes any existing `adj_*` variables. Re-run `01_Prepare_observations_gfv2` afterwards. |
# | `CORRECTION_METHOD` | `"local"` | `"local"`: a factor per HRU and calendar month, from the incremental basin the HRU is in, or from the most similar basin for HRUs outside every usable incremental basin (section "Local factors by incremental basin"). `"basin_wide"`: one factor per calendar month for every HRU, from the calibration gages (section "Suggested correction factor"). |
#
# **Local factors** (section "Local factors by incremental basin"; every gage with
# observations except the excluded-gage list, over the comparison period):
#
# | Setting | Default | Meaning |
# |---|---|---|
# | `LOCAL_CAL_GAGES_ONLY` | `True` | `True`: incremental basins are defined by the calibration gages only (`ohm_cal == "yes"`, or `CAL_GAGES`); the area of any other gage is part of the incremental basin of the calibration gage below it. `False`: every gage with observations is used. The excluded-gage list applies either way. |
# | `LOCAL_MIN_MONTHS` | `12` | An incremental basin needs at least this many compared months to be usable. |
# | `LOCAL_MIN_YEARS_PER_MONTH` | `3` | A calendar month gets its own factor in a basin only with at least this many years of that month; otherwise it uses the basin's annual factor. |
# | `DONOR_WEIGHTS` | all `1.0` | Weight of each similarity term when an ungaged HRU picks a donor basin. `0` drops a term. Terms: `elevation`, `precipitation` (mean annual), `peak_swe` (mean annual peak), `land_cover` (`cov_type`), `aspect`, `distance`, `geology_1`, `geology_2`. |
# | `GEOLOGY_FIELDS` | `GENERALIZE`, `MAJOR1` | SGMC fields used as first-order (`geology_1`, generalized lithology) and second-order (`geology_2`, dominant lithology) geology. |
# | `REFRESH_GEOLOGY` | `False` | `True` downloads the SGMC polygons again instead of using the cached `sgmc_geology.gpkg`. |

# %%
RUNOFF_FACTOR = 1.0
RUNOFF_VARIABLE = "ensemble_mean"
COMPARISON_PERIOD = "full_record"   # "full_record" or "calibration_subset"
MIN_SOURCES = None
OHM_TARGETS_DIR = None
SHOW_BOUNDS = True
MIN_VALID_DAY_FRACTION = 0.8
MIN_HRU_COVERAGE = 1.0
GAGES = None

CAL_GAGES = None
MIN_MONTHS_PER_GAGE = 12
MAX_MONTHLY_CV = 0.30
MIN_GAGES_FOR_MONTHLY = 3
CURRENT_FACTOR = 1.83
MIN_LOO_IMPROVEMENT = 0.10

APPLY_BIAS_CORRECTION = True
CORRECTION_METHOD = "local"   # "local" or "basin_wide"

LOCAL_CAL_GAGES_ONLY = True   # False = every gage with observations
LOCAL_MIN_MONTHS = 12
LOCAL_MIN_YEARS_PER_MONTH = 3
DONOR_WEIGHTS = {
    "elevation": 1.0,
    "precipitation": 1.0,
    "peak_swe": 1.0,
    "land_cover": 1.0,
    "aspect": 1.0,
    "distance": 1.0,
    "geology_1": 1.0,
    "geology_2": 1.0,
}
GEOLOGY_FIELDS = {"geology_1": "GENERALIZE", "geology_2": "MAJOR1"}
REFRESH_GEOLOGY = False

# %% [markdown]
# ## Load gage observations, HRU runoff targets and stream network

# %%
obsdir = config["model_dir"] / "pestpp_ies" / "observation_data"
runoff_ds = xr.open_dataset(obsdir / "hru_streamflow_monthly.nc")
runoff_ds.load()
if RUNOFF_VARIABLE not in runoff_ds or "hru_id" not in runoff_ds.dims:
    raise KeyError(
        f"{RUNOFF_VARIABLE!r} on an 'hru_id' dimension was not found in "
        f"hru_streamflow_monthly.nc (variables: {list(runoff_ds.data_vars)}, "
        f"dims: {list(runoff_ds.dims)}). This template expects the file written by "
        "00_Subset_NHM_baselines_gfv2 (ensemble_mean / lower_bound / upper_bound on "
        "hru_id). The older 00_Subset_NHM_baselines writes runoff_mwbm / runoff_min / "
        "runoff_max on nhru and is not supported."
    )
print(runoff_ds[RUNOFF_VARIABLE].attrs.get("units"), runoff_ds[RUNOFF_VARIABLE].dims)

# Runoff members for this basin (project_config/basin_target_choices.yaml), the
# same choice notebook 00 applied when it wrote hru_streamflow_monthly.nc.
from assist.pest import basin_target_choices as btc

runoff_choice = btc.runoff_choice(
    btc.basin_choices_path(project_context),
    config["subdomain"],
    available=btc.available_runoff_members(runoff_ds) or btc.RUNOFF_MEMBERS,
)
con.print(
    f"[bold yellow]{runoff_choice.describe()}[/bold yellow]" if runoff_choice.changed
    else runoff_choice.describe()
)
_file_members = runoff_ds[RUNOFF_VARIABLE].attrs.get("members_used")
if runoff_choice.changed and _file_members != ",".join(runoff_choice.members):
    raise ValueError(
        f"hru_streamflow_monthly.nc was built from members {_file_members or 'all (no rebuild)'}, "
        f"but basin_target_choices.yaml now asks for {runoff_choice.members}. Re-run "
        "00_Subset_NHM_baselines_gfv2 so the calibration targets and this check use the "
        "same members."
    )
if not runoff_choice.changed and _file_members:
    raise ValueError(
        f"hru_streamflow_monthly.nc was rebuilt from members {_file_members}, but "
        "basin_target_choices.yaml has no runoff choice for this basin. Re-run "
        "00_Subset_NHM_baselines_gfv2."
    )

# The data the comparison is made on. The correction is always written to runoff_ds.
_compare_vars = [v for v in (RUNOFF_VARIABLE, "lower_bound", "upper_bound") if v in runoff_ds]
if COMPARISON_PERIOD == "calibration_subset":
    compare_ds = runoff_ds[_compare_vars]
    period_note = "calibration years in hru_streamflow_monthly.nc"
elif COMPARISON_PERIOD == "full_record":
    _ohm_dir = (
        root_dir / "data_dependencies" / "pestpp_ies_dependencies" / "OHM_targets"
        if OHM_TARGETS_DIR is None else Path(OHM_TARGETS_DIR)
    )
    _full_path = _ohm_dir / "runoff_targets.nc"
    if not _full_path.is_file():
        raise FileNotFoundError(
            f"{_full_path} not found. Set OHM_TARGETS_DIR to the folder notebook 00 "
            "reads runoff_targets.nc from, or set COMPARISON_PERIOD = 'calibration_subset'."
        )
    with xr.open_dataset(_full_path) as _full:
        _ids = runoff_ds["hru_id"].values
        _missing = np.setdiff1d(_ids, _full["hru_id"].values)
        if _missing.size:
            raise KeyError(f"{_missing.size} model HRUs are not in {_full_path.name}, e.g. {_missing[:5]}")
        _keep = _compare_vars + ["n_sources"] + btc.available_runoff_members(_full)
        compare_ds = btc.rebuild_runoff_ensemble(
            _full[_keep].sel(hru_id=_ids).load(), runoff_choice
        )
    _need = len(runoff_choice.members) if MIN_SOURCES is None else int(MIN_SOURCES)
    _all_members = (compare_ds["n_sources"] >= _need).all(dim="hru_id")
    compare_ds = compare_ds.sel(time=_all_members.values)[_compare_vars]
    if compare_ds.sizes["time"] == 0:
        raise ValueError(f"No month has at least {_need} members at every model HRU.")
    _t = pd.DatetimeIndex(compare_ds.indexes["time"])
    _gaps = int((np.diff(_t.year * 12 + _t.month) > 1).sum())
    period_note = (
        f"{_t.min():%Y-%m} to {_t.max():%Y-%m}, {len(_t)} months with >= {_need} of "
        f"{', '.join(runoff_choice.members)} at all {len(_ids)} HRUs"
        + (f" ({_gaps} gaps)" if _gaps else "")
    )
else:
    raise ValueError("COMPARISON_PERIOD must be 'full_record' or 'calibration_subset'.")
con.print(f"Comparison period: [bold]{period_note}[/bold]")

sf_ds = xr.open_dataset(config["nc_files_dir"] / "sf_efc.nc")
discharge = sf_ds["discharge"]
print("discharge units:", discharge.attrs.get("units"))

params = pws.parameters.PrmsParameters.load(
    config["model_dir"] / "myparam_pest_parval1.param"
).parameters

# %%
gage_monthly = rbc.gage_monthly_cfs(discharge, MIN_VALID_DAY_FRACTION)
# Gages with observations: at least one valid month.
gages_with_obs = [g for g in gage_monthly.columns if gage_monthly[g].notna().any()]
if GAGES is not None:
    gages_with_obs = [g for g in gages_with_obs if g in {str(x).strip() for x in GAGES}]
con.print(f"{len(gages_with_obs)} gages with observations")

# %% [markdown]
# ## Excluded gages
# Some gages have observations that should not be used to judge the runoff
# targets: a very short record, a record that is mostly estimated, or flow that
# is regulated or diverted. Those gages are listed once per project in
# **`project_config/runoff_bias_excluded_gages.csv`**, with columns
# `poi_gage_id`, `child_domain` (the model the gage was found in), `reason` and
# `date`. A listed gage is left out of **every** section of this notebook,
# including the calibration-gage factors, in every model that contains it. The
# list lives in `project_config` because a model's `pestpp_ies` folder is often
# deleted and rebuilt.
#
# The list only affects this check. It does not change the streamflow
# calibration targets written by notebook 01.
#
# > **If you find a gage in this notebook that should be left out because of the
# > quality of its observations, add a row for it to
# > `runoff_bias_excluded_gages.csv` with the reason, then re-run from here.**

# %%
excluded_path = rbc.excluded_gages_path(project_context)
excluded = rbc.read_excluded_gages(excluded_path)
excluded_reason = dict(zip(excluded["poi_gage_id"], excluded["reason"]))
_dropped = [g for g in gages_with_obs if g in excluded_reason]
gages_with_obs = [g for g in gages_with_obs if g not in excluded_reason]

if excluded_path is None:
    con.print("Not running inside a project, so there is no excluded-gage list.")
elif not excluded_path.exists():
    con.print(f"No excluded-gage list at {excluded_path}; every gage is used.")
else:
    con.print(f"Excluded-gage list: {excluded_path} ({len(excluded)} gage(s) listed)")
    for g in _dropped:
        con.print(f"  [bold yellow]excluded[/bold yellow] {g}: {excluded_reason[g] or 'no reason given'}")
    _absent = [g for g in excluded_reason if g not in _dropped]
    if _absent:
        con.print(f"  listed but not a gage with observations in this model (ignored): {', '.join(_absent)}")
con.print(f"{len(gages_with_obs)} gages used in this check")
con.print(
    "[italic]If a gage below should be left out because of the quality of its "
    f"observations, add it to {rbc.EXCLUDED_GAGES_FILENAME} in project_config "
    "(poi_gage_id, child_domain, reason, date) and re-run from this cell.[/italic]"
)

# %% [markdown]
# ## Sum HRU runoff over each gage's contributing HRUs
# The coverage table lists, per gage, how many contributing HRUs have a target.
# Gages with contributing HRUs outside the target file are handled per
# `MIN_HRU_COVERAGE`. Gages missing from the parameter file are reported and skipped.

# %%
hru_sum, coverage = rbc.hru_sum_by_gage(
    compare_ds[RUNOFF_VARIABLE], gages_with_obs, params, MIN_HRU_COVERAGE
)
coverage

# %%
bounds_sum = {}
if SHOW_BOUNDS:
    for b in ("lower_bound", "upper_bound"):
        if b in compare_ds:
            bounds_sum[b], _ = rbc.hru_sum_by_gage(
                compare_ds[b], gages_with_obs, params, MIN_HRU_COVERAGE
            )
        else:
            con.print(f"[yellow]{b} is not in hru_streamflow_monthly.nc; no band drawn.[/yellow]")
    if len(bounds_sum) == 2:
        con.print("Summed lower_bound / upper_bound found; drawn as a band.")

# %%
comp = rbc.build_comparison(gage_monthly, hru_sum, RUNOFF_FACTOR)
coverage = rbc.add_comparison_status(coverage, comp)
not_compared = coverage[coverage["n_compared_months"] == 0]
settings = rbc.settings_summary(
    RUNOFF_FACTOR=RUNOFF_FACTOR,
    RUNOFF_VARIABLE=RUNOFF_VARIABLE,
    COMPARISON_PERIOD=COMPARISON_PERIOD,
    comparison_months=period_note,
    runoff_members=", ".join(runoff_choice.members),
    SHOW_BOUNDS=SHOW_BOUNDS,
    MIN_VALID_DAY_FRACTION=MIN_VALID_DAY_FRACTION,
    MIN_HRU_COVERAGE=MIN_HRU_COVERAGE,
    GAGES="all gages with observations" if GAGES is None else list(GAGES),
    excluded_gages=", ".join(_dropped) or "none",
    CAL_GAGES="ohm_cal == yes in the calibration list" if CAL_GAGES is None else list(CAL_GAGES),
    MIN_MONTHS_PER_GAGE=MIN_MONTHS_PER_GAGE,
    MAX_MONTHLY_CV=MAX_MONTHLY_CV,
    MIN_GAGES_FOR_MONTHLY=MIN_GAGES_FOR_MONTHLY,
    CURRENT_FACTOR=CURRENT_FACTOR,
    MIN_LOO_IMPROVEMENT=MIN_LOO_IMPROVEMENT,
    APPLY_BIAS_CORRECTION=APPLY_BIAS_CORRECTION,
    CORRECTION_METHOD=CORRECTION_METHOD,
    LOCAL_CAL_GAGES_ONLY=LOCAL_CAL_GAGES_ONLY,
    LOCAL_MIN_MONTHS=LOCAL_MIN_MONTHS,
    LOCAL_MIN_YEARS_PER_MONTH=LOCAL_MIN_YEARS_PER_MONTH,
    DONOR_WEIGHTS=DONOR_WEIGHTS,
    GEOLOGY_FIELDS=GEOLOGY_FIELDS,
    n_gages_with_obs=len(gages_with_obs),
    n_gages_compared=comp["poi_gage_id"].nunique(),
    n_compared_months=len(comp),
)
print(settings.to_string(index=False))
if len(not_compared):
    con.print(f"[yellow]{len(not_compared)} gage(s) with observations are NOT in the outputs:[/yellow]")
    print(not_compared[["poi_gage_id", "status"]].to_string(index=False))
coverage

# %% [markdown]
# ## Overall bias per gage
# `pbias_pct` = 100 x sum(HRU sum - gage) / sum(gage). Negative = targets low.

# %%
overall = rbc.overall_bias(comp)
overall.round(3)

# %% [markdown]
# ## Bias by calendar month, per gage
# Mean difference (cfs) and percent bias for each gage and calendar month.

# %%
by_month = rbc.monthly_bias(comp)
by_month.round(3)

# %%
if not by_month.empty:
    piv = by_month["pbias_pct"].unstack("month")
    piv.columns = [rbc.MONTH_LABELS[m - 1] for m in piv.columns]
    fig = go.Figure(
        go.Heatmap(
            z=piv.values, x=list(piv.columns), y=list(piv.index),
            colorscale="RdBu", zmid=0, colorbar=dict(title="pbias %"),
        )
    )
    fig.update_layout(
        title="Percent bias by calendar month (HRU runoff sum vs gage)",
        height=max(350, 22 * len(piv) + 150), yaxis=dict(type="category"),
    )
    fig.show()

# %% [markdown]
# ## Time series per gage
# Top panel: gage observation (black) and summed HRU runoff target (red; band
# is the summed lower/upper bound when available). Bottom panel: difference,
# HRU sum minus gage.

# %%
for g in comp["poi_gage_id"].unique():
    d = comp[comp["poi_gage_id"] == g].set_index("time")
    # Reindex to a regular monthly axis so gaps break the lines.
    idx = pd.date_range(d.index.min(), d.index.max(), freq="MS")
    d = d.reindex(idx)
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35],
        vertical_spacing=0.06,
    )
    if "lower_bound" in bounds_sum and "upper_bound" in bounds_sum:
        lo = bounds_sum["lower_bound"].get(g)
        hi = bounds_sum["upper_bound"].get(g)
        if lo is not None and hi is not None:
            lo = lo.reindex(idx) * RUNOFF_FACTOR
            hi = hi.reindex(idx) * RUNOFF_FACTOR
            fig.add_trace(go.Scatter(x=idx, y=hi, mode="lines", line=dict(width=0),
                                     showlegend=False), row=1, col=1)
            fig.add_trace(go.Scatter(x=idx, y=lo, mode="lines", line=dict(width=0),
                                     fill="tonexty", fillcolor="rgba(200,0,0,0.15)",
                                     name="HRU sum lower-upper"), row=1, col=1)
    fig.add_trace(go.Scatter(x=idx, y=d["gage_obs"], mode="lines+markers",
                             name="Gage observed", line=dict(color="black", width=1.5),
                             marker=dict(size=4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=idx, y=d["hru_sum"], mode="lines+markers",
                             name="Sum of HRU runoff target",
                             line=dict(color="firebrick", width=1.5),
                             marker=dict(size=4)), row=1, col=1)
    fig.add_trace(go.Bar(x=idx, y=d["diff"], name="HRU sum - gage",
                         marker_color=np.where(d["diff"].fillna(0) >= 0, "firebrick", "royalblue")),
                  row=2, col=1)
    fig.add_hline(y=0, line_width=1, line_color="gray", row=2, col=1)
    row = overall.loc[g]
    fig.update_layout(
        height=600, hovermode="x unified",
        title=(f"Gage {g}: mean diff {row['mean_diff_cfs']:.1f} cfs, "
               f"pbias {row['pbias_pct']:.0f}%, implied factor {row['implied_factor']:.2f} "
               f"(RUNOFF_FACTOR={RUNOFF_FACTOR}, n={int(row['n_months'])} months)"),
        legend=dict(orientation="h", y=-0.1),
    )
    fig.update_yaxes(title_text="Flow (cfs)", row=1, col=1)
    fig.update_yaxes(title_text="Difference (cfs)", row=2, col=1)
    fig.show()

# %% [markdown]
# ## Suggested correction factor (calibration gages)
# The sections above look at every gage. This one answers a narrower question:
# **what multiplier on the HRU runoff targets, applied across the whole basin, would
# remove the bias seen at the calibration gages?** Only the calibration gages are used
# (`ohm_cal == "yes"`), since those are the gages whose observations the calibration
# will see. It always compares against the **raw** targets, so the factors multiply the
# targets directly whatever `RUNOFF_FACTOR` is set to above.
#
# **Method**
# 1. Per gage, factor = total gage flow / total HRU-sum flow over its compared months.
# 2. **Single factor** = the median of the per-gage factors. Each gage counts once, so a
#    large downstream gage does not dominate and one odd gage does not move it.
# 3. **Monthly factors** = for each calendar month, the median across gages. A month is
#    only trusted when the gages agree (spread at most `MAX_MONTHLY_CV`); the other
#    months fall back to the single factor.
# 4. **Leave-one-gage-out check.** Each gage is held out in turn, the factors are fitted on
#    the rest, and the held-out gage is scored. This estimates how the correction does
#    on a gage it was not fitted to, which is what a basin-wide correction needs.
# 5. The monthly factors are suggested only if they beat the single factor in that check
#    by `MIN_LOO_IMPROVEMENT`. Otherwise the single factor is suggested.

# %%
# Always the RAW targets (factor 1.0), so the results are multipliers on the targets.
comp_raw = rbc.build_comparison(gage_monthly, hru_sum, 1.0)
cal_ids, cal_sheet = rbc.read_calibration_gages(
    config["model_dir"] / "metadata", config["subdomain"]
)
if CAL_GAGES is not None:
    cal_ids = [str(g).strip() for g in CAL_GAGES]
elif cal_ids is None:
    raise FileNotFoundError(
        "No npoigages_cal_list_<subdomain>.xlsx in "
        f"{config['model_dir'] / 'metadata'}. Put the calibration list there, or set "
        "CAL_GAGES to a list of gage ids in the Settings cell."
    )
if not cal_ids:
    raise ValueError("No calibration gages: no ohm_cal == 'yes' rows, and CAL_GAGES is empty.")

comp_cal, cal_report = rbc.select_calibration_gages(
    comp_raw, cal_ids, coverage, MIN_MONTHS_PER_GAGE, excluded=excluded_reason
)
n_cal = comp_cal["poi_gage_id"].nunique()
con.print(f"{n_cal} of {len(cal_ids)} calibration gages can be used")
print(cal_report.to_string(index=False))
if n_cal == 0:
    raise ValueError("None of the calibration gages has enough compared months.")
if n_cal < 3:
    con.print(
        f"[yellow]Only {n_cal} calibration gage(s). The median is a weak summary and the "
        "leave-one-gage-out check needs 3.[/yellow]"
    )

# %% [markdown]
# ### Factor at each calibration gage
# `annual_factor` is the multiplier on the raw HRU runoff that would remove the volume
# bias at that gage. `gagesII` is the reference class from the calibration list, if given.

# %%
annual, monthly = rbc.gage_factors(comp_cal)
a_med, tab = rbc.basin_factors(annual, monthly, MAX_MONTHLY_CV, MIN_GAGES_FOR_MONTHLY)
loo_lo, loo_hi = rbc.leave_one_out_median_range(annual)

gage_tbl = pd.DataFrame(
    {"annual_factor": annual, "n_months": comp_cal.groupby("poi_gage_id").size()}
)
if cal_sheet is not None:
    _info = cal_sheet.drop_duplicates("poi_gage_id").set_index("poi_gage_id")
    for _col in ("poi_name", "gagesII"):
        if _col in _info.columns:
            gage_tbl[_col] = _info[_col].reindex(gage_tbl.index)
con.print(
    f"median {a_med:.2f}  mean {annual.mean():.2f}  range {annual.min():.2f} to "
    f"{annual.max():.2f}  (std/mean {annual.std(ddof=1) / annual.mean():.2f})"
    if n_cal > 1 else f"single gage factor {a_med:.2f}"
)
gage_tbl.round(2)

# %%
fig = go.Figure(go.Bar(x=list(annual.index), y=annual.values, name="Gage factor"))
fig.add_hline(y=a_med, line_color="black", annotation_text=f"median {a_med:.2f}")
fig.add_hline(y=CURRENT_FACTOR, line_dash="dash", line_color="firebrick",
              annotation_text=f"current {CURRENT_FACTOR}", annotation_position="bottom right")
fig.add_hline(y=1.0, line_width=1, line_color="gray")
fig.update_layout(
    title="Factor on the raw HRU runoff target needed to match each calibration gage",
    xaxis=dict(type="category", title="Gage"), yaxis_title="Factor (gage / HRU sum)",
    height=420,
)
fig.show()

# %% [markdown]
# ### Factor by calendar month
# Thin lines are single gages. The black line is the median across gages. Filled
# markers are months the gages agree on (spread at most `MAX_MONTHLY_CV`); open markers
# are months where they do not, and those months use the single factor.

# %%
fig = go.Figure()
for g in monthly.index:
    fig.add_trace(go.Scatter(x=rbc.MONTH_LABELS, y=monthly.loc[g].values, mode="lines",
                             name=str(g), line=dict(width=1), opacity=0.6))
fig.add_trace(go.Scatter(
    x=rbc.MONTH_LABELS, y=tab["median_factor"].values, mode="lines+markers",
    name="Median across gages", line=dict(color="black", width=3),
    marker=dict(size=10, color=np.where(tab["reliable"], "black", "white"),
                line=dict(color="black", width=2)),
))
fig.add_hline(y=a_med, line_color="black", line_dash="dot",
              annotation_text=f"single factor {a_med:.2f}")
fig.add_hline(y=CURRENT_FACTOR, line_dash="dash", line_color="firebrick",
              annotation_text=f"current {CURRENT_FACTOR}", annotation_position="bottom right")
fig.update_layout(
    title="Monthly factor at each calibration gage (open marker = gages disagree)",
    yaxis_title="Factor (gage / HRU sum)", height=480, hovermode="x unified",
)
fig.show()
tab.round(2)

# %% [markdown]
# ### Leave-one-gage-out check
# Each calibration gage is held out, the factors are fitted on the others, and the held-out
# gage is scored. `raw` is no correction, `current` is `CURRENT_FACTOR`, `annual` is the
# single factor, `monthly` is the monthly factors. `pbias_pct` should be near 0 and
# `nrmse` (RMS monthly error / mean gage flow) low. Gages are nested, so a held-out gage
# shares HRUs with the others and this is still a favorable test.

# %%
loo_gage, loo_summary = rbc.leave_one_gage_out(
    comp_cal, MAX_MONTHLY_CV, MIN_GAGES_FOR_MONTHLY, CURRENT_FACTOR
)
method = rbc.recommend_method(loo_summary, MIN_LOO_IMPROVEMENT)
if loo_summary.empty:
    con.print("[yellow]Fewer than 3 calibration gages: no leave-one-gage-out check.[/yellow]")
else:
    print("Held-out score, averaged over gages:")
    print(loo_summary.round(3).to_string())
    print("\nHeld-out percent bias by gage:")
    print(loo_gage.pivot(index="poi_gage_id", columns="method", values="pbias_pct").round(0).to_string())

# %% [markdown]
# ### Bias that is left after the single factor
# Median percent bias by calendar month after applying the single factor. Where this
# is far from 0 the correction is too strong (positive) or too weak (negative) for
# that season, even though the annual volume is right.

# %%
resid = rbc.monthly_pbias_after(comp_cal, a_med)
resid_cur = rbc.monthly_pbias_after(comp_cal, CURRENT_FACTOR)
left = pd.DataFrame(
    {f"after single factor {a_med:.2f}": resid.median(),
     f"after current {CURRENT_FACTOR}": resid_cur.median()}
).T
left.columns = rbc.MONTH_LABELS
left.round(0)

# %% [markdown]
# ### Suggested correction

# %%
suggest = tab[["n_gages", "median_factor", "min_factor", "max_factor", "cv", "reliable"]].copy()
suggest.insert(0, "month_name", rbc.MONTH_LABELS)
suggest["suggested_factor"] = tab["factor_monthly"] if method == "monthly" else a_med

_pct = lambda f: 100.0 * (f - 1.0)  # noqa: E731
con.rule("Suggested correction")
con.print(f"Calibration gages used: {n_cal} ({', '.join(map(str, annual.index))})")
con.print(
    f"Single factor: [bold]{a_med:.2f}[/bold] (raise the HRU runoff targets by "
    f"{_pct(a_med):.0f}%). Gage-to-gage range {annual.min():.2f} to {annual.max():.2f}; "
    + (f"dropping any one gage moves it between {loo_lo:.2f} and {loo_hi:.2f}." if n_cal >= 3 else "")
)
if not loo_summary.empty:
    con.print(
        "Held-out error (normalized RMSE): "
        + ", ".join(f"{m} {loo_summary.loc[m, 'mean_nrmse']:.2f}" for m in loo_summary.index)
    )
if method == "monthly":
    con.print("Method: [bold]monthly factors[/bold] (they beat the single factor in the held-out check).")
    n_rel = int(tab["reliable"].sum())
    if n_rel < 12:
        con.print(
            f"{n_rel} of 12 months have their own factor; "
            + ", ".join(rbc.MONTH_LABELS[m - 1] for m in tab.index[~tab["reliable"]])
            + " use the single factor."
        )
else:
    con.print("Method: [bold]single factor[/bold].")
    if not loo_summary.empty:
        con.print("Monthly factors did not improve the held-out error enough to be worth the added complexity.")
    con.print(
        "Applying the correction (below) still uses the monthly factors; this is "
        "the held-out result for comparison."
    )

print("\nMonthly factors applied when APPLY_BIAS_CORRECTION = True:")
print(
    tab["factor_monthly"]
    .rename(index=dict(zip(tab.index, rbc.MONTH_LABELS)))
    .round(3)
    .to_string()
)

_notes = []
if n_cal < 5:
    _notes.append(f"Only {n_cal} calibration gages: treat the number as approximate.")
_short = gage_tbl.index[gage_tbl["n_months"] < 24].tolist()
if _short:
    _notes.append(f"Gages with under 24 compared months (weak basis): {', '.join(map(str, _short))}.")
_dis = [rbc.MONTH_LABELS[m - 1] for m in tab.index[~tab["reliable"]]]
if _dis:
    _notes.append(f"No consistent factor in {', '.join(_dis)}: the gages disagree.")
if "gagesII" in gage_tbl.columns:
    _cls = gage_tbl["gagesII"].fillna("unclassified").value_counts().to_dict()
    _notes.append(f"Calibration gages by reference class: {_cls}.")
for n in _notes:
    con.print(f"  - {n}")
suggest.round(3)

# %% [markdown]
# ## Local factors by incremental basin
# The basin-wide factor above fixes the basin's monthly volume, but the bias
# differs between sub-basins. In SandyRiver, the basin-wide correction left the
# July-August targets at 3-4 times the gage flow at Blazed Alder Creek
# (14138800), while other gages were close. This section fits factors locally
# instead. `CORRECTION_METHOD = "local"` applies them.
#
# **Method** (`assist.pest.runoff_bias_local`)
# 1. **Incremental basins.** Each gage used (the calibration gages with
#    `LOCAL_CAL_GAGES_ONLY = True`, the default, or every gage with observations
#    with `False`; the excluded-gage list applies either way) gets the HRUs
#    upstream of it, minus the HRUs upstream of any other gage used above it. Its incremental flow is its flow minus the
#    flow of the gages immediately upstream, in months where all of them have
#    data. Each HRU is in at most one incremental basin.
# 2. **Factors.** For each calendar month, total incremental flow / total
#    incremental HRU target. A month with fewer than `LOCAL_MIN_YEARS_PER_MONTH`
#    years, or a non-positive total, uses the basin's annual factor. A basin with
#    fewer than `LOCAL_MIN_MONTHS` months, or a non-positive annual total, is not
#    usable. No cap is applied.
# 3. **Donors.** An HRU outside every usable incremental basin takes the factors
#    of the most similar usable basin: a weighted mean (`DONOR_WEIGHTS`) of
#    differences in mean elevation, mean annual precipitation, mean annual peak
#    SWE, land cover, aspect, distance, and first- and second-order SGMC geology,
#    each scaled to about 0-1.
#
# **Check the gages.** Incremental flow is a difference of gage records, so a
# diversion, a reservoir or a misplaced gage shows up as a factor far from 1, or
# as a basin that is not usable. Basins with an annual factor outside 0.5-2 or a
# monthly factor above 4 are listed below for review. A gage whose flow is not
# the natural flow of its basin belongs on the excluded-gage list. For example,
# the Bull Run diversion to Portland (14139920) is a conduit, not a stream.

# %%
local_dir = config["model_dir"] / "pestpp_ies" / "runoff_bias_check"
local_dir.mkdir(parents=True, exist_ok=True)
local_runoff = compare_ds[RUNOFF_VARIABLE]
# cal_ids (ohm_cal == "yes", or CAL_GAGES) comes from the calibration-gage section above.
if LOCAL_CAL_GAGES_ONLY:
    _cal_set = {str(g).strip() for g in cal_ids}
    local_gages = [g for g in gages_with_obs if g in _cal_set]
    _not_cal = [g for g in gages_with_obs if g not in _cal_set]
    con.print(
        f"LOCAL_CAL_GAGES_ONLY = True: {len(local_gages)} calibration gages used "
        f"({', '.join(local_gages)}). Not used (not calibration gages): {', '.join(_not_cal) or 'none'}."
    )
else:
    local_gages = list(gages_with_obs)
    con.print(f"LOCAL_CAL_GAGES_ONLY = False: all {len(local_gages)} gages with observations used.")
local_sets, _local_missing = rbl.gage_hru_sets(local_gages, params)
local_basins = rbl.incremental_basins(local_sets, priority=gage_monthly.notna().sum().to_dict())
local_comp = rbl.incremental_comparison(gage_monthly, local_runoff, local_basins)
local_fac = rbl.local_factors(local_comp, LOCAL_MIN_MONTHS, LOCAL_MIN_YEARS_PER_MONTH)

local_table = local_basins[["n_hru", "n_incremental", "upstream", "status"]].rename(
    columns={"status": "basin_status"}
).join(local_fac[["n_months", "annual_factor"] + rbl.MONTHS + ["usable", "status"]], how="left")
local_table["upstream"] = local_table["upstream"].map(", ".join)
local_table["usable"] = local_table["usable"].fillna(False).astype(bool)
local_table["status"] = local_table["status"].fillna("no compared month")
local_usable = list(local_fac.index[local_fac["usable"]])
if _local_missing:
    con.print(f"Not in the parameter file (left out): {', '.join(_local_missing)}")
con.print(f"{len(local_usable)} of {len(local_table)} incremental basins are usable.")
_review = local_fac.loc[local_usable]
_review = _review[(_review["annual_factor"] > 2) | (_review["annual_factor"] < 0.5)
                  | (_review[rbl.MONTHS].astype(float).max(axis=1) > 4)]
if len(_review):
    con.print(
        "[bold yellow]Review these basins (annual factor outside 0.5-2 or a monthly factor "
        f"above 4): {', '.join(_review.index)}.[/bold yellow] If a gage's flow is not the "
        f"natural flow of its basin, add it to {rbc.EXCLUDED_GAGES_FILENAME} and re-run."
    )
local_table.round(2)

# %% [markdown]
# ### HRU characteristics for choosing donors
# Elevation, aspect and land cover (`cov_type`) come from the parameter file,
# mean annual precipitation from `prcp.nc` (full water years), mean annual peak
# SWE from the SWE targets (`SWE.nc`), and HRU centroids from
# `GIS/model_layers.gpkg`. Geology is the area share of each SGMC class in each
# HRU, from the same SGMC service as the hydrofabric maps, cached in
# `runoff_bias_check/sgmc_geology.gpkg`. If the service cannot be reached, the
# geology terms are dropped and the other terms are used.

# %%
import geopandas as gpd
from assist.common.map_template import make_geo_map

_nid = np.asarray(params["nhm_id"]).astype(int)
hru_area_s = pd.Series(np.asarray(params["hru_area"], float), index=_nid)
hru_gdf = gpd.read_file(config["model_dir"] / "GIS" / "model_layers.gpkg", layer="nhru")[["nhm_id", "geometry"]]
hru_gdf["nhm_id"] = hru_gdf["nhm_id"].astype(int)
hru_gdf = hru_gdf.set_index("nhm_id").loc[_nid].reset_index()
_hru_proj = hru_gdf.to_crs(5070)  # equal-area, meters
_cent = _hru_proj.geometry.centroid

with xr.open_dataset(config["model_dir"] / "prcp.nc") as _p:
    _pr = _p["prcp"].values
    _pt = pd.DatetimeIndex(_p["time"].values)
if _pr.shape[1] != len(_nid):
    raise ValueError(f"prcp.nc has {_pr.shape[1]} HRUs, the parameter file {len(_nid)}.")
_wy = _pt.year + (_pt.month >= 10)
_full_wy = [y for y in np.unique(_wy) if (_wy == y).sum() >= 365]
_swe = xr.open_dataset(obsdir / "SWE.nc")["ensemble_mean"].to_pandas()
_swe_wy = _swe.index.year + (_swe.index.month >= 10)

hru_char = pd.DataFrame(
    {
        "elevation": np.asarray(params["hru_elev"], float),
        "precipitation": np.stack([_pr[_wy == y].sum(axis=0) for y in _full_wy]).mean(axis=0),
        "peak_swe": _swe.groupby(_swe_wy).max().mean().reindex(_nid).fillna(0.0).to_numpy(),
        "aspect": np.asarray(params["hru_aspect"], float),
        "x_km": _cent.x.to_numpy() / 1000.0,
        "y_km": _cent.y.to_numpy() / 1000.0,
    },
    index=_nid,
)
hru_cats = {"land_cover": rbl.class_fractions(pd.Series(np.asarray(params["cov_type"]).astype(int), index=_nid))}

_geo_path = local_dir / "sgmc_geology.gpkg"
_donor_weights = dict(DONOR_WEIGHTS)
try:
    if REFRESH_GEOLOGY or not _geo_path.exists():
        sgmc_gdf, _, _ = make_geo_map(hru_gdf.to_crs(4326))
        sgmc_gdf.to_file(_geo_path)
    else:
        sgmc_gdf = gpd.read_file(_geo_path)
    _geo_proj = sgmc_gdf.to_crs(5070)
    for _term, _field in GEOLOGY_FIELDS.items():
        hru_cats[_term] = rbl.overlay_class_fractions(_hru_proj, _geo_proj, _field).set_axis(_nid)
    _no_geo = int((hru_cats["geology_1"].sum(axis=1) == 0).sum()) if "geology_1" in hru_cats else 0
    con.print(f"SGMC geology: {len(sgmc_gdf)} polygons; {_no_geo} HRU(s) with no geology polygon.")
except Exception as e:  # network or service failure: carry on without geology
    con.print(f"[yellow]SGMC geology not available ({type(e).__name__}: {e}); geology terms dropped.[/yellow]")
    for _term in GEOLOGY_FIELDS:
        _donor_weights[_term] = 0.0
hru_char.round(2).describe()

# %% [markdown]
# ### Choose donors and build the per-HRU factors
# Each HRU in a usable incremental basin uses that basin's factors. Each other
# HRU uses its donor's. The table lists every ungaged HRU with its donor, the
# runner-up, and each similarity term for the chosen donor (0 = identical).

# %%
if not local_usable:
    raise ValueError(
        "No usable incremental basin. Use CORRECTION_METHOD = 'basin_wide'."
    )
_members = {g: sorted(local_basins.at[g, "incremental"]) for g in local_usable}
basin_char, basin_cats = rbl.basin_characteristics(
    hru_char, hru_cats, _members, hru_area_s
)
donor_terms = rbl.dissimilarity_terms(
    hru_char, hru_cats, basin_char, basin_cats, rbl.similarity_scales(hru_char)
)
donor_dissim = rbl.combined_dissimilarity(donor_terms, _donor_weights)
_gaged = set().union(*(set(v) for v in _members.values()))
_ungaged = [h for h in _nid if h not in _gaged]
donors = (
    rbl.choose_donors(donor_dissim, _ungaged, local_usable, donor_terms)
    if _ungaged
    else pd.DataFrame(columns=["donor"])
)
hru_factors = rbl.hru_factor_table(_nid, local_basins, local_fac, donors)
_area_ungaged = hru_area_s.reindex(_ungaged).sum() / hru_area_s.sum()
con.print(
    f"{len(_gaged)} HRUs use their own incremental basin; {len(_ungaged)} HRUs "
    f"({100 * _area_ungaged:.0f}% of the area) use a donor."
)
if len(donors):
    print(donors["donor"].value_counts().rename("ungaged HRUs").to_string())
donors.round(3)

# %% [markdown]
# ### Leave-one-basin-out check of the donors
# Each usable basin is treated as ungaged in turn: its HRUs get donors from the
# other basins, and the donor factors are scored on its incremental flow. This is
# the test of how well the donor method works for HRUs that really are ungaged.
# Methods: `raw` (no correction), `own` (the basin's own factors, in sample, the
# best a donor can do), `median_of_others` (the median monthly factor of the
# other basins, one value for every HRU), `donor` (each HRU's most similar other
# basin) and `nearest` (each HRU's nearest other basin). Lower `nrmse` is better.

# %%
local_loo, local_loo_summary = rbl.leave_one_basin_out(
    local_comp,
    local_runoff,
    local_basins,
    local_fac,
    donor_dissim,
    distance=donor_terms.get("distance"),
)
if local_loo.empty:
    con.print(
        "[yellow]Fewer than two usable basins: no leave-one-basin-out check.[/yellow]"
    )
else:
    print(local_loo_summary.round(3).to_string())
    print()
    print(
        local_loo.pivot(index="poi_gage_id", columns="method", values="nrmse")
        .round(2)
        .to_string()
    )

# %% [markdown]
# ### Percent bias at every gage: basin-wide against local factors
# Cumulative (whole upstream area) target against gage flow, by calendar month,
# after each correction. With local factors, gages whose incremental basins are
# all usable should be near 0 in every month.

# %%
_local_adj = local_runoff * rbl.factor_array(hru_factors, local_runoff)
_local_sum, _ = rbc.hru_sum_by_gage(
    _local_adj, gages_with_obs, params, MIN_HRU_COVERAGE
)
_comp_local = rbc.build_comparison(gage_monthly, _local_sum, 1.0)
pbias_local = rbc.monthly_pbias_after(_comp_local, 1.0)
pbias_basin_wide = rbc.monthly_pbias_after(comp_raw, tab["factor_monthly"])
for _name, _pb in (("basin-wide", pbias_basin_wide), ("local", pbias_local)):
    _pb = _pb.copy()
    _pb.columns = rbc.MONTH_LABELS
    print(f"\nPercent bias after the {_name} factors:")
    print(_pb.round(0).to_string())

# %% [markdown]
# ### Map of where each HRU's factors come from
# Saved as `runoff_bias_check/local_factor_map.html`. Colour = the gage whose
# factors the HRU uses; the tooltip shows whether it is gaged or a donor HRU.

# %%
import folium
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

_map_gdf = hru_gdf.to_crs(4326).merge(
    hru_factors[["source", "factor_gage", "annual_factor", 7]].rename(
        columns={7: "july_factor"}
    ),
    left_on="nhm_id",
    right_index=True,
)
_map_gdf["donor_score"] = (
    _map_gdf["nhm_id"].map(donors["score"]) if len(donors) else np.nan
)
_gcols = {
    g: mcolors.to_hex(plt.get_cmap("tab20")(i % 20))
    for i, g in enumerate(sorted(_map_gdf["factor_gage"].unique()))
}
_b = _map_gdf.total_bounds
_fmap = folium.Map(
    location=[(_b[1] + _b[3]) / 2, (_b[0] + _b[2]) / 2],
    zoom_start=10,
    tiles="OpenStreetMap",
)
folium.GeoJson(
    _map_gdf[
        [
            "nhm_id",
            "source",
            "factor_gage",
            "annual_factor",
            "july_factor",
            "donor_score",
            "geometry",
        ]
    ]
    .round(3)
    .to_json(),
    style_function=lambda f: {
        "fillColor": _gcols[f["properties"]["factor_gage"]],
        "color": "black" if f["properties"]["source"] == "gaged" else "white",
        "weight": 1.5 if f["properties"]["source"] == "gaged" else 0.5,
        "fillOpacity": 0.75 if f["properties"]["source"] == "gaged" else 0.45,
    },
    tooltip=folium.GeoJsonTooltip(
        fields=[
            "nhm_id",
            "source",
            "factor_gage",
            "annual_factor",
            "july_factor",
            "donor_score",
        ],
        aliases=[
            "HRU",
            "source",
            "factors from gage",
            "annual factor",
            "July factor",
            "donor score",
        ],
    ),
).add_to(_fmap)
_fmap.save(str(local_dir / "local_factor_map.html"))
print("wrote", local_dir / "local_factor_map.html")
_fmap

# %% [markdown]
# ### Apply the monthly factors to the runoff targets (optional)
# With `APPLY_BIAS_CORRECTION = True` this writes three variables into
# `hru_streamflow_monthly.nc`, next to the originals:
#
# | New variable | Computed from |
# |---|---|
# | `adj_mean` | `ensemble_mean` x factor |
# | `adj_lower` | `lower_bound` x factor |
# | `adj_upper` | `upper_bound` x factor |
#
# With `CORRECTION_METHOD = "local"` the factor is the HRU's factor for the
# calendar month, from the table written to `runoff_bias_check/local_hru_factors.csv`.
# With `"basin_wide"` it is `factor_monthly` for the calendar month, the same for
# every HRU (months without a reliable factor use the single factor). The raw variables are never
# changed, so re-running this cell does not apply the correction twice. `ensemble_std`
# is not adjusted. With the flag `False`, any existing `adj_*` variables are removed so
# `01_Prepare_observations_gfv2` cannot pick up a stale correction.
#
# After changing the flag, **re-run `01_Prepare_observations_gfv2`**.

# %%
_runoff_path = obsdir / "hru_streamflow_monthly.nc"
_adj_sources = {
    "adj_mean": "ensemble_mean",
    "adj_lower": "lower_bound",
    "adj_upper": "upper_bound",
}
# Release the file handle opened earlier so the file can be replaced on Windows.
runoff_ds.close()
with xr.open_dataset(_runoff_path) as _src:
    _out = _src.load()
_stale = [v for v in _adj_sources if v in _out]
_out = _out.drop_vars(_stale)
_changed = bool(_stale)

if APPLY_BIAS_CORRECTION:
    _stamp = pd.Timestamp.now().isoformat(timespec="seconds")
    if CORRECTION_METHOD == "local":
        _factor = rbl.factor_array(hru_factors, _out["ensemble_mean"])
        _method_attrs = {
            "bias_correction": "multiplicative, per HRU and calendar month (incremental basins, donors for ungaged HRUs)",
            "bias_factor_table": str(local_dir / "local_hru_factors.csv"),
            "bias_factor_source": (
                f"hru_runoff_bias_check local factors: {len(local_usable)} usable incremental basins "
                f"({', '.join(local_usable)}); donor weights {_donor_weights}"
            ),
        }
    elif CORRECTION_METHOD == "basin_wide":
        _months = _out["time"].dt.month.values
        _factor = xr.DataArray(
            tab["factor_monthly"].loc[_months].to_numpy(),
            coords={"time": _out["time"]},
            dims="time",
        )
        _method_attrs = {
            "bias_correction": "multiplicative, by calendar month",
            "bias_factors_jan_to_dec": tab["factor_monthly"]
            .loc[range(1, 13)]
            .to_numpy(dtype=float),
            "bias_factor_source": "hru_runoff_bias_check (calibration gages)",
        }
    else:
        raise ValueError("CORRECTION_METHOD must be 'local' or 'basin_wide'.")
    for _new, _old in _adj_sources.items():
        if _old not in _out:
            con.print(
                f"[yellow]{_old} is not in the file; {_new} was not written.[/yellow]"
            )
            continue
        _out[_new] = (_out[_old] * _factor).astype(_out[_old].dtype)
        _out[_new].attrs = {
            **_out[_old].attrs,
            "long_name": f"{_old} multiplied by the runoff bias factor ({CORRECTION_METHOD})",
            **_method_attrs,
            "bias_factor_period": f"{COMPARISON_PERIOD}: {period_note}",
            "bias_factor_members": ",".join(runoff_choice.members),
            "bias_factor_created": _stamp,
        }
    _changed = True
    con.print(f"Wrote {[v for v in _adj_sources if v in _out]} to {_runoff_path.name}.")
else:
    con.print(
        "APPLY_BIAS_CORRECTION is False. "
        + (
            f"Removed {_stale} from {_runoff_path.name}."
            if _stale
            else "No change to the runoff file."
        )
    )

if _changed:
    _tmp = _runoff_path.with_name(_runoff_path.name + ".tmp")
    _out.to_netcdf(_tmp)
    _out.close()
    try:
        os.replace(_tmp, _runoff_path)
    except PermissionError as e:
        _tmp.unlink(missing_ok=True)
        raise PermissionError(
            f"{_runoff_path} is open in another process (for example the kernel of "
            "01_Prepare_observations_gfv2). Close or restart that kernel and re-run this cell."
        ) from e

# %% [markdown]
# ### Read this before using the factor
# - **Few gages, not independent.** The number comes from the calibration gages only,
#   and nested gages share HRUs. The range across gages and the leave-one-out range
#   describe how much the answer moves, not a confidence interval.
# - **The gages may not represent the basin.** If the calibration gages are mostly
#   reference (unregulated) headwater gages, the factor describes those. Regulated or
#   downstream gages can behave differently. To see whether the factor carries over,
#   compare the non-calibration gages in the per-gage sections above, with
#   `RUNOFF_FACTOR` set to the suggested value.
# - **One multiplier assumes the bias is proportional and the same everywhere.** A gage
#   integrates all its HRUs, so this check cannot say which HRUs are wrong, only the
#   average. Where the per-gage factors differ widely, a single factor is a compromise.
# - **The factor closes the gap to gage flow, whatever the cause.** Gage flow can include
#   water the HRU runoff target does not represent, and diversions, storage and
#   regulation change gage flow without the target being wrong. This check cannot tell
#   a biased target from a definition difference.
# - **It reflects the compared period only** (the months with both gage and target data),
#   so wet or dry years in that period affect it. With `"full_record"` that is the whole
#   span where every member in use has data (1979-2020 for SandyRiver, 2000-2020 with
#   all three members) instead of the six calibration years, but gages differ in how
#   much of it they cover, and a gage whose record falls outside it is not used. Gage totals are over each gage's own months.
# - **Seasonal bias remains after a single factor.** See the table of left-over bias
#   above. Months marked as not consistent have no reliable seasonal factor.
# - **Applying it changes the calibration targets, not the model.** In
#   `01_Prepare_observations_gfv2` the `adj_mean` values replace `ensemble_mean` as the
#   observation values; the standard deviation written to `allobs_std.dat` is left
#   unadjusted, so the relative weights of the runoff observations change with it.
# - **Local factors depend on every gage's record being natural flow.** An incremental
#   flow is a difference of gage records, so one regulated, diverted or misplaced gage
#   distorts its own basin and the basin below it. Review the flagged basins, and check
#   the leave-one-basin-out table before relying on the donor factors.
# - **Re-run this check** after changing the calibration gage list, the gage record, or
#   the target source, since all three change the factor.

# %% [markdown]
# ## Save tables
# Written next to the observation files.

# %%
out_dir = config["model_dir"] / "pestpp_ies" / "runoff_bias_check"
out_dir.mkdir(parents=True, exist_ok=True)
comp.to_csv(out_dir / "monthly_comparison.csv", index=False)
overall.to_csv(out_dir / "overall_bias_by_gage.csv")
by_month.to_csv(out_dir / "bias_by_calendar_month.csv")
coverage.to_csv(out_dir / "gage_hru_coverage.csv", index=False)
settings.to_csv(out_dir / "settings.csv", index=False)
suggest.to_csv(out_dir / "suggested_correction_factors.csv", index_label="month")
gage_tbl.to_csv(out_dir / "calibration_gage_factors.csv", index_label="poi_gage_id")
monthly.to_csv(
    out_dir / "calibration_gage_factors_by_month.csv", index_label="poi_gage_id"
)
cal_report.to_csv(out_dir / "calibration_gage_report.csv", index=False)
excluded[excluded["poi_gage_id"].isin(_dropped)].to_csv(
    out_dir / "excluded_gages.csv", index=False
)
if not loo_gage.empty:
    loo_gage.to_csv(out_dir / "leave_one_gage_out.csv", index=False)
# Local factors
local_table.to_csv(out_dir / "local_incremental_basins.csv", index_label="poi_gage_id")
local_comp.to_csv(out_dir / "local_incremental_comparison.csv", index=False)
hru_factors.to_csv(out_dir / "local_hru_factors.csv")
donors.to_csv(out_dir / "local_donors.csv")
hru_char.to_csv(out_dir / "local_hru_characteristics.csv", index_label="nhm_id")
basin_char.to_csv(
    out_dir / "local_basin_characteristics.csv", index_label="poi_gage_id"
)
pbias_local.to_csv(out_dir / "local_pbias_by_gage_month.csv", index_label="poi_gage_id")
if not local_loo.empty:
    local_loo.to_csv(out_dir / "local_leave_one_basin_out.csv", index=False)
print("wrote tables to", out_dir)
