# %%
# %%
import os
import sys
import pathlib as pl
import warnings
import pandas as pd
import xarray as xr
import numpy as np
import shutil
import datetime

import jupyter_black

jupyter_black.load()
import io

from contextlib import redirect_stdout
import io

f = io.StringIO()
with redirect_stdout(f):
    import pywatershed as pws

from rich.console import Console
from rich import pretty

warnings.filterwarnings("ignore")
pretty.install()
con = Console()


# One template set serves every workflow, so the root cannot be hardcoded the
# way the per-workflow copies did (`resolve_repo_root() / "nhf_assist"`). The
# workflow is inferred from where this notebook runs: nhm and pest use the repo
# root, nhf uses <repo>/nhf_assist. Built on resolve_repo_root, so it honours
# PIXI_PROJECT_ROOT and works for non-editable installs too.
from assist.workspace.bridge import resolve_workflow_root

root_dir = resolve_workflow_root(cwd=os.getcwd())

from assist.workspace.bridge import resolve_project_notebook_context
from assist.workspace.service import get_active_model_root

project_context = resolve_project_notebook_context(cwd=os.getcwd(), env=os.environ)
if project_context:
    active_model_root = get_active_model_root(
        project_context["workspace_root"], project_context["project_root"].name
    )
    config_root = active_model_root / "config"
else:
    active_model_root = None
    config_root = root_dir

print(root_dir)

from assist.common.hydrofabric import (
    make_hf_map_elements,
    evaluate_and_fix_nhru_geometry,
)
from assist.common.map_template import make_hf_map, make_geo_map, make_geo_legend

from assist.common.assist_utilities import (
    load_subdomain_config,
    find_missing_gage_info,
    fetch_non_ref_npoigages_info,
    fetch_ref_npoigages_info,
)

from assist.pest.pest_utils import (
    pars_to_tpl_entries_2,
    check_par_bounds,
    write_to_json_tpl,
)

from assist.common import efc

config = load_subdomain_config(config_root)
# con.print(config)


# sys.path.insert(0, str(root_dir / "pestpp_ies_calibration" / "dependencies"))
import pyemu
import platform

if "Windows" in platform.system():
    exe_name = "pestpp-ies.exe"
else:
    exe_name = "pestpp-ies"

######################################################################################

interrupt_notebook = False
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42


# %%
if not (config["model_dir"] / "pestpp_ies").exists():
    (config["model_dir"] / "pestpp_ies").mkdir()
pestpp_model_dir = config["model_dir"] / "pestpp_ies"

if not (root_dir / "pestpp_ies_calibration").exists():
    (root_dir / "pestpp_ies_calibration").mkdir()
pestpp_dep_dir = root_dir / "data_dependencies" / "pestpp_ies_dependencies"

if not (pestpp_model_dir / "observation_data").exists():
    (pestpp_model_dir / "observation_data").mkdir()
obsdir = pestpp_model_dir / "observation_data"

if not (pestpp_model_dir / "ancillary").exists():
    (pestpp_model_dir / "ancillary").mkdir()
ancillary_dir = pestpp_model_dir / "ancillary"

if not (pestpp_model_dir / "output").exists():
    (pestpp_model_dir / "output").mkdir()
output_dir = pestpp_model_dir / "output"


if not (pestpp_model_dir / "postprocessing").exists():
    (pestpp_model_dir / "postprocessing").mkdir()

# %%
# all_models = ['01473000','05431486','09112500','14015000']# Create a list of all cutouts

# %%
# rootdir = pl.Path('../NHM_extractions/20230110_pois_haj/')# Path to location of cutouts

# %%
# cm = all_models[0] # sets cutout from list
# cm = snakemake.params['basin']
# pestdir = os.path.join(rootdir, f'{cm}')  # stes path to location of NHM output folder where output files are.

# %%
pst = pyemu.Pst(os.path.join(pestpp_model_dir, "prior_mc_loc.pst"))
num_reals = pst.pestpp_options["ies_num_reals"]


# %% [markdown]
# # Re-Weight Observations Using Phi Factors
#
# This notebook adjusts observation weights using the PEST++ "phi factor" approach,
# which assigns each observation group a target fractional contribution to the total
# objective function (phi). This replaces manual per-observation weight adjustments
# with a group-level proportional allocation that PEST++ enforces internally.
#
# **Output files:**
# - `phi_factors.csv` â€” Two-column file mapping observation group patterns to their
#   target phi fraction (must sum to 1.0).
# - `prior_mc_reweight.pst` â€” Updated control file referencing the phi factors.
# - `prior_mc_reweight_gsa.pst` â€” Variant control file configured for global
#   sensitivity analysis (Morris method).
# - `loc.mat` â€” Updated localization matrix with zero-weighted groups removed.
# - `postprocessing/reweighting_<subdomain>.pdf` â€” Pie chart comparing original vs.
#   target phi contributions.
#
# **How phi factors work in PEST++ IES:**
# Rather than specifying absolute weights, the user defines the *relative* contribution
# each observation group should have to the total objective function. PEST++ internally
# scales weights so that each group's phi contribution matches the specified fraction.
# This simplifies weight balancing across heterogeneous observation types.
#
# **Workflow steps:**
# 1. Load the localized control file (`prior_mc_loc.pst`).
# 2. Define target phi fractions for each observation group.
# 3. Visualize original vs. target phi contributions.
# 4. Write `phi_factors.csv` and update the control file.
# 5. Remove zero-weighted groups from the localization matrix.
# 6. Run `noptmax=0` verification, then set `noptmax=-1` for the full run.
# 7. (Optional) Write a GSA variant of the control file.

# %% [markdown]
# ## Targets in This Control File
# The table lists every target that has observations in `prior_mc_loc.pst`,
# with how many observations it has, how many of those carry weight, and its
# current share of phi. Every target is one observation group, including each
# event-class streamflow group (`streamflow_daily_large_ascnd`,
# `streamflow_daily_low`, `streamflow_daily_ex_low`, and so on), so each group's
# share of phi is set on its own.
#
# The event-class groups used to be pooled into `streamflow_<family>_high` and
# `streamflow_<family>_low` targets, with each pool's share split among its
# groups in proportion to their current phi. That kept the balance inside a pool
# fixed (for example `low` against `ex_low`), so it could not be changed here.
#
# Use the first column as the key in `phi_pool_targets` below. A target this
# project does not use, or one marked `usable = False` (no weighted
# observations), can be commented out of the dictionary.

# %%
def phi_pool(group_name):
    """Return the phi target a group belongs to: the group itself."""
    return group_name


_group_phi = pd.Series(pst.phi_components, dtype=float)
_pool_members = {}
for _g in pst.obs_groups:
    _pool_members.setdefault(phi_pool(_g), []).append(_g)
# A pool can only be balanced if some member has non-zero phi (zero-weighted
# groups such as streamflow_nodata cannot be scaled).
_active_pools = {
    p: [g for g in members if _group_phi.get(g, 0.0) > 0]
    for p, members in _pool_members.items()
}

_obs = pst.observation_data
_rows = []
for _p, _members in _pool_members.items():
    _in_pool = _obs["obgnme"].isin(_members)
    _rows.append(
        {
            "target": _p,
            "groups": ", ".join(_members) if len(_members) > 1 else "",
            "n_obs": int(_in_pool.sum()),
            "n_weighted": int((_in_pool & (_obs["weight"] > 0)).sum()),
            "phi": float(_group_phi.reindex(_members).fillna(0.0).sum()),
            "usable": bool(_active_pools[_p]),
        }
    )
target_table = pd.DataFrame(_rows).set_index("target")
target_table["phi_share"] = target_table["phi"] / target_table["phi"].sum()
print(
    target_table.sort_values("phi_share", ascending=False).to_string(
        float_format=lambda v: f"{v:.4g}"
    )
)
_unusable = [p for p, ok in target_table["usable"].items() if not ok]
if _unusable:
    print(f"\nNo weighted observations (leave out of phi_pool_targets): {_unusable}")

# %% [markdown]
# ## Define Target Phi Fractions
# Each key is a target name from the table above. The values are the target
# fractional contribution of that target to the total objective function. Comment
# out the targets you are not using. The remaining values are rescaled to sum to
# 1.0, so you can enter them as they stand or as relative weights.

# %%
phi_pool_targets = {
    "actet_mon": 0.12,
    "recharge_ann": 0.06,
    "runoff_mon": 0.12,
    "swe_monthly": 0.12,
    "soil_moist_ann": 0.06,
    "soil_moist_mon": 0.06,
    "streamflow_mon": 0.12,
    "streamflow_mean_mon": 0.001,
    # Event-class streamflow groups, one target each. The daily values below
    # reproduce the split of the former pooled targets in the SandyRiver run of
    # 2026-12-19 (0.065 for all high-flow groups, 0.115 for `low` + `ex_low`,
    # divided among the groups by their phi at the time). Change them to give a
    # group more or less weight. The large and small groups have few
    # observations, which is why their shares are small.
    "streamflow_daily_large_ascnd": 0.001,
    "streamflow_daily_large_dscnd": 0.001,
    "streamflow_daily_small_ascnd": 0.001,
    "streamflow_daily_small_dscnd": 0.001,
    "streamflow_daily_pulse_ascnd": 0.057,
    "streamflow_daily_pulse_dscnd": 0.057,
    "streamflow_daily_low": 0.20,
    "streamflow_daily_ex_low": 0.001,
    # 5-day groups, when the 5-day family is in use (set their values first):
    # "streamflow_5day_large_ascnd": ...,
    # "streamflow_5day_large_dscnd": ...,
    # "streamflow_5day_small_ascnd": ...,
    # "streamflow_5day_small_dscnd": ...,
    # "streamflow_5day_pulse_ascnd": ...,
    # "streamflow_5day_pulse_dscnd": ...,
    # "streamflow_5day_low": ...,
    # "streamflow_5day_ex_low": ...,
}

# %% [markdown]
# ### Write the targets by full observation-group name
# PEST++ matches each key in `phi_factors.csv` as a substring of the group names
# and applies the target to the matched groups together. Bare keys such as
# `scnd` or `_low` would match the 5-day and daily groups alike, so every group
# is listed by its full name. Each target is one group, so each group gets its
# own value from `phi_pool_targets`. The `phi_pool` helper and the
# `_active_pools` lookup come from the table cell above.
# %%
_uncovered = [p for p, m in _active_pools.items() if m and p not in phi_pool_targets]
if _uncovered:
    print(
        f"[NOTE]: weighted targets with no entry in phi_pool_targets: {_uncovered}. "
        "phi_factors.csv will not balance them. Add them to the dictionary or "
        "zero their weights if that is not intended."
    )
# A key whose target has no weighted observations in this control file (for
# example the daily groups when daily streamflow is switched off) is dropped.
_missing = [p for p in phi_pool_targets if not _active_pools.get(p)]
if _missing:
    print(
        f"[WARNING]: no weighted observations for target(s) {_missing}; their "
        "share is dropped and the remaining targets are rescaled to sum to 1."
    )
_kept_targets = {p: v for p, v in phi_pool_targets.items() if p not in _missing}
_kept_total = sum(_kept_targets.values())
phi_new_comps = {}
for _p, _target in _kept_targets.items():
    _target = _target / _kept_total
    _members = _active_pools[_p]
    _pool_phi = _group_phi[_members].sum()
    for _g in _members:
        phi_new_comps[_g] = _target * _group_phi[_g] / _pool_phi
# %%
# Pie-chart view: one slice per target.
phi_new_comps_plot = {p: v / _kept_total for p, v in _kept_targets.items()}


# %%
fig, ax = plt.subplot_mosaic(
    """
                            aaa.bbb
                            aaa.bbb
                            aaa.bbb
                            """,
    figsize=(8, 6),
)
# Keep each category the same color across both pie charts. Both charts are
# keyed by observation group. A single color map, built from the union of both
# charts' categories, is indexed per chart in its own key order.


def _pie_cat(key):
    return phi_pool(key)


_all_pie_cats = list(
    dict.fromkeys(
        [_pie_cat(k) for k in pst.phi_components.keys()]
        + [_pie_cat(k) for k in phi_new_comps_plot.keys()]
    )
)
_pie_cmap = plt.get_cmap("tab20")
_pie_colors = {cat: _pie_cmap(i % _pie_cmap.N) for i, cat in enumerate(_all_pie_cats)}

ax["a"].pie(
    pst.phi_components.values(),
    labels=[i.replace("_", "\n") for i in pst.phi_components.keys()],
    colors=[_pie_colors[_pie_cat(k)] for k in pst.phi_components.keys()],
    startangle=180,
    textprops={"fontsize": 12},
)
ax["b"].pie(
    phi_new_comps_plot.values(),
    labels=[i.replace("_", "\n") for i in phi_new_comps_plot.keys()],
    colors=[_pie_colors[_pie_cat(k)] for k in phi_new_comps_plot.keys()],
    textprops={"fontsize": 12},
)
plt.savefig(pestpp_model_dir / f'postprocessing/reweighting_{config["subdomain"]}.pdf')

# %% [markdown]
# ### Re-weighted phi contributions as an interactive figure
# The right-hand pie above (the target phi fractions), saved as an HTML file in
# `pestpp_ies/` (`reweighting_target_phi_<subdomain>.html`), with the same
# colors and each slice labelled with its group and share of the total phi.

# %%
import plotly.graph_objects as go
from matplotlib.colors import to_hex

_pie_html = pestpp_model_dir / f'reweighting_target_phi_{config["subdomain"]}.html'
_pie_fig = go.Figure(
    go.Pie(
        labels=list(phi_new_comps_plot.keys()),
        values=list(phi_new_comps_plot.values()),
        marker=dict(
            colors=[to_hex(_pie_colors[k]) for k in phi_new_comps_plot.keys()],
            line=dict(color="white", width=1),
        ),
        textinfo="label+percent",
        texttemplate="%{label}<br>%{percent:.0%}",
        hovertemplate="%{label}<br>target share of phi: %{value:.2f} (%{percent:.1%})<extra></extra>",
        sort=False,
        direction="clockwise",
        rotation=90,
    )
)
_pie_fig.update_layout(
    title=f'Target phi contributions after re-weighting, {config["subdomain"]}',
    width=900,
    height=800,
    template="plotly_white",
    legend=dict(title="observation group"),
)
_pie_fig.write_html(str(_pie_html), include_plotlyjs="cdn")
print(f"wrote {_pie_html}")
_pie_fig.show()

# %%
# #build phi factor df
# real_names = [str(i) for i in np.arange(0,num_reals)]
# real_names.append('base')
# # obs = pyemu.ObservationEnsemble.from_csv(pst=pst,filename=os.path.join(pestdir, 'prior_mc.0.obs.csv'))
# phi_fac = pd.DataFrame()
# for cid in real_names:
#     phi_fac[cid]=phi_new_comps

# np.sum(phi_fac.iloc[:,0])
# assert (1- np.sum(phi_fac.iloc[:,0]))<0.001
# # phi_fac=phi_fac.transpose()

# #save to csv
# phi_fac.to_csv(os.path.join(pestdir,'phi_factors.csv'))

# build phi factor df
phi_fac = pd.DataFrame(phi_new_comps.items())
assert (1 - np.sum(phi_fac[1])) < 0.001  # make sure they sum to 1

# save to csv
phi_fac.to_csv(
    os.path.join(pestpp_model_dir, "phi_factors.csv"), index=None, header=None
)

# %%

# %%
phi_fac

# %%
# Write a new version of the PEST++ control file (.pst)
pst.pestpp_options["ies_phi_factor_file"] = "phi_factors.csv"
pst.pestpp_options["ies_phi_factors_by_real"] = False
pst.control_data.noptmax = 0
pst.write(os.path.join(pestpp_model_dir, "prior_mc_reweight.pst"), version=2)

# %% [markdown]
# ## Update Localization Matrix
# Remove observation groups that have only zero-weighted observations (e.g.,
# `streamflow_nodata`) from the localization matrix to avoid unnecessary
# computation.

# %%
# read in the localization matrix from the run directory
locmat = pyemu.Matrix.from_ascii(str(pestpp_model_dir / "loc.mat")).to_dataframe()

# %%
# find zero-weighted groups (just streamflow no data)
zero_grps = ["streamflow_nodata"]
zero_grps

# %%
# confirm that we can select only the rows that are not in the zero-weighted groups lines
locmat.loc[~locmat.index.isin(zero_grps)]

# %%
# write out the new matrix in PEST style
pyemu.Matrix.from_dataframe(locmat.loc[~locmat.index.isin(zero_grps)]).to_ascii(
    str(pestpp_model_dir / "loc.mat")
)

# %%
pyemu.os_utils.run("pestpp-ies prior_mc_reweight.pst", cwd=pestpp_model_dir)

# %%
pst.control_data.noptmax = -1
pst.write(os.path.join(pestpp_model_dir, "prior_mc_reweight.pst"), version=2)

# %% [markdown]
# ## Write GSA Control File (Optional)
# Create a variant of the control file configured for Morris-method global
# sensitivity analysis. This can be run independently to identify the most
# influential parameters before committing to a full IES run.

# %%
pst.pestpp_options["gsa_morris_r"] = 18
pst.pestpp_options["gsa_morris_p"] = 4
pst.pestpp_options["tie_by_group"] = True
pst.write(os.path.join(pestpp_model_dir, "prior_mc_reweight_gsa.pst"), version=2)

# quick remap of dependent files
# Eddie and Matt think this was so Mike didn't have to move new files up to S3 for a sensativity analysis.
# Prob be deleted, not used, etc.
#
# ingsa = open(os.path.join(pestpp_model_dir, 'prior_mc_reweight_gsa.pst'), "r").readlines()
# with open(os.path.join(pestpp_model_dir, 'prior_mc_reweight_gsa.pst'), "w") as ofp:
#     [ofp.write(line.strip().replace("prior_mc_reweight_gsa", "prior_mc_reweight")+"\n") for line in ingsa]
#     print(f'rewrote({os.path.join(pestpp_model_dir, "prior_mc_reweight_gsa.pst")})')

# %%
obs = pst.observation_data

# %%
phi_group_file = pestpp_model_dir / "prior_mc_reweight.phi.group.csv"
phi_group = pd.read_csv(phi_group_file)

# The file is appended to across runs; take the most recent `base` realization
# row (falling back to the last row if no `base` realization is present).
base_rows = phi_group[phi_group["obs_realization"] == "base"]
last_row = (base_rows if not base_rows.empty else phi_group).iloc[-1]

# Group columns are everything after the run-bookkeeping columns.
meta_cols = ["iteration", "total_runs", "obs_realization", "par_realization"]
group_cols = [c for c in phi_group.columns if c not in meta_cols]

achieved_phi = last_row[group_cols].astype(float)
total_phi = achieved_phi.sum()

# phi.group.csv has one column per observation group, and each target is one
# group, so the achieved and target fractions compare directly.
target_frac = {p: v / _kept_total for p, v in _kept_targets.items()}
achieved_by_pool = achieved_phi.groupby(achieved_phi.index.map(phi_pool)).sum()
phi_balance = pd.DataFrame(
    {
        "phi": achieved_by_pool,
        "achieved_frac": achieved_by_pool / total_phi if total_phi > 0 else 0.0,
    }
)
phi_balance["target_frac"] = phi_balance.index.map(target_frac)
phi_balance = phi_balance.sort_values("achieved_frac", ascending=False)

print(
    f"Achieved per-group phi balance for the 'base' realization "
    f"(total phi = {total_phi:.4g}):\n"
)
print(phi_balance.to_string())
print(
    "\nachieved_frac is each group's share of the total composite phi that "
    "PEST++-IES actually produced; target_frac is the requested share from "
    "phi_new_comps (NaN = group not assigned a target). These reflect the "
    "reweighting strategy; the raw obs weights do not."
)

# %%
