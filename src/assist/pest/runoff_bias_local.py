"""Local (per-gage, incremental-area) bias factors for the HRU monthly runoff targets.

The basin-wide correction in :mod:`assist.pest.runoff_bias_check` fits one factor
per calendar month across all calibration gages and applies it to every HRU. That
fixes the basin's monthly volume but not differences between sub-basins. At the
small Bull Run gages, for example, the summer targets were 2-6 times the gage flow
after the basin-wide correction.

This module fits factors locally instead:

1. **Incremental basins.** Each gage with a usable record gets the HRUs upstream
   of it *minus* the HRUs upstream of any other usable gage above it. Its
   incremental flow is its own flow minus the flow of the gages immediately
   upstream. So every HRU belongs to at most one incremental basin, and each
   factor describes local conditions. Incremental flows are differences of
   gage records and can be noisy, or even negative in a month.
2. **Factors per incremental basin.** For each calendar month, total incremental
   gage flow divided by total incremental HRU target (a ratio of sums) over the
   months where every gage involved has data. A calendar month with too few
   years, or a non-positive total, uses the basin's annual factor. A basin with
   too few months or a non-positive annual factor is not usable, and its HRUs
   are treated as ungaged. No cap is applied.
3. **Donors for ungaged HRUs.** An HRU outside every usable incremental basin
   takes the factors of the most similar usable basin. Similarity combines mean
   elevation, mean annual precipitation, mean annual peak SWE, land cover
   (``cov_type``), aspect, distance, and first- and second-order geology (SGMC),
   each scaled to roughly 0-1 and combined as a weighted mean.

All factors multiply the raw HRU target: ``adjusted = target * factor[HRU, month]``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from assist.pest.runoff_bias_check import contributing_nhm_ids

MONTHS = list(range(1, 13))

# Similarity terms and their default weights. A weight of 0 drops the term.
DEFAULT_DONOR_WEIGHTS = {
    "elevation": 1.0,
    "precipitation": 1.0,
    "peak_swe": 1.0,
    "land_cover": 1.0,
    "aspect": 1.0,
    "distance": 1.0,
    "geology_1": 1.0,
    "geology_2": 1.0,
}
NUMERIC_TERMS = ("elevation", "precipitation", "peak_swe")
CATEGORICAL_TERMS = ("land_cover", "geology_1", "geology_2")


# ---------------------------------------------------------------------------
# Incremental basins
# ---------------------------------------------------------------------------

def gage_hru_sets(gages, params) -> tuple[dict, list]:
    """``({gage: set of contributing nhm_ids}, [gages not in the parameter file])``."""
    sets, missing = {}, []
    for g in gages:
        g = str(g).strip()
        try:
            ids, _ = contributing_nhm_ids(g, params)
        except KeyError:
            missing.append(g)
            continue
        if ids:
            sets[g] = set(int(i) for i in ids)
    return sets, missing


def incremental_basins(hru_sets: dict, priority: dict | None = None) -> pd.DataFrame:
    """One row per gage: its incremental HRUs and the gages immediately upstream.

    ``hru_sets`` maps gage id to its full set of contributing HRUs. A gage B is
    upstream of A when B's set is a proper subset of A's. The gages *immediately*
    upstream of A are those not inside another upstream gage of A; A's incremental
    flow subtracts only those. Two gages with the same HRU set (same segment) keep
    the one with the higher ``priority`` (for example its number of months); the
    other is reported as a duplicate and left out.

    Columns: ``poi_gage_id``, ``n_hru``, ``n_incremental``, ``upstream`` (list),
    ``incremental`` (frozenset of nhm_ids), ``status``.
    """
    priority = priority or {}
    gages = sorted(hru_sets, key=lambda g: (-priority.get(g, 0), g))
    keep, rows = [], []
    for g in gages:
        dup = next((k for k in keep if hru_sets[k] == hru_sets[g]), None)
        if dup is not None:
            rows.append(dict(poi_gage_id=g, n_hru=len(hru_sets[g]), n_incremental=0,
                             upstream=[], incremental=frozenset(),
                             status=f"left out: same HRUs as {dup}"))
        else:
            keep.append(g)
    for a in keep:
        sa = hru_sets[a]
        up = [b for b in keep if b != a and hru_sets[b] < sa]
        immediate = sorted(b for b in up if not any(c != b and hru_sets[b] < hru_sets[c] for c in up))
        inc = sa - set().union(*(hru_sets[b] for b in up)) if up else set(sa)
        rows.append(dict(poi_gage_id=a, n_hru=len(sa), n_incremental=len(inc),
                         upstream=immediate, incremental=frozenset(inc),
                         status="ok" if inc else "no incremental HRUs"))
    return pd.DataFrame(rows).set_index("poi_gage_id").sort_values("n_hru")


def incremental_comparison(gage_monthly: pd.DataFrame, runoff, basins: pd.DataFrame) -> pd.DataFrame:
    """Long table of incremental flow against the incremental HRU target sum.

    ``gage_monthly`` is time x gage (cfs, month start, NaN for months with too few
    days). ``runoff`` is a DataArray (time, hru_id) of raw HRU targets in cfs.
    A month is kept only when the gage, every immediately-upstream gage and every
    incremental HRU target have a value.

    Columns: ``time``, ``poi_gage_id``, ``gage_obs`` (incremental flow),
    ``hru_sum`` (incremental target), ``gage_total``, ``upstream_total``, ``diff``.
    """
    t = pd.DatetimeIndex(runoff["time"].values).to_period("M").to_timestamp()
    have = set(int(h) for h in runoff["hru_id"].values)
    frames = []
    for g, b in basins.iterrows():
        if b["status"] != "ok" or g not in gage_monthly.columns:
            continue
        ids = sorted(h for h in b["incremental"] if h in have)
        if len(ids) != len(b["incremental"]):
            continue
        tgt = pd.Series(runoff.sel(hru_id=ids).sum("hru_id", skipna=False).values, index=t)
        ups = [u for u in b["upstream"] if u in gage_monthly.columns]
        if len(ups) != len(b["upstream"]):
            continue
        up_total = gage_monthly[ups].sum(axis=1, min_count=len(ups)) if ups else pd.Series(0.0, index=gage_monthly.index)
        d = pd.DataFrame({"gage_total": gage_monthly[g], "upstream_total": up_total})
        d["gage_obs"] = d["gage_total"] - d["upstream_total"]
        d = d.join(tgt.rename("hru_sum"), how="inner").dropna()
        if d.empty:
            continue
        d["diff"] = d["hru_sum"] - d["gage_obs"]
        d["poi_gage_id"] = g
        d.index.name = "time"
        frames.append(d.reset_index())
    cols = ["time", "poi_gage_id", "gage_obs", "hru_sum", "gage_total", "upstream_total", "diff"]
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)[cols]


def local_factors(comp: pd.DataFrame, min_months: int = 12, min_years_per_month: int = 3) -> pd.DataFrame:
    """Factors per incremental basin: annual, and one per calendar month.

    Ratio of sums (total incremental flow / total incremental target). A calendar
    month gets its own factor when it has at least ``min_years_per_month`` years
    and positive totals on both sides; otherwise it uses the annual factor
    (``source_<m>`` = ``"annual"``). A basin is ``usable`` when it has at least
    ``min_months`` compared months and a positive annual factor.

    Index: gage. Columns: ``n_months``, ``annual_factor``, ``1`` ... ``12`` (the
    factors applied), ``source_1`` ... ``source_12``, ``usable``, ``status``.
    """
    rows = {}
    for g, d in comp.groupby("poi_gage_id"):
        n = len(d)
        obs, tgt = d["gage_obs"].sum(), d["hru_sum"].sum()
        annual = obs / tgt if tgt > 0 else np.nan
        usable = bool(n >= min_months and np.isfinite(annual) and annual > 0)
        if n < min_months:
            status = f"not usable: {n} compared months < {min_months}"
        elif not (np.isfinite(annual) and annual > 0):
            status = f"not usable: incremental flow total {obs:.3g} cfs or target total {tgt:.3g} not positive"
        else:
            status = "usable"
        r = {"n_months": n, "annual_factor": annual, "usable": usable, "status": status}
        dm = d.groupby(d["time"].dt.month)
        for m in MONTHS:
            if m in dm.groups:
                x = dm.get_group(m)
                o, h = x["gage_obs"].sum(), x["hru_sum"].sum()
                ok = len(x) >= min_years_per_month and o > 0 and h > 0
            else:
                ok = False
            r[m] = (o / h) if ok else annual
            r[f"source_{m}"] = "month" if ok else "annual"
            r[f"n_years_{m}"] = int(len(dm.get_group(m))) if m in dm.groups else 0
        rows[g] = r
    cols = (["n_months", "annual_factor"] + MONTHS + [f"source_{m}" for m in MONTHS]
            + [f"n_years_{m}" for m in MONTHS] + ["usable", "status"])
    out = pd.DataFrame.from_dict(rows, orient="index")
    return out.reindex(columns=cols) if len(out) else pd.DataFrame(columns=cols)


# ---------------------------------------------------------------------------
# HRU and basin characteristics
# ---------------------------------------------------------------------------

def class_fractions(labels: pd.Series) -> pd.DataFrame:
    """One-hot class fractions (rows sum to 1) from one label per HRU."""
    return pd.get_dummies(labels.astype(str)).astype(float)


def overlay_class_fractions(hru_gdf, poly_gdf, field: str, id_col: str = "nhm_id") -> pd.DataFrame:
    """Area fraction of each ``field`` class within each HRU polygon.

    Both GeoDataFrames must be in the same projected CRS. HRUs with no overlap
    get an all-zero row. Rows sum to 1 over the covered part of each HRU (water
    and other removed polygons do not count).
    """
    import geopandas as gpd

    inter = gpd.overlay(hru_gdf[[id_col, "geometry"]], poly_gdf[[field, "geometry"]], how="intersection",
                        keep_geom_type=True)
    inter["a"] = inter.geometry.area
    tab = inter.pivot_table(index=id_col, columns=field, values="a", aggfunc="sum", fill_value=0.0)
    tab = tab.div(tab.sum(axis=1), axis=0)
    return tab.reindex(hru_gdf[id_col].astype(int).values).fillna(0.0)


def basin_characteristics(num: pd.DataFrame, cats: dict, members: dict, area: pd.Series) -> tuple:
    """Area-weighted characteristics of each incremental basin.

    ``num`` (index nhm_id) has ``elevation``, ``precipitation``, ``peak_swe``,
    ``aspect`` (degrees), ``x_km`` and ``y_km``. ``cats`` maps a term name to an
    HRU x class fraction table. ``members`` maps gage id to its incremental HRUs.
    Aspect is a circular (vector) mean. Returns ``(basin_num, basin_cats)``.
    """
    rows, bcats = {}, {k: {} for k in cats}
    for g, ids in members.items():
        ids = [i for i in ids if i in num.index]
        w = area.reindex(ids).to_numpy(float)
        w = w / w.sum()
        x = num.loc[ids]
        r = {c: float(np.dot(w, x[c])) for c in ("elevation", "precipitation", "peak_swe", "x_km", "y_km") if c in x}
        if "aspect" in x:
            a = np.deg2rad(x["aspect"].to_numpy(float))
            r["aspect"] = float(np.rad2deg(np.arctan2(np.dot(w, np.sin(a)), np.dot(w, np.cos(a)))) % 360)
        rows[g] = r
        for k, tab in cats.items():
            bcats[k][g] = pd.Series(w, index=ids) @ tab.reindex(ids).fillna(0.0)
    return pd.DataFrame.from_dict(rows, orient="index"), {k: pd.DataFrame(v).T.fillna(0.0) for k, v in bcats.items()}


def similarity_scales(num: pd.DataFrame) -> dict:
    """Scale for each numeric term (5th-95th percentile range across HRUs) and for distance."""
    s = {}
    for c in NUMERIC_TERMS:
        if c in num:
            v = num[c].to_numpy(float)
            rng = np.nanpercentile(v, 95) - np.nanpercentile(v, 5)
            s[c] = float(rng) if rng > 0 else (float(np.nanstd(v)) or 1.0)
    if {"x_km", "y_km"} <= set(num.columns):
        xy = num[["x_km", "y_km"]].to_numpy(float)
        d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        s["distance"] = float(d.max()) if d.max() > 0 else 1.0
    return s


def dissimilarity_terms(num: pd.DataFrame, cats: dict, bnum: pd.DataFrame, bcats: dict, scales: dict) -> dict:
    """``{term: DataFrame HRU x basin}`` of dissimilarities, each roughly 0-1.

    Numeric: absolute difference / the term's scale. Aspect: angular difference
    / 180. Distance: HRU centroid to basin centroid / the domain's largest
    HRU-to-HRU distance. Categorical: 1 - sum(min(p, q)) (0 = same mix, 1 = no
    class in common).
    """
    out = {}
    for c in NUMERIC_TERMS:
        if c in num and c in bnum and c in scales:
            out[c] = pd.DataFrame(np.abs(num[c].to_numpy()[:, None] - bnum[c].to_numpy()[None, :]) / scales[c],
                                  index=num.index, columns=bnum.index)
    if "aspect" in num and "aspect" in bnum:
        d = np.abs(num["aspect"].to_numpy()[:, None] - bnum["aspect"].to_numpy()[None, :]) % 360
        out["aspect"] = pd.DataFrame(np.minimum(d, 360 - d) / 180.0, index=num.index, columns=bnum.index)
    if {"x_km", "y_km"} <= set(num.columns) and "distance" in scales:
        dx = num["x_km"].to_numpy()[:, None] - bnum["x_km"].to_numpy()[None, :]
        dy = num["y_km"].to_numpy()[:, None] - bnum["y_km"].to_numpy()[None, :]
        out["distance"] = pd.DataFrame(np.sqrt(dx ** 2 + dy ** 2) / scales["distance"], index=num.index, columns=bnum.index)
    for k, tab in cats.items():
        if k not in bcats:
            continue
        cols = sorted(set(tab.columns) | set(bcats[k].columns), key=str)
        p = tab.reindex(index=num.index, columns=cols).fillna(0.0).to_numpy()
        q = bcats[k].reindex(index=bnum.index, columns=cols).fillna(0.0).to_numpy()
        overlap = np.minimum(p[:, None, :], q[None, :, :]).sum(-1)
        out[k] = pd.DataFrame(1.0 - overlap, index=num.index, columns=bnum.index)
    return out


def combined_dissimilarity(terms: dict, weights: dict | None = None) -> pd.DataFrame:
    """Weighted mean of the dissimilarity terms (HRU x basin). Terms missing from ``terms`` are skipped."""
    weights = {**DEFAULT_DONOR_WEIGHTS, **(weights or {})}
    use = {k: w for k, w in weights.items() if w > 0 and k in terms}
    if not use:
        raise ValueError("no similarity term with a positive weight is available")
    total = sum(use.values())
    return sum(terms[k] * (w / total) for k, w in use.items())


def choose_donors(dissim: pd.DataFrame, hrus, candidates, terms: dict | None = None) -> pd.DataFrame:
    """Most similar candidate basin for each HRU in ``hrus``.

    Columns: ``donor``, ``score`` (combined dissimilarity), ``runner_up``,
    ``runner_up_score`` and, when ``terms`` is given, ``<term>`` for the chosen donor.
    """
    candidates = [c for c in candidates if c in dissim.columns]
    if not candidates:
        raise ValueError("no usable incremental basin to take factors from")
    sub = dissim.loc[list(hrus), candidates]
    order = np.argsort(sub.to_numpy(), axis=1)
    rows = []
    for i, h in enumerate(sub.index):
        best = sub.columns[order[i, 0]]
        r = {"nhm_id": h, "donor": best, "score": float(sub.iat[i, order[i, 0]])}
        if len(candidates) > 1:
            r["runner_up"] = sub.columns[order[i, 1]]
            r["runner_up_score"] = float(sub.iat[i, order[i, 1]])
        for k, t in (terms or {}).items():
            r[k] = float(t.at[h, best])
        rows.append(r)
    return pd.DataFrame(rows).set_index("nhm_id")


# ---------------------------------------------------------------------------
# Per-HRU factors and their application
# ---------------------------------------------------------------------------

def hru_factor_table(all_hrus, basins: pd.DataFrame, factors: pd.DataFrame, donors: pd.DataFrame) -> pd.DataFrame:
    """One row per HRU: the 12 monthly factors and where they came from.

    HRUs in a usable incremental basin use that basin (``source`` = ``"gaged"``);
    the others use their donor (``source`` = ``"donor"``).
    """
    usable = factors.index[factors["usable"]]
    home = {}
    for g in usable:
        for h in basins.at[g, "incremental"]:
            home[int(h)] = g
    rows = []
    for h in [int(x) for x in all_hrus]:
        if h in home:
            g, src = home[h], "gaged"
        elif h in donors.index:
            g, src = donors.at[h, "donor"], "donor"
        else:
            raise KeyError(f"HRU {h} has neither a usable basin nor a donor")
        r = {"nhm_id": h, "source": src, "factor_gage": g, "annual_factor": factors.at[g, "annual_factor"]}
        r.update({m: float(factors.at[g, m]) for m in MONTHS})
        rows.append(r)
    return pd.DataFrame(rows).set_index("nhm_id")


def factor_array(hru_factors: pd.DataFrame, da):
    """DataArray (time, hru_id) of factors matching ``da``, from the per-HRU monthly table."""
    import xarray as xr

    ids = [int(h) for h in da["hru_id"].values]
    months = pd.DatetimeIndex(da["time"].values).month
    f = hru_factors.loc[ids, MONTHS].to_numpy(float)  # hru x 12
    vals = f[:, months - 1].T                        # time x hru
    return xr.DataArray(vals, coords={"time": da["time"], "hru_id": da["hru_id"]}, dims=("time", "hru_id"))


# ---------------------------------------------------------------------------
# Leave-one-basin-out check of the donor method
# ---------------------------------------------------------------------------

def _score(obs: pd.Series, adj: pd.Series) -> tuple[float, float]:
    pbias = 100.0 * (adj - obs).sum() / obs.sum() if obs.sum() else np.nan
    nrmse = float(np.sqrt(((adj - obs) ** 2).mean()) / obs.mean()) if obs.mean() else np.nan
    return float(pbias), nrmse


def leave_one_basin_out(comp: pd.DataFrame, runoff, basins: pd.DataFrame, factors: pd.DataFrame,
                        dissim: pd.DataFrame, distance: pd.DataFrame | None = None) -> tuple:
    """Treat each usable basin as ungaged in turn and score donor factors on it.

    Methods: ``raw`` (no correction), ``own`` (the basin's own factors, in-sample),
    ``median_of_others`` (median monthly factor of the other usable basins, one
    value for every HRU), ``donor`` (each HRU's most similar other basin) and,
    when ``distance`` is given, ``nearest`` (each HRU's nearest other basin).
    Scores are pbias % and normalized RMSE of the incremental flow.

    Returns ``(per_basin, summary)``.
    """
    usable = list(factors.index[factors["usable"]])
    t_index = pd.DatetimeIndex(runoff["time"].values).to_period("M").to_timestamp()
    rows = []
    for g in usable:
        d = comp[comp["poi_gage_id"] == g].set_index("time")
        ids = sorted(int(h) for h in basins.at[g, "incremental"])
        others = [o for o in usable if o != g]
        if not others:
            continue
        tgt = pd.DataFrame(runoff.sel(hru_id=ids).values, index=t_index, columns=ids).reindex(d.index)
        month = d.index.month

        def adjusted(fac_by_hru):  # fac_by_hru: DataFrame hru x 12
            f = fac_by_hru.loc[ids, MONTHS].to_numpy(float)[:, month - 1].T
            return pd.Series((tgt.to_numpy() * f).sum(axis=1), index=d.index)

        own = pd.DataFrame({m: factors.at[g, m] for m in MONTHS}, index=ids)
        med = pd.DataFrame({m: float(factors.loc[others, m].median()) for m in MONTHS}, index=ids)
        don = dissim.loc[ids, others].idxmin(axis=1)
        donor = pd.DataFrame({m: factors.loc[don.values, m].to_numpy() for m in MONTHS}, index=ids)
        methods = {"raw": d["hru_sum"], "own": adjusted(own), "median_of_others": adjusted(med), "donor": adjusted(donor)}
        if distance is not None:
            near = distance.loc[ids, others].idxmin(axis=1)
            methods["nearest"] = adjusted(pd.DataFrame({m: factors.loc[near.values, m].to_numpy() for m in MONTHS}, index=ids))
        for name, adj in methods.items():
            pb, rm = _score(d["gage_obs"], adj)
            rows.append((g, name, pb, rm, ",".join(sorted(set(don.values))) if name == "donor" else ""))
    per = pd.DataFrame(rows, columns=["poi_gage_id", "method", "pbias_pct", "nrmse", "donors"])
    if per.empty:
        return per, pd.DataFrame()
    summary = (per.assign(abs_pbias=per["pbias_pct"].abs()).groupby("method")
               .agg(median_abs_pbias=("abs_pbias", "median"), median_nrmse=("nrmse", "median"),
                    mean_nrmse=("nrmse", "mean")))
    return per, summary
