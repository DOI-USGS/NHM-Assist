"""Flag daily streamflow targets where the forcing and the observations disagree.

Some daily targets cannot be fit by any parameter set, because the model's
forcing (precipitation, temperature) and the observed flow tell different
stories: the forcing has a storm the gage never saw, or the gage saw an event
the forcing does not have. With relative or log weights a few such days can
carry a large share of the objective function, and calibration then bends the
parameters to chase them.

The test uses the PRIOR ensemble (iteration 0) of an earlier PEST++ IES run of
the same model and forcing. If every prior member, across the whole range of
prior parameters, disagrees with an observation in the same direction, the
disagreement is very unlikely to be a parameter problem. Notebook 03 shows the
flags and, by default, gives the flagged targets zero weight.

Every comparison is on ``log10(Q + 5)`` (``TEST_OFFSET``), so 0.3 is a factor
of 2 on ``Q + 5`` and 0.7 a factor of 5.

Flag kinds (one per day; the first that applies, in this order):

``false_event``
    the observed flow does not rise (less than ``obs_flat`` above the lowest of
    the previous 3 days), but even the ensemble 5th percentile is more than
    ``sim_event`` above the observation;
``over_simulated``
    even the ensemble 5th percentile is more than ``over_sim`` above the
    observation, whether or not the gage rose (an observed event that every
    member simulates far too big);
``missed_event``
    the observed flow rises by more than ``obs_event``, but even the ensemble
    95th percentile is more than ``sim_flat`` below the observation;
``event_tail``
    a day right after a flagged day at the same gage, while the same condition
    still holds (every member still more than ``tail_cond`` too high, or too
    low), the record has no gap and the observed flow is not rising again (a
    new observed event ends the tail), at most ``tail_max`` days.

``n_other_gages`` notes how many OTHER gages are flagged within +/- 1 day. It is
information only: a basin with few gages may not see an event at more than one.
"""
from __future__ import annotations

import json
import pathlib as pl

import numpy as np
import pandas as pd

TEST_OFFSET = 5.0
KINDS = ["false_event", "over_simulated", "missed_event", "event_tail"]
KIND_LABELS = {
    "false_event": "false event (no observed rise; every member has an event)",
    "over_simulated": "over-simulated (every member at least 5x too high)",
    "missed_event": "missed event (observed rise; no member has it)",
    "event_tail": "event tail (days after a flagged day, same condition)",
}
DEFAULTS = {"obs_flat": 0.05, "sim_event": 0.30, "over_sim": 0.70,
            "obs_event": 0.30, "sim_flat": 0.30, "tail_cond": 0.30, "tail_max": 10}
STATS_CACHE = "forcing_flag_prior_stats.csv"
STATS_SOURCE = "forcing_flag_prior_stats.json"
FLAGS_CSV = "forcing_flags.csv"
DAILY_PREFIX = "streamflow_daily"


def _L(q):
    return np.log10(np.clip(np.asarray(q, dtype=float), 0, None) + TEST_OFFSET)


def _parse(names: pd.Series) -> pd.DataFrame:
    """``gage`` and ``date`` from ``streamflow_daily_<efc>_<hl>:Y_M_D:<gage>``
    (or the suffix-free model-output form)."""
    p = names.astype(str).str.split(":")
    return pd.DataFrame({"gage": p.str[-1].values,
                         "date": pd.to_datetime(p.str[-2].values, format="%Y_%m_%d")},
                        index=names.index)


def _to_cfs(values, log_offset):
    v = np.asarray(values, dtype=float)
    return v if log_offset is None else np.power(10.0, v) - float(log_offset)


# --------------------------------------------------------------------------- #
# The prior ensemble of an earlier run
# --------------------------------------------------------------------------- #
def prior_run_files(prior_run_dir):
    """``(case, obs_data.csv, <case>.0.obs.csv)`` of an earlier PEST++ IES run,
    or raise ``FileNotFoundError`` saying what is missing."""
    from assist.pest.build_calibrated_paramfiles import detect_case

    d = pl.Path(prior_run_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"{d} is not a folder")
    case = detect_case(d)
    od, ens = d / f"{case}.obs_data.csv", d / f"{case}.0.obs.csv"
    for f in (od, ens):
        if not f.is_file():
            raise FileNotFoundError(f"{f.name} not found in {d}")
    return case, od, ens


def prior_ensemble_stats(prior_run_dir, cache_dir, log=print) -> pd.DataFrame:
    """Per (gage, date) of the earlier run's daily targets: the prior
    ensemble's 5th and 95th percentiles and its base, on ``log10(Q + 5)``.

    Reading ``<case>.0.obs.csv`` takes about 10 minutes for 500 members, so the
    result is cached in ``<cache_dir>/forcing_flag_prior_stats.csv`` and reused
    while the source file is the same (path, size and time). The earlier run's
    values are converted to cfs first when it wrote its daily targets as
    ``log10(Q + c)`` (its ``ancillary/streamflow_obs_config.csv``)."""
    from assist.pest.basin_target_choices import streamflow_log_offsets

    case, od_path, ens_path = prior_run_files(prior_run_dir)
    st = ens_path.stat()
    source = {"prior_run": str(pl.Path(prior_run_dir).resolve()), "file": ens_path.name,
              "size": st.st_size, "mtime": int(st.st_mtime)}
    cache, src = pl.Path(cache_dir) / STATS_CACHE, pl.Path(cache_dir) / STATS_SOURCE
    if cache.is_file() and src.is_file() and json.loads(src.read_text()) == source:
        log(f"Using cached prior-ensemble statistics ({cache.name}, from {source['prior_run']}).")
        return pd.read_csv(cache, parse_dates=["date"], dtype={"gage": str})

    od = pd.read_csv(od_path)
    od = od[od["obgnme"].astype(str).str.startswith(DAILY_PREFIX)]
    hdr = pd.read_csv(ens_path, nrows=0).columns
    cols = [c for c in od["obsnme"].astype(str) if c in set(hdr)]
    if not cols:
        raise ValueError(f"{ens_path.name} has no daily streamflow targets "
                         f"(streamflow_daily_*); this run cannot be used for the test.")
    log(f"Reading the prior ensemble of {len(cols)} daily targets from {ens_path} "
        f"(about 10 minutes for 500 members; cached afterwards) ...")
    ens = pd.read_csv(ens_path, usecols=[hdr[0]] + cols, index_col=0, low_memory=False)
    off = streamflow_log_offsets(pl.Path(prior_run_dir) / "ancillary").get(DAILY_PREFIX)
    members = [i for i in ens.index if str(i) != "base"]
    Y = _L(_to_cfs(ens.loc[members, cols].to_numpy(float), off))
    out = _parse(pd.Series(cols))
    out["sim_p05"] = np.nanpercentile(Y, 5, axis=0)
    out["sim_p95"] = np.nanpercentile(Y, 95, axis=0)
    out["base_log"] = (_L(_to_cfs(ens.loc["base", cols].to_numpy(float), off))
                       if "base" in ens.index else np.nan)
    out["n_members"] = len(members)
    out = out.drop_duplicates(["gage", "date"])
    pl.Path(cache_dir).mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    src.write_text(json.dumps(source, indent=2))
    log(f"Cached the statistics to {cache}.")
    return out


# --------------------------------------------------------------------------- #
# The current run's daily targets, and the flags
# --------------------------------------------------------------------------- #
# EFC / hydrograph-position code -> daily signature group (as notebook 03 assigns).
EFC_GROUPS = {"1_2": "large_ascnd", "1_3": "large_dscnd", "2_2": "small_ascnd",
              "2_3": "small_dscnd", "3_1": "low", "3_2": "pulse_ascnd",
              "3_3": "pulse_dscnd", "4_1": "low", "5_1": "ex_low"}


def targets_from_daily(ds) -> pd.DataFrame:
    """The daily targets notebook 01 writes, built from its calibration-year
    daily dataset ``ds`` (``discharge``, ``efc``, ``high_low`` on
    ``poi_gage_id`` x ``time``): one row per gage-day with observed flow, with
    the same observation name 01 writes (``streamflow_daily_<efc>_<hl>:Y_M_D:<gage>``),
    the signature ``group``, the observed value in cfs and on ``log10(Q + 5)``."""
    q = ds["discharge"].transpose("poi_gage_id", "time").to_pandas()
    efc = ds["efc"].transpose("poi_gage_id", "time").to_pandas()
    hl = ds["high_low"].transpose("poi_gage_id", "time").to_pandas()
    long = q.stack().rename("obs_cfs").reset_index()
    long.columns = ["gage", "date", "obs_cfs"]
    long = long[np.isfinite(long["obs_cfs"]) & (long["obs_cfs"] != -9999)]
    code = lambda f: f.stack().reindex(pd.MultiIndex.from_frame(long[["gage", "date"]])).to_numpy()  # noqa: E731
    e, h = code(efc), code(hl)
    e = np.where(np.isfinite(e), e, -9999).astype(int)
    h = np.where(np.isfinite(h), h, -9999).astype(int)
    long["gage"] = long["gage"].astype(str)
    long["date"] = pd.to_datetime(long["date"])
    long["obsnme"] = [f"{DAILY_PREFIX}_{a}_{b}:{d.year}_{d.month}_{d.day}:{g}"
                      for a, b, d, g in zip(e, h, long["date"], long["gage"])]
    long["group"] = [EFC_GROUPS.get(f"{a}_{b}", f"{a}_{b}") for a, b in zip(e, h)]
    long["obs_log"] = _L(long["obs_cfs"])
    return long.reset_index(drop=True)


def excluded_days(flags_csv) -> pd.DataFrame:
    """``gage``, ``date`` of the targets marked ``excluded`` in a
    ``forcing_flags.csv`` (empty when the file is missing)."""
    p = pl.Path(flags_csv)
    if not p.is_file():
        return pd.DataFrame(columns=["gage", "date"])
    x = pd.read_csv(p, dtype={"gage": str}, parse_dates=["date"])
    if "excluded" not in x.columns:
        return pd.DataFrame(columns=["gage", "date"])
    x = x[x["excluded"].astype(str).str.lower() == "true"]
    return x[["gage", "date"]].reset_index(drop=True)


def excluded_mask(da, excluded: pd.DataFrame, gage_dim: str = "poi_gage_id"):
    """Boolean DataArray shaped like ``da`` (dims ``gage_dim`` and ``time``),
    True on the excluded gage-days."""
    import xarray as xr

    m = xr.zeros_like(da, dtype=bool)
    if excluded is None or len(excluded) == 0:
        return m
    order = m.transpose(gage_dim, "time")
    arr = order.to_numpy().copy()
    gi = pd.Index([str(g) for g in order[gage_dim].values]).get_indexer(excluded["gage"].astype(str))
    ti = pd.DatetimeIndex(order["time"].values).get_indexer(pd.DatetimeIndex(excluded["date"]))
    ok = (gi >= 0) & (ti >= 0)
    arr[gi[ok], ti[ok]] = True
    return order.copy(data=arr).transpose(*da.dims)

def daily_targets(obs: pd.DataFrame, log_offset=None) -> pd.DataFrame:
    """The current control file's daily streamflow targets (``obs`` with
    ``obsnme``, ``obsval``, ``obgnme``, ``weight``), with ``gage``, ``date``,
    ``group``, the observed value in cfs and on ``log10(Q + 5)``.
    ``log_offset`` is the ``c`` when the targets are written as
    ``log10(Q + c)`` (notebook 01)."""
    t = obs[obs["obgnme"].astype(str).str.startswith(DAILY_PREFIX + "_")
            & (obs["weight"] > 0)][["obsnme", "obsval", "obgnme", "weight"]].copy()
    t = t.join(_parse(t["obsnme"]))
    t["group"] = t["obgnme"].str.replace(DAILY_PREFIX + "_", "", regex=False)
    t["obs_cfs"] = _to_cfs(t["obsval"], log_offset)
    t["obs_log"] = _L(t["obs_cfs"])
    return t


def _observed_rise(t: pd.DataFrame) -> pd.Series:
    """Observed ``log10(Q + 5)`` minus the lowest of the previous 3 calendar
    days at the same gage (NaN when none of those days has a target)."""
    out = pd.Series(np.nan, index=t.index)
    for _g, sub in t.groupby("gage"):
        s = sub.set_index("date")["obs_log"]
        lags = [s.reindex(s.index - pd.Timedelta(days=k)).to_numpy() for k in (1, 2, 3)]
        import warnings

        with warnings.catch_warnings():      # all-NaN columns: no previous day -> NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            prev = np.nanmin(np.vstack(lags), axis=0)
        out.loc[sub.index] = s.to_numpy() - prev
    return out


def flag_days(targets: pd.DataFrame, stats: pd.DataFrame, **thresholds) -> pd.DataFrame:
    """Every current daily target with the prior-ensemble statistics joined by
    (gage, date), its ``kind`` ("" = not flagged), ``tail_of`` and
    ``n_other_gages``. Targets the earlier run does not have get
    ``matched = False`` and are never flagged."""
    th = {**DEFAULTS, **thresholds}
    t = targets.merge(stats, on=["gage", "date"], how="left")
    t["matched"] = t["sim_p05"].notna()
    t = t.sort_values(["gage", "date"]).reset_index(drop=True)
    t["obs_rise"] = _observed_rise(t)
    hi = t["sim_p05"] - t["obs_log"]       # even the lowest members above the obs
    lo = t["obs_log"] - t["sim_p95"]       # even the highest members below the obs
    fe = t["matched"] & (t["obs_rise"] < th["obs_flat"]) & (hi > th["sim_event"])
    ov = t["matched"] & ~fe & (hi > th["over_sim"])
    me = t["matched"] & ~fe & ~ov & (t["obs_rise"] > th["obs_event"]) & (lo > th["sim_flat"])
    kind = np.full(len(t), "", dtype=object)
    kind[fe.to_numpy()] = "false_event"
    kind[ov.to_numpy()] = "over_simulated"
    kind[me.to_numpy()] = "missed_event"
    tail_of = np.full(len(t), "", dtype=object)
    d = t["date"].to_numpy()
    g = t["gage"].to_numpy()
    rise, hiv, lov = t["obs_rise"].to_numpy(), hi.to_numpy(), lo.to_numpy()
    for i in range(len(t)):
        if kind[i] not in ("false_event", "over_simulated", "missed_event"):
            continue
        too_high = kind[i] != "missed_event"
        j, n = i + 1, 0
        while j < len(t) and n < int(th["tail_max"]) and g[j] == g[i]:
            if d[j] - d[j - 1] != np.timedelta64(1, "D") or kind[j]:
                break
            if too_high and rise[j] > th["obs_flat"]:
                break                       # a new observed event ends the tail
            if (hiv[j] if too_high else lov[j]) <= th["tail_cond"]:
                break
            kind[j], tail_of[j] = "event_tail", kind[i]
            j, n = j + 1, n + 1
    t["kind"], t["tail_of"] = kind, tail_of
    flagged = t["kind"] != ""
    by_date = t.loc[flagged].groupby("date")["gage"].apply(set)

    def _others(row):
        s = set()
        for dd in (row.date - pd.Timedelta(days=1), row.date, row.date + pd.Timedelta(days=1)):
            s |= by_date.get(dd, set())
        return len(s - {row.gage})
    t["n_other_gages"] = 0
    if flagged.any():
        t.loc[flagged, "n_other_gages"] = t.loc[flagged].apply(_others, axis=1)
    t["phi_prior_base"] = (t["base_log"] - t["obs_log"]) ** 2
    return t


# --------------------------------------------------------------------------- #
# Summaries and a check plot
# --------------------------------------------------------------------------- #
def summary_tables(t: pd.DataFrame) -> dict:
    """``by_kind``, ``by_group``, ``by_gage`` and ``tails`` tables of the flags
    from :func:`flag_days`."""
    n = len(t)
    fl = t["kind"] != ""
    phi = t["phi_prior_base"]
    tot_phi = phi.sum()
    rows = []
    for k in KINDS + ["all flags"]:
        m = fl if k == "all flags" else (t["kind"] == k)
        rows.append({"kind": k, "n": int(m.sum()), "% of daily targets": 100 * m.sum() / n if n else 0,
                     "also at another gage (+/-1 day)": int((m & (t["n_other_gages"] > 0)).sum()),
                     "single gage": int((m & (t["n_other_gages"] == 0)).sum()),
                     "% of prior-base phi": 100 * phi[m].sum() / tot_phi if tot_phi else np.nan})
    by_kind = pd.DataFrame(rows).set_index("kind").round(2)

    rows = []
    for grp, sub in t.groupby("group"):
        r = {"group": grp, "n_targets": len(sub)}
        for k in KINDS:
            c = int((sub["kind"] == k).sum())
            r[k] = f"{c} ({100 * c / len(sub):.1f}%)"
        c = int((sub["kind"] != "").sum())
        r["all flags"] = f"{c} ({100 * c / len(sub):.1f}%)"
        sp = sub["phi_prior_base"].sum()
        r["% of group phi"] = round(100 * sub.loc[sub["kind"] != "", "phi_prior_base"].sum() / sp, 1) if sp else np.nan
        rows.append(r)
    by_group = pd.DataFrame(rows).set_index("group")

    by_gage = t.groupby("gage").agg(n_targets=("kind", "size"),
                                    flagged=("kind", lambda s: int((s != "").sum())))
    by_gage["% flagged"] = (100 * by_gage["flagged"] / by_gage["n_targets"]).round(1)
    by_gage["single gage"] = (t[fl & (t["n_other_gages"] == 0)].groupby("gage").size()
                              .reindex(by_gage.index).fillna(0).astype(int))
    by_gage["not in prior run"] = t[~t["matched"]].groupby("gage").size().reindex(by_gage.index).fillna(0).astype(int)

    runs = []
    for _g, sub in t.groupby("gage"):
        c = 0
        for v in (sub["kind"] == "event_tail").to_numpy():
            if v:
                c += 1
            elif c:
                runs.append(c); c = 0
        if c:
            runs.append(c)
    tails = pd.Series(runs, dtype=int).value_counts().sort_index().rename_axis("tail length (days)").rename("events")
    return {"by_kind": by_kind, "by_group": by_group, "by_gage": by_gage, "tails": tails}


MARKERS = {"false_event": ("x", "#d62728"), "over_simulated": ("triangle-up", "#ff7f0e"),
           "missed_event": ("triangle-down", "#1f77b4"), "event_tail": ("circle-open", "#9467bd")}


def gage_figure(t: pd.DataFrame, gage: str):
    """Observed daily flow at one gage with the prior ensemble's 5th-95th
    percentile band and the flagged days marked by kind (cfs, log y axis)."""
    import plotly.graph_objects as go

    s = t[t["gage"] == str(gage)].sort_values("date")
    back = lambda y: np.power(10.0, y) - TEST_OFFSET  # noqa: E731
    fig = go.Figure()
    m = s[s["matched"]]
    fig.add_trace(go.Scattergl(x=m["date"], y=back(m["sim_p95"]), mode="lines",
                               line=dict(color="rgba(214,39,40,0.35)", width=0.8),
                               name="prior ensemble 95th percentile"))
    fig.add_trace(go.Scattergl(x=m["date"], y=back(m["sim_p05"]), mode="lines",
                               line=dict(color="rgba(214,39,40,0.35)", width=0.8),
                               name="prior ensemble 5th percentile"))
    fig.add_trace(go.Scattergl(x=s["date"], y=s["obs_cfs"], mode="markers",
                               marker=dict(color="black", size=3), name="observed"))
    for k in KINDS:
        f = s[s["kind"] == k]
        if f.empty:
            continue
        sym, col = MARKERS[k]
        fig.add_trace(go.Scattergl(
            x=f["date"], y=f["obs_cfs"], mode="markers", name=f"{k} ({len(f)})",
            marker=dict(symbol=sym, size=10, color=col, line=dict(width=1.5, color=col)),
            customdata=np.stack([f["n_other_gages"], back(f["sim_p05"]), back(f["sim_p95"])], axis=1),
            hovertemplate=(f"{k}<br>%{{x|%Y-%m-%d}}: observed %{{y:.1f}} cfs<br>"
                           "prior 5-95 pct: %{customdata[1]:.0f}-%{customdata[2]:.0f} cfs<br>"
                           "other gages flagged (+/-1 day): %{customdata[0]}<extra></extra>")))
    fig.update_yaxes(type="log", title_text="streamflow (cfs, log scale)")
    fig.update_layout(title=f"Driver/observation conflicts, gage {gage} (calibration years)",
                      height=520, template="plotly_white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      margin=dict(t=90, l=70, r=20, b=50))
    return fig
