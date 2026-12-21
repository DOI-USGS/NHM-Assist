"""Per-basin choices about the calibration targets, learned during calibration.

Some choices about how a basin's calibration targets are built only become
clear once that basin has been calibrated. On the SandyRiver model (Nov 2026),
for example, the monthly HRU runoff ensemble fit the gage flows better without
the GLDAS-2.1 Noah member. Those choices are recorded once per project, in
``project_config/basin_target_choices.yaml``, so every notebook that builds or
checks a target applies the same choice, and the reason travels with it.

Each entry is keyed by the domain name (``subdomain`` in the model's config).
A domain with no entry, or no file, uses the targets as delivered.

.. code-block:: yaml

    SandyRiver:
      runoff:
        drop_members: [gldas_noah_v21_monthly]
        reason: >-
          It was discovered during calibration that this creates a better value
          for the mean.
        evidence: >-
          ...
        date: "2026-11-23"

``runoff.drop_members`` changes the runoff target. ``reason``, ``evidence``
and ``date`` are printed and written into the target file's attributes.

``streamflow`` chooses which streamflow observation families notebook 01 builds
(and the forward run writes): ``daily``, ``5day`` and ``monthly`` (the
``streamflow_mon`` time series), each true or false. A family not listed is
used. The mean-monthly streamflow observations are always kept.

It also sets the scale the flow targets are compared on, per family:
``<prefix>_transform`` is ``log10`` (the default) or ``none``, and
``<prefix>_log_offset`` is the ``c`` in ``log10(Q + c)`` (cfs). The prefixes are
``daily`` (``streamflow_daily``, c = 5), ``monthly`` (``streamflow_mon`` and
``streamflow_mean_mon`` together, c = 5) and ``runoff`` (the HRU ``runoff_mon``
targets, c = 1). With ``log10`` notebook 01 and the forward run write
``log10(Q + c)`` instead of ``Q``, notebook 03 gives the group a flat standard
deviation and weight in log units, notebook 06 adds the noise in log space,
and the evaluation converts back to cfs.

.. code-block:: yaml

    SandyRiver:
      streamflow:
        daily: true
        5day: true
        monthly: false
        reason: Monthly values repeat what the daily and 5-day targets say.

The runoff ensemble is rebuilt with the same definitions the delivered file
uses (checked against ``runoff_targets.nc``, ``range_method =
multi_source_minmax``): ``ensemble_mean`` is the NaN-aware mean of the members,
``lower_bound`` / ``upper_bound`` their NaN-aware min / max, ``ensemble_std``
their population standard deviation (ddof = 0, NaN where fewer than two
members have a value) and ``n_sources`` the number of members with a value.
"""
from __future__ import annotations

import pathlib as pl
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import xarray as xr
import yaml

BASIN_CHOICES_FILENAME = "basin_target_choices.yaml"

# Member variables in the OHM runoff target file (``runoff_targets.nc``).
RUNOFF_MEMBERS = ("era5_land", "gldas_noah_v21_monthly", "mwbm_climgrid")
# Variables rebuilt from the members.
RUNOFF_ENSEMBLE_VARS = ("ensemble_mean", "lower_bound", "upper_bound", "ensemble_std", "n_sources")


@dataclass
class RunoffChoice:
    """The runoff members to use for one domain, and why."""

    domain: str | None
    members: list
    dropped: list = field(default_factory=list)
    reason: str = ""
    evidence: str = ""
    date: str = ""
    source: str | None = None  # the YAML file the choice came from

    @property
    def changed(self) -> bool:
        return bool(self.dropped)

    def describe(self) -> str:
        if not self.changed:
            return f"runoff: all members used ({', '.join(self.members)})"
        txt = (f"runoff ({self.domain}): dropped {', '.join(self.dropped)}; "
               f"ensemble rebuilt from {', '.join(self.members)}")
        if self.reason:
            txt += f". Reason: {self.reason}"
        return txt


def basin_choices_path(project_context: Mapping | None) -> pl.Path | None:
    """Path of the project's basin choices file, or None outside a project."""
    if not project_context or not project_context.get("project_config_root"):
        return None
    return pl.Path(project_context["project_config_root"]) / BASIN_CHOICES_FILENAME


def read_basin_choices(path) -> dict:
    """The whole file as a dict (``{}`` if ``path`` is None or missing)."""
    if path is None:
        return {}
    path = pl.Path(path)
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of domain name to choices, got {type(data).__name__}.")
    return data


def runoff_choice(path, domain, available=RUNOFF_MEMBERS) -> RunoffChoice:
    """The runoff members to use for ``domain``.

    ``available`` is the member variables present in the target file. A member
    named in ``drop_members`` that is not one of them is an error (most likely a
    typo), so a wrong name can never silently leave the member in. Dropping
    every member is also an error.
    """
    available = list(available)
    data = read_basin_choices(path)
    entry = {}
    if domain is not None:
        entry = (data.get(str(domain)) or {}).get("runoff") or {}
    drop = [str(m).strip() for m in (entry.get("drop_members") or [])]
    unknown = [m for m in drop if m not in available]
    if unknown:
        raise ValueError(
            f"{path}: {domain}.runoff.drop_members names {unknown}, which are not "
            f"runoff members of the target file (available: {available})."
        )
    members = [m for m in available if m not in drop]
    if not members:
        raise ValueError(f"{path}: {domain}.runoff.drop_members drops every runoff member.")
    clean = lambda v: " ".join(str(v).split()) if v else ""  # noqa: E731
    return RunoffChoice(domain=None if domain is None else str(domain), members=members,
                        dropped=[m for m in available if m in drop],
                        reason=clean(entry.get("reason")), evidence=clean(entry.get("evidence")),
                        date=clean(entry.get("date")),
                        source=str(path) if (path is not None and drop) else None)


STREAMFLOW_FAMILIES = ("daily", "5day", "monthly")
STREAMFLOW_CONFIG_FILENAME = "streamflow_obs_config.csv"
# Observation-name prefix of each family (streamflow_mon does not match
# streamflow_mean_mon).
STREAMFLOW_FAMILY_PREFIX = {"daily": "streamflow_daily", "5day": "streamflow_5day",
                            "monthly": "streamflow_mon"}
DAILY_TRANSFORM_DEFAULT = "log10"
DAILY_LOG_OFFSET_DEFAULT = 5.0
TRANSFORMS = ("log10", "none")
# Families that can be written as log10(Q + c):
# key -> (YAML key prefix, default offset c in cfs, observation-name prefix).
LOG_FAMILIES = {
    "daily": ("daily", 5.0, "streamflow_daily"),
    "monthly": ("monthly", 5.0, "streamflow_mon"),
    "mean_monthly": ("monthly", 5.0, "streamflow_mean_mon"),
    "runoff": ("runoff", 1.0, "runoff_mon"),
}
STREAMFLOW_FAMILY_PREFIX.update({k: v[2] for k, v in LOG_FAMILIES.items()})
CONFIG_FAMILIES = tuple(dict.fromkeys(STREAMFLOW_FAMILIES + tuple(LOG_FAMILIES)))


@dataclass
class StreamflowChoice:
    """Which streamflow observation families to use for one domain, and why.

    ``use`` maps each family in ``STREAMFLOW_FAMILIES`` to True or False.
    ``monthly`` covers the ``streamflow_mon`` time series only. The mean-monthly
    streamflow observations (``streamflow_mean_mon``) are always kept.
    """

    domain: str | None
    use: dict
    reason: str = ""
    date: str = ""
    source: str | None = None  # the YAML file the choice came from
    # {family: offset} for the families compared on log10(Q + offset); today
    # only "daily" can be transformed.
    log_offsets: dict = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return not all(self.use.values())

    def log_offset(self, family: str):
        """The ``c`` of ``log10(Q + c)`` for ``family``, or ``None`` when the
        family is compared in cfs."""
        return self.log_offsets.get(family)

    def describe(self) -> str:
        on = [f for f in STREAMFLOW_FAMILIES if self.use[f]]
        off = [f for f in STREAMFLOW_FAMILIES if not self.use[f]]
        txt = f"streamflow ({self.domain}): using {', '.join(on) or 'none'}"
        if off:
            txt += f"; left out: {', '.join(off)}"
        for fam, c in self.log_offsets.items():
            if self.use.get(fam, True):
                txt += f"; {fam} compared on log10(Q + {c:g})"
        if self.reason:
            txt += f". Reason: {self.reason}"
        return txt


def streamflow_choice(path, domain) -> StreamflowChoice:
    """The streamflow observation families to use for ``domain``.

    Read from ``<domain>: streamflow:`` in the basin choices file, one true/false
    per family (``daily``, ``5day``, ``monthly``). A family that is not listed is
    used, so a domain with no entry, or no file, uses all of them. A key that is
    not a family, or a value that is not true/false, is an error, so a typo can
    never silently leave a family in or out.
    """
    data = read_basin_choices(path)
    entry = {}
    if domain is not None:
        entry = (data.get(str(domain)) or {}).get("streamflow") or {}
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: {domain}.streamflow must be a mapping of family to true/false.")
    known = set(STREAMFLOW_FAMILIES) | {"reason", "date"} | {
        f"{p}_{k}" for p, _c, _o in LOG_FAMILIES.values() for k in ("transform", "log_offset")}
    unknown = sorted(str(k) for k in entry if str(k) not in known)
    if unknown:
        raise ValueError(
            f"{path}: {domain}.streamflow has unknown key(s) {unknown} "
            f"(families: {list(STREAMFLOW_FAMILIES)}; also reason, date, and "
            f"<daily|monthly|runoff>_transform / _log_offset)."
        )
    use = {}
    for fam in STREAMFLOW_FAMILIES:
        val = entry.get(fam, True)
        if not isinstance(val, bool):
            raise ValueError(
                f"{path}: {domain}.streamflow.{fam} must be true or false, got {val!r}."
            )
        use[fam] = val
    log_offsets = {}
    for key, (prefix, default_off, _obs_prefix) in LOG_FAMILIES.items():
        transform = str(entry.get(f"{prefix}_transform", DAILY_TRANSFORM_DEFAULT)).strip().lower()
        if transform not in TRANSFORMS:
            raise ValueError(
                f"{path}: {domain}.streamflow.{prefix}_transform must be one of "
                f"{list(TRANSFORMS)}, got {entry.get(f'{prefix}_transform')!r}."
            )
        offset = entry.get(f"{prefix}_log_offset", default_off)
        if isinstance(offset, bool) or not isinstance(offset, (int, float)) or offset <= 0:
            raise ValueError(
                f"{path}: {domain}.streamflow.{prefix}_log_offset must be a positive "
                f"number (cfs), got {offset!r}."
            )
        if transform == "log10":
            log_offsets[key] = float(offset)
    clean = lambda v: " ".join(str(v).split()) if v else ""  # noqa: E731
    return StreamflowChoice(
        domain=None if domain is None else str(domain),
        use=use,
        reason=clean(entry.get("reason")),
        date=clean(entry.get("date")),
        source=str(path) if (path is not None and not all(use.values())) else None,
        log_offsets=log_offsets,
    )


def write_streamflow_obs_config(choice: StreamflowChoice, ancillary_dir) -> pl.Path:
    """Ship ``choice`` to ``<ancillary_dir>/streamflow_obs_config.csv`` for the
    forward run, notebooks 03 and 06 and the evaluation. Columns: ``family``,
    ``use`` (true/false), ``transform`` (log10/none) and ``offset`` (the ``c``
    of ``log10(Q + c)``, 0 when none)."""
    import pandas as pd

    out = pl.Path(ancillary_dir) / STREAMFLOW_CONFIG_FILENAME
    # mean_monthly and runoff rows carry only the transform (use is always true)
    pd.DataFrame({
        "family": list(CONFIG_FAMILIES),
        "use": ["true" if choice.use.get(f, True) else "false" for f in CONFIG_FAMILIES],
        "transform": ["log10" if choice.log_offset(f) is not None else "none"
                      for f in CONFIG_FAMILIES],
        "offset": [choice.log_offset(f) or 0.0 for f in CONFIG_FAMILIES],
    }).to_csv(out, index=False)
    return out


def streamflow_log_offsets(ancillary_dir) -> dict:
    """``{observation-name prefix: offset}`` for the streamflow families written
    as ``log10(Q + offset)``, read from ``streamflow_obs_config.csv`` in
    ``ancillary_dir``. ``{}`` when the file is missing or predates the
    ``transform`` column (every family in cfs)."""
    import pandas as pd

    p = pl.Path(ancillary_dir) / STREAMFLOW_CONFIG_FILENAME
    if not p.is_file():
        return {}
    cfg = pd.read_csv(p, dtype=str)
    if "transform" not in cfg.columns:
        return {}
    out = {}
    for fam, tr, off in zip(cfg["family"].str.strip(),
                            cfg["transform"].fillna("none").str.strip().str.lower(),
                            cfg.get("offset", pd.Series(["0"] * len(cfg))).fillna("0")):
        if tr == "log10":
            out[STREAMFLOW_FAMILY_PREFIX[fam]] = float(off)
        elif tr != "none":
            raise ValueError(f"{p}: unknown transform {tr!r} for {fam!r}")
    return out


def available_runoff_members(ds: xr.Dataset) -> list:
    """The runoff member variables present in ``ds``, in the standard order."""
    return [m for m in RUNOFF_MEMBERS if m in ds.data_vars]


def rebuild_runoff_ensemble(ds: xr.Dataset, choice: RunoffChoice) -> xr.Dataset:
    """``ds`` with the ensemble variables rebuilt from ``choice.members``.

    Returns ``ds`` unchanged when nothing is dropped. Otherwise the ensemble
    variables are recomputed (see the module docstring for the definitions),
    keep their attributes and dtype, and are stamped with the members used and
    the reason. The member variables themselves, including dropped ones, are
    left in the file for reference.
    """
    if not choice.changed:
        return ds
    missing = [m for m in choice.members if m not in ds]
    if missing:
        raise KeyError(f"runoff members {missing} are not in the dataset.")
    stack = xr.concat([ds[m] for m in choice.members], dim="_member")
    count = stack.notnull().sum("_member")
    new = {
        "ensemble_mean": stack.mean("_member", skipna=True),
        "lower_bound": stack.min("_member", skipna=True),
        "upper_bound": stack.max("_member", skipna=True),
        "ensemble_std": stack.std("_member", ddof=0, skipna=True).where(count >= 2),
        "n_sources": count,
    }
    out = ds.copy()
    stamp = {
        "members_used": ",".join(choice.members),
        "members_dropped": ",".join(choice.dropped),
        "members_dropped_reason": choice.reason,
        "members_dropped_evidence": choice.evidence,
        "members_dropped_date": choice.date,
        "members_dropped_source": choice.source or "",
    }
    for name, da in new.items():
        if name not in ds:
            continue
        da = da.where(count > 0) if name != "n_sources" else da
        out[name] = da.astype(ds[name].dtype).transpose(*ds[name].dims)
        out[name].attrs = {**ds[name].attrs, **stamp}
    out.attrs = {**ds.attrs, "member_keys": ",".join(choice.members), **stamp}
    if "source_keys" in ds.attrs:
        out.attrs["source_keys"] = ",".join(choice.members)
    return out
