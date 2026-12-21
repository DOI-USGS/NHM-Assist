# smidx_exp calculation investigation

December 2026. Prompted by a SandyRiver (oregon_recharge) PEST++ IES timing
diagnosis that found surface runoff at `carea_max` on most rainy days.

## Summary

The `smidx_exp` derivation in `06_OHM_smidex_exp_param`,
`create_smidx_exp_param` and the PEST++ forward run (`forward_run_gfv2`) used

    smidx_exp = log10(carea_max / smidx_coef) ** (1 / smidx_max)

That is not the inverse of the PRMS contributing-area equation. The correct
rearrangement, now used in all three places, is

    smidx_exp = log10(carea_max / smidx_coef) / smidx_max

The power form appears in two published or official sources: Regan and others
(2018, TM 6-B9, eq. 1-1) and the NHM v1.1 byHW calibration code
(`byHW/src/concatPARAM.f`). The NHM v1.1 parameter database starting values
were nonetheless built with the divided form. The NHM byHW calibration appears
to have used the power form, clipped at 1.0.

## The equations

PRMS-IV (Markstrom and others, 2015, TM 6-B7, eq. 1-98, p. 104) computes the
contributing-area fraction of the pervious part of an HRU as

    ca_fraction = smidx_coef * 10 ** (smidx_exp * smidx),   capped at carea_max

where `smidx = soil_moist + 0.5 * net_rain`. TM 6-B7 table 1-3 gives
`smidx_exp` units of 1/inch, a range of 0.1 to 0.5 and a default of 0.3.

The derivation sets `ca_fraction = carea_max` at the largest expected index,
`smidx_max`, and solves for `smidx_exp`:

    carea_max = smidx_coef * 10 ** (smidx_exp * smidx_max)
    smidx_exp = log10(carea_max / smidx_coef) / smidx_max

TM 6-B9 (p. 34) says eq. 1-1 is this rearrangement, but prints it as
`(log10(carea_max / smidx_coef)) ** (1 / smidx_max)`, with
`smidx_max = soil_moist_max + 0.5 * ppt_max` (eq. 1-2). `concatPARAM.f` uses the
same power form, with `1.1 * soil_moist_max` and a clip at 1.0:

```fortran
smidx_max(n)=(1.1*soil_moist_max(n))+(0.5*ppt_max(n))
Pnew=(log10(carea(i)/smidx(i)))**(1/smidx_max(i))
if(Pnew.gt.1.0)Pnew=1.0
```

Two checks show the power form is wrong:

- **Units.** Dividing by `smidx_max` (inches) gives 1/inch. A power of
  `1/smidx_max` gives a dimensionless number.
- **Size.** `log10(carea_max / smidx_coef)` is usually 1 to 3. A small root of
  that is close to 1, more than twice the top of the documented range. With an
  exponent that large, `ca_fraction` reaches `carea_max` at a small fraction of
  `smidx_max`.

## Evidence from the NHM v1.1 parameter database

Data: `data_dependencies/NHM_v1_1/version1_1_params/`, folders
`paramdb_v1.1_gridmet_CONUS-master` (starting values) and
`paramdb_v1.1_gridmet_CONUS-byHWobs` (calibrated values), 114,958 HRUs.

### Starting values (master) match the divided form

`ppt_max` is not stored, so the test works backward. For each HRU, take the
stored `carea_max`, `smidx_coef`, `soil_moist_max` and `smidx_exp`, find the
`smidx_max` each formula would need to produce that `smidx_exp`, and convert it
to the implied `ppt_max` with eq. 1-2.

| | Divided form | Power form |
|---|---|---|
| Implied `ppt_max`, median | 3.7 in | −6.3 in |
| Implied `ppt_max`, 25th to 95th percentile | 2.1 to 7.3 in | −7.8 to −3.0 in |
| HRUs with a plausible `ppt_max` (0 to 15 in) | 92% | 0.2% |

The power form is also ruled out directly. 99.7% of master `smidx_exp` values
are below 1, while `log10(carea_max / smidx_coef)` is above 1 on 43% of HRUs.
A number above 1 raised to a positive power can't fall below 1.

The 8% of HRUs where the divided form also gives an implausible `ppt_max` are
probably HRUs whose `soil_moist_max` changed after `smidx_exp` was derived.
This was not checked.

### Calibrated values (byHWobs) carry the power-form signature

The calibration changed `smidx_exp` on 99.5% of HRUs. The power form clipped at
1.0 returns exactly 1.0 whenever `log10(carea_max / smidx_coef) >= 1`, and a
value below 1 otherwise. The byHWobs values follow that split:

- 86,553 HRUs have `smidx_exp` exactly 1.0. Every one of them has
  `log10(carea_max / smidx_coef) >= 1`.
- None of the 5,251 HRUs with `log10(carea_max / smidx_coef) < 1` has
  `smidx_exp` of 1.0.
- 22,739 HRUs are above 1.0, which the clip alone can't produce. A later step,
  such as the byHRU calibration (which doesn't clip), may explain them. This
  was not traced.

Most calibrated `smidx_coef` values sit at 0.0001, the lower bound. The values
show what the calibration code computed. They are not evidence about which
formula is correct.

## Effect on the oregon_recharge models

OHM domain inputs (`param_source_files_2026_10_23`, 16,814 HRUs), using the 06
workflow's clamps and `1.1 * soil_moist_max + 0.5 * ppt_max`:

| | 5th | 25th | median | 75th | 95th percentile | HRUs > 1.0 |
|---|---|---|---|---|---|---|
| Power form (old) | 0.73 | 1.01 | 1.08 | 1.15 | 1.34 | 13,134 |
| Divided form (new) | 0.04 | 0.19 | 0.29 | 0.42 | 0.80 | 260 |

The existing `smidx_exp_param/smidx_exp.csv` matches the power form. It has
not been regenerated.

SandyRiver, final base realization of `SandyRiver_pestcal_20261218_2033`
(164 HRUs, parameters fixed, only the formula changed):

- With the power form, the contributing area was at `carea_max` on 92% of
  HRU-days with more than 0.1 in of rain, 1979 to 2025. The area-weighted mean
  contributing fraction on those days was 0.088 with the power form and 0.028
  with the divided form (`carea_max` mean 0.093).
- The sum of daily phi over 8 gages went from 124,379 to 124,485 (+0.1%).
  Daily, log-flow and monthly KGE changed by 0.01 or less at every gage.
- The surface runoff share of HRU outflow fell, for example from 43.0% to
  41.6% at 14138800 and from 13.9% to 8.1% at 14138400.

The small phi change reflects parameters calibrated under the power form.
`smidx_coef`, `carea_max` and `soil_moist_max` were tuned for that form, so the
full effect only shows after a calibration that uses the divided form.

## Changes made

nhm-assist (staged, not committed):

- `src/workflow_templates/nhf/06_OHM_smidex_exp_param.py`: divided form in
  Step 5 and in the provenance string. The header documents the correction and
  adds TM 6-B9 to the references.
- `src/workflow_templates/nhf/create_smidx_exp_param.py`: same formula change
  and a correction note. This is the older version of the 06 workflow.
- `src/workflow_templates/pest/forward_run_gfv2.py`: divided form where
  `smidx_exp` is recomputed for each realization, with a comment explaining
  why.

oregon_recharge:

- Notebooks `notebooks/nhf/06_OHM_smidex_exp_param.ipynb`,
  `notebooks/nhf/create_smidx_exp_param.ipynb` and
  `notebooks/pest/forward_run_gfv2.ipynb` were edited directly to match. Before
  copies are in each folder's `ipynb.bak/`. Only the formula cells were changed
  in `create_smidx_exp_param.ipynb`, because its template had been reworked for
  another project (FlamingGorge paths, parameter-file mode).
- `models/SandyRiver/outputs/runtime/pestpp_ies/forward_run.py`: formula line
  patched (backup `forward_run.py.bak_before_smidx_divided`). Running notebook
  02 also re-copies it from the template.

Not changed:

- The `1.1 * soil_moist_max` factor from `concatPARAM.f`. TM 6-B9 eq. 1-2 has
  no factor. This is a separate choice and was left as it was.
- The clip at 1.0 stays disabled. With the divided form it would affect 260 of
  16,814 OHM HRUs.
- `smidx_exp` remains uncalibrated. The forward run derives it from each
  realization's `carea_max`, `smidx_coef` and `soil_moist_max`.

## Open questions

- Is TM 6-B9 eq. 1-1 a typesetting error, and did `concatPARAM.f` use the
  power form on purpose? Only the NHM authors or the NhmParamDb build code can
  confirm.
- The NHM calibration report (TM 6-B10) and the NhmParamDb code were not
  searched.
- `smidx_coef` and `carea_max` bounds may need review under the divided form.
  The NHM byHW calibration drove `smidx_coef` to its lower bound on most HRUs.

## Reproducing

Scripts and outputs are in
`D:\nhm-workspace\oregon_recharge\.agents\tasks\timing-diagnosis\` (not in
either repository):

- `lit/paramdb_smidx.py`: master and byHWobs tests (implied `ppt_max`).
- `lit/paramdb_byhw_check.py`: byHWobs power-form signature.
- `lit/check_06.py`: OHM domain values under both forms.
- `smidx.py`, `run_divexp.py`, `compare_divexp.py`: SandyRiver contributing
  area and fixed-parameter phi comparison.
- `lit/tm6b7.pdf`, `lit/tm6b9.pdf`: source reports. Page images
  `lit/tm6b7_p114.png` (eq. 1-98) and `lit/tm6b9_p44.png` (eqs. 1-1 and 1-2).

Run each script with the `default` pixi environment of nhm-assist.

## References

- Markstrom, S.L., Regan, R.S., Hay, L.E., Viger, R.J., Webb, R.M.T., Payn,
  R.A., and LaFontaine, J.H., 2015, PRMS-IV, the precipitation-runoff modeling
  system, version 4: U.S. Geological Survey Techniques and Methods, book 6,
  chap. B7, https://pubs.usgs.gov/publication/tm6B7.
- Regan, R.S., Markstrom, S.L., Hay, L.E., Viger, R.J., Norton, P.A., Driscoll,
  J.M., and LaFontaine, J.H., 2018, Description of the National Hydrologic
  Model for use with the Precipitation-Runoff Modeling System (PRMS): U.S.
  Geological Survey Techniques and Methods, book 6, chap. B9,
  https://pubs.usgs.gov/publication/tm6B9.
- NHM v1.1 calibration code, `byHW/src/concatPARAM.f`,
  code.usgs.gov/wma/national-iwaas/nhm/nhm-software/nhm_v1x_calibration.
