# gf_params_parse: monthly parameters read as their January value

Found and fixed 2026-12-20 while diagnosing a SandyRiver (oregon_recharge)
PEST++ IES calibration.

## Summary

The `gf_params_parse` workflows (`gf_params_parse`, `gf_params_parse_gf2r2`,
`gf_params_parse_v1_1`) build a PRMS parameter set from a folder of
per-parameter CSV files. Every file was read with

```python
pd.read_csv(cfile, skiprows=0, usecols=[1], ...)
```

which keeps only the second column. That is correct for the long layout
(`$id,<param>`). It is wrong for the wide layout that monthly parameters started
using on 2026-12-02 (`hru_id,<param>_m01,...,<param>_m12`): the second column
is January.

pyPRMS then accepted the length-`nhru` January array for an `(nhru, nmonths)`
parameter and **copied it into all 12 months without an error or warning**.
Every monthly parameter in a parameter file built from wide source files
therefore has its January value in every month.

## Who is affected

A parameter file is affected if it was built by any `gf_params_parse` notebook
from a parameter source folder whose monthly CSVs have the wide layout. In the
oregon_recharge OHM fabric that is
`fabrics/OHM_2026_02_21/param_source_files/` as written on 2026-12-02. Earlier
source folders (long layout, `$id,<param>` with `nhru * 12` rows) were read
correctly.

The monthly parameters in that folder are: `adjmix_rain`, `cecn_coef`,
`dday_intcp`, `dday_slope`, `jh_coef`, `ppt_rad_adj`, `radadj_intcp`,
`radadj_slope`, `radmax`, `rain_cbh_adj`, `snow_cbh_adj`,
`tmax_allrain_offset`, `tmax_allsnow`, `tmax_cbh_adj`, `tmax_index`,
`tmin_cbh_adj`, `tstorm_mo`. Of these, the source files carry a real seasonal
curve for `jh_coef`, `dday_slope`, `dday_intcp`, `tmax_allsnow` and
`tmax_allrain_offset`. Those five were flattened. The others are constant
across months in the source files themselves, so the bug did not change them.

In oregon_recharge, SandyRiver's `myparam.param`,
`myparam_new_12_01_2026.param` and `myparam_pest_parval1.param` (2026-12-02
onward) are affected, and so are the calibrations run from them
(`SandyRiver_pestcal_20261216_0937`, `SandyRiver_pestcal_20261219_0918`).
Other models built from the same source folder after 2026-12-02 are affected
too. Copies of these notebooks in other workspaces (GF2v2_conus,
NHM_v1_1_tests, UCOL_v2) need checking against their own source folders.

### How to check a parameter file

A monthly parameter that is identical in all 12 months at every HRU is the
symptom. Run this in the nhm-assist `default` pixi environment, with the path
set to the parameter file:

```python
import numpy as np, pywatershed as pws
p = pws.parameters.PrmsParameters.load("myparam.param").parameters
for n in ("jh_coef", "dday_slope", "dday_intcp", "tmax_allsnow", "tmax_allrain_offset"):
    a = np.asarray(p[n], float); a = a if a.shape[0] == 12 else a.T
    print(n, f"{100 * np.mean(np.ptp(a, axis=0) == 0):.0f}% of HRUs flat")
```

`100%` for `jh_coef` or `dday_slope` means the file was built with the bug.

## What it did to SandyRiver

Measured on the final base realization of `SandyRiver_pestcal_20261219_0918`:

| | January | July |
|---|---|---|
| `jh_coef` in the model (median over HRUs) | 0.0023 | 0.0023 |
| `jh_coef` in the source file | 0.0023 | 0.0060 |
| `dday_slope` in the model | 0.33 | 0.33 |
| `dday_slope` in the source file | 0.37 | 0.48 |

- **Potential ET.** Model PET was 12.6 in/yr over all HRUs (water years
  2009–2019), against 34.9 in/yr gridMET grass reference ET. Scaling the PET by
  the seasonal `jh_coef` curve gives about 38 in/yr, which matches the
  reference. The July `jh_coef` needed to match gridMET is 0.0061, and the
  source value is 0.0059.
- **AET.** Simulated AET was about half the AET calibration target in every
  gaged basin (for example 11.0 against 20.6 in/yr above 14138800). The target
  agrees with gridMET precipitation minus gage runoff (17–32 in/yr).
- **Compensation in calibration.** With too little ET, the calibration cut
  precipitation through `rain_cbh_adj`, mostly below 1. Model precipitation was
  4–14 in/yr below gridMET while streamflow volume stayed within 2–13%.
- **Radiation and snow.** `dday_slope`/`dday_intcp` drive `ddsolrad`, and
  `tmax_allsnow`/`tmax_allrain_offset` drive the rain/snow split, so radiation
  and snow were also affected. Winter radiation above 14138800 was 30–45% below
  gridMET. This was not quantified further.

Calibration diagnostics drawn from these runs should be rechecked after the
parameter files are rebuilt.

## The fix

New module `src/assist/nhf/param_csv.py`, function `read_param_csv(cfile, pdb, cname)`:

- **2 columns** (`id, value`): the value column, as before. For a monthly
  parameter this must hold `n * 12` values (month-major, the long layout).
- **13 columns** (`id` + 12 months), monthly parameters only: the 12 month
  columns, put in month order by their `_m01` ... `_m12` suffix, as an
  `(n, 12)` array.
- **Anything else raises `ParamCsvLayoutError`.** That includes a monthly
  parameter supplied with one value per HRU, which is exactly what produced
  the bug. The workflows do not catch this error, so a bad file stops the
  notebook instead of being skipped or broadcast.

All six read sites now call it: the parent and child parameter loops in each
of the three templates. Files changed:

- `src/assist/nhf/param_csv.py` (new)
- `tests/test_param_csv.py` (new): wide files keep all 12 months, month columns
  are reordered by suffix, long files read as before, one value per HRU for a
  monthly parameter is an error, wrong month columns and wrong column counts
  are errors.
- `src/workflow_templates/nhf/gf_params_parse.py`,
  `gf_params_parse_gf2r2.py`, `gf_params_parse_v1_1.py`
- oregon_recharge `notebooks/nhf/` copies of the three notebooks, edited
  directly. Before copies are in `notebooks/nhf/ipynb.bak/`.

Checked against the real 2026-12-02 source folder: all 17 wide files load as
`(16814, 12)`, and the five parameters with a curve in the source keep it (for
example `jh_coef` at OHM HRU 7295: January 0.0021, July 0.0058).

## What users need to do

1. Pull the change. Copies of the notebooks in other projects need the
   template change brought in, because opening a notebook only syncs when the
   jupytext pairing is set up for that project.
2. Re-run `gf_params_parse` (or the variant you use) for any model built from
   wide-layout source files, to rebuild its parameter file.
3. Re-run everything downstream that copies or derives from that parameter
   file. For PEST++ IES that means the pest notebooks from 00 or 01 onward,
   then a new calibration. The starting values, bounds and prior ensemble of
   the monthly parameters all come from it.
4. Treat results from calibrations built on affected parameter files as
   provisional, especially anything involving ET, precipitation multipliers,
   radiation or snow.

## Not changed

- The source CSV layouts. Both layouts stay valid.
- `adjmix_rain`, `cecn_coef` and `radmax` are constant across months in the
  2026-12-02 source files. Whether they should carry a seasonal curve is a
  question for the workflow that writes those files, not this reader.
