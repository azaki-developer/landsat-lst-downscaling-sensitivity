# Training-Scale Sensitivity Analysis: LST Downscaling in Google Earth Engine

---

> **Version 2.0.0 (2 December 2026) corrects the dry-day filter of version 1.0.0** (each acquisition day was
> checked against the next day's precipitation instead of the previous day's). It also drops Landsat scenes
> with no clear pixel in the study area and reads frozen samples, so Table S1 is exactly repeatable.
> The values in Table S1 of the published paper were produced with v1.0.0, so version 2.0.0 gives different values.
> The author apologizes for this error. Paper: Zaki, A. (2026). Downscaling Landsat LST to 10 m in Google Earth Engine: assessing SAR contribution and reducing spatial artifacts using Sentinel-1 and Sentinel-2 in Warsaw. Advances in Space Research, 78(5), 4183-4200. https://doi.org/10.1016/j.asr.2026.07.004

## Purpose

This script is a modified version of the main LST downscaling framework, used specifically for the training-scale sensitivity analysis reported in **Supplementary Material S1** (Table S1) of the paper above.

The analysis tests whether the choice of 300 m as the training scale meaningfully affects model performance, by comparing results at 150 m and 300 m under identical conditions.

---

## What is different from the main script

Three changes were made relative to the main archived script (`landsat-lst-downscaling-10m`):

| Change | Location | Purpose |
|---|---|---|
| Added `MAX_EVAL = 2000` | Section 3 (Parameters) | Caps sample size so both scales use the same number of training/test points for a fair comparison |
| Added `sampleStack` reproject | Section 10.5 | Pins the coarse projection before sampling to avoid GEE memory errors at non-300 m scales |
| Added `.limit(MAX_EVAL)` to split | Section 10.5 | Applies the sample cap after random column assignment |

> **Important:** The absolute RMSE values from this sensitivity script are higher than those in the main Table 3 of the paper, because the sample size here (~2,000) is smaller than in the main run (~6,000). Table S1 should only be read as a within-test comparison between the two scales, not as a comparison against the main results.

---

## How to reproduce Table S1

### Step 1 — Open in Google Earth Engine

Go to [code.earthengine.google.com](https://code.earthengine.google.com) and paste the script, or import it directly.

### Step 2 — Run at 150 m

In Section 3, set:
```javascript
var COARSE_SCALE = 150;
```
Run the script for all years (`YEARS = [2021, 2022, 2023, 2024, 2025]`). Record the test RMSE, MAE, R², and ΔRMSE for each year from the console.

### Step 3 — Run at 300 m

Change to:
```javascript
var COARSE_SCALE = 300;
```
Run again. Record the same metrics.

Keep all other parameters identical between both runs. The key fixed settings are:

```javascript
var ALGORITHM            = 'RF';
var ABLATION_OPTICAL_ONLY = false;   // full model (optical + SAR)
var INDEX_STRATEGY       = 'NATIVE_20M';
var MAX_EVAL             = 2000;
var SEED                 = 0;
var RF_NUMBER_OF_TREES   = 500;
var RF_VARIABLES_PER_SPLIT = 6;
```

### Step 4 — Why 600 m was not tested

Aggregating the 10 m predictor bands to 600 m requires (600/10)² = 3,600 input pixels per output cell. This exceeds the `maxPixels: 1024` setting retained for reproducibility with the main script. The 600 m scale therefore cannot be evaluated cleanly under these settings.

---

## Frozen samples (version 2.0.0)

With `SAMPLE_MODE = 'FROZEN'` the script reads `lst_sens_sample_NATIVE_20M_150m_<year>` and
`lst_sens_sample_NATIVE_20M_300m_<year>` from `SAMPLE_ASSET_ROOT`. The 2,000-pixel subset is a random subset
of the stored sample. If these assets cannot be read from your account, contact the author or rebuild them
with `SAMPLE_MODE = 'EXPORT'` after setting `SAMPLE_ASSET_ROOT` to your own project.

## Automatic self-test (version 2.0.0)

`SELF_TEST = true` (the default) adds PASS or FAIL lines to the Console. The checks do not change any result.

- **[A] Dry-day rule** (always runs, any study area): five synthetic days (dry, wet, dry, dry, dry). Only days 4
  and 5 may pass the previous-day rule. A next-day join (the error in v1.0.0) returns days 3 and 4 and prints FAIL.
- **[C] Model results** (published settings only, otherwise SKIPPED): test RMSE per year for the current
  `COARSE_SCALE` (150 m or 300 m), against the values of v2.0.0 (tolerance 0.0006 °C).

Expected output with the default settings (300 m; one [C] line per year):

```
SELF-TEST [A] dry-day rule uses the previous day: PASS
SELF-TEST [C] 300 m 2021: PASS - test RMSE 2.1819 (expected 2.182)
```

[C] reads the stored samples, so it checks the model stage only. The scene selection is checked by [A] here and
by [A] and [B] in the main script.

## Required GEE assets

These are the same assets used by the main script (Warsaw case study):

| Asset | Path |
|---|---|
| Study boundary | `projects/ee-abdurrahmanzaki20/assets/warsaw` |
| Precipitation data | `projects/ee-abdurrahmanzaki20/assets/waw_precipitation` |

Both assets are public. Precipitation source: Institute of Meteorology and Water Management - National
Research Institute (IMGW-PIB), https://danepubliczne.imgw.pl, Warszawa-Okęcie synoptic station. The IMGW-PIB
data were processed (6-hour totals summed to daily totals, 00-24 UTC).

To adapt for another study area, replace these assets and adjust the `aoi` rectangle, `YEARS`, and season months as described in the HOW TO ADAPT section at the top of the script.

---

## Satellite data sources (all accessed via GEE)

| Data | GEE collection ID |
|---|---|
| Landsat 8 Collection 2 Level 2 | `LANDSAT/LC08/C02/T1_L2` |
| Landsat 9 Collection 2 Level 2 | `LANDSAT/LC09/C02/T1_L2` |
| Sentinel-2 Level-2A | `COPERNICUS/S2_SR_HARMONIZED` |
| Sentinel-1 GRD | `COPERNICUS/S1_GRD` |


## License

MIT License. See `LICENSE` file.

---

## Contact

Abdurrahman Zaki
Department of Geoinformation, Adam Mickiewicz University, Poznań, Poland
abdzak@amu.edu.pl | abdurrahman.zaki20@pwk.undip.ac.id

---

## Changelog

### v2.0.0 (2 December 2026)
- Bug fix: dry-day filter uses the previous day's precipitation (`advance(1, 'day')`).
- Landsat scenes with no clear pixel in the study area are dropped (`MIN_CLEAR_PIXELS_AOI`).
- Frozen samples (`SAMPLE_MODE`) with stored split columns and a pixel key from the projected coordinates; optional repeated splits (`PRINT_REPEATED_SPLITS`).
- Self-test (`SELF_TEST`): [A] dry-day rule, [C] Table S1 test RMSE.
- Bug fix in the ERA5-Land option (`USE_LOCAL_PRECIP = false`, not used for the Warsaw results): the daily total is now the accumulated `total_precipitation` at 00 UTC of the next day. Version 1.0.0 summed the 24 accumulated hourly values, which overstated daily precipitation several-fold.

### v1.0.0 (May 2026)
- Version archived with the paper.
