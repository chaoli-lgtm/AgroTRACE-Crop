# Transfer a potato model to a new region

Run these scripts from the installed project's root.

```sh
python examples/02_potato.py
python examples/03_regional_transfer.py
```

The first follows one artificial crop through five visits and shows how the process terms affect final tuber mass. The second holds out an entire synthetic region, retrieves LAI from five bands and compares two choices of source coefficients. Synthetic labels are noisy model outputs. Scores from these examples are software checks and have no field validation value.

## Prepare the two tables

Use one `experiment` ID per site and season with a common weather series. Use the same ID type in both files. All quantities are per unit ground area unless indicated.

| Visit column | Meaning |
|---|---|
| `experiment`, `plot` | Identifiers. Each combination has a single emergence date. |
| `date`, `emergence` | ISO dates, e.g. 2040-03-01. Each visit follows emergence. |
| `stage` | VG, TI, TB, M for vegetative growth, tuber initiation, bulking and maturation. Use TB I and TB II for two bulking visits. One TI is required per plot. |
| `lai` | Retrieved leaf area index, m²/m². |
| `nir` | Reflectance at 840 nm in [0, 1]. |
| `thermal_time` | Optional accumulated degree days from emergence. Takes precedence over daily temperatures. |
| `tuber_eligible` | Optional boolean or 0/1. False masks HI and tuber estimates while retaining the visit for production. |
| `observed_biomass`, `observed_tuber` | For fitting or evaluation only. Whole-plant and tuber dry mass in g/m². |

Weather needs one row per `experiment` and `date`, from the day after emergence through the final visit inclusive. Supply `par` as daily incident photosynthetically active radiation in MJ/m²/day. When `thermal_time` is absent, `tmin` and `tmax` in °C provide daily degree days as max(0, (tmin + tmax) / 2). To use a different local thermal convention, supply its accumulated values explicitly and validate the coefficients on that scale.

## Apply frozen models

```python
import pandas as pd
from agrotrace_crop.potato import predict
from agrotrace_crop.retrieval import predict_lai

v = pd.read_csv("visits.csv")
w = pd.read_csv("weather.csv")
bands = ["blue", "green", "red", "red_edge", "nir"]
v["lai"] = predict_lai(v[bands].to_numpy(), model="joint")
out = predict(v, w, parameters="shared")
out.to_csv("predictions.csv", index=False)
```

Use reflectance fractions at 450, 560, 650, 730 and 840 nm in that order. Check calibration and spectra if retrieved LAI is negative. If LAI is already available, skip the retrieval step. Keep all plots of the same experiment together for each run. HI uses each plot's deviation from the date-specific experiment mean. Splitting one experiment across arbitrary batches changes that mean.

The two choices are independent. `model` selects the LAI network and `parameters` selects the production and allocation coefficients. For a new site, `joint` and `shared` are starting points. For a held-out study region, use the LAI checkpoint specifically trained without its measured LAI. Unlabeled regional spectra informed the PROSAIL sample selection.

| Study task | Process parameters | Protocol |
|---|---|---|
| Zhejiang, Exps. 1-6 | `loo1` through `loo6` | Use the matching bank for each withheld experiment. |
| Zhejiang, Exp. 7 | `shared` | Transfer across seasons. |
| Hebei, Exps. 8-9 | `shared` | Use `model="hebei"`. Set `tuber_eligible=False` at VG for matched evaluation. |
| Chongqing, Exps. 10-14 | `shared` | Use `model="chongqing"` and `exclude_roots=True` for totals excluding roots. |

Shared process coefficients were fitted on Zhejiang Exps. 1-6. Exps. 8 and 10-14 informed the choice of RUE corrections. Only Exps. 7 and 9 were excluded from both process fitting and correction selection. Keep a new validation region out of all model choices, including correction selection, for a fully independent transfer test.

## Read the output and run controlled comparisons

1. PCHIP interpolation anchors LAI at zero at emergence. Daily intercepted PAR is PAR × (1 − exp(−0.5 × LAI)). `interval_ipar` and `aipar` are the interval and accumulated sums in MJ/m². Interpolation uses the supplied visit history. A retrospective map using future visits cannot be interpreted as an earlier forecast.
2. `rue_base` and `rue` are baseline and corrected conversion efficiencies in g/MJ. `senescence` (S) tracks canopy and NIR decline in warm, bright intervals. `photothermal_load` (R) combines thermal exposure with light per leaf area. `expansion` (G) captures growth after TI. The correction multiplies baseline RUE by exp(−2S) × (1 + 0.5G) / (1 + 0.375R) and clamps the result to [0, 6].
3. `biomass` sums the products of interval interception and RUE. `hi` combines three logistic responses to phenology and canopy development. `tuber` equals biomass × HI. Both mass outputs are **dry matter in g/m²**. Multiply by 0.01 for t/ha of dry matter. A fresh yield conversion requires measured dry matter content.
4. `exclude_roots=True` uses a frozen six-donor estimate of the root fraction of vegetative mass. The denominator and HI change together, preserving tuber mass. For paired LAI substitutions, carry the baseline `root_share` column into the alternate visit table to hold this adjustment fixed.

In `predict`, `configuration` is one of CC, DC, CD or DD. The first letter controls RUE and the second controls HI. D means dynamic and C means constant. DD is the default. To omit senescence alone, call `predict(v, w, modules="RG")`. An empty string removes all three RUE corrections. Keep the dates, calibrated parameters, organ definitions and scoring mask fixed across comparisons.

## Calibrate on a source region

```python
import json
from pathlib import Path
from agrotrace_crop.potato import calibrate, predict, synthetic

source, weather = synthetic("temperate")
params = calibrate(source, weather)
Path("source.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
target, local_weather = synthetic("highland", seed=542)
target = target.drop(columns=["observed_biomass", "observed_tuber"])
out = predict(target, local_weather, parameters=params)
```

Fit on whole-plant totals including roots. Missing tuber values can be NaN. Baseline RUE and three HI curves are fitted with bounded least squares, balanced experiments and extra maturity weight. Experiment offsets are discarded for deployment. Source distributions set the heat and light thresholds. The S, R and G multipliers remain fixed. To evaluate transfer, repeat by source split, score only withheld data and report the site and season represented by each split. See [spatial mapping](mapping.md) for co-registered images.

