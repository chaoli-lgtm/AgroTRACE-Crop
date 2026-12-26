# Adapt AgroTRACE-Crop to a new crop

Start with [the worked notebook](../notebooks/05_custom_crop.ipynb). The maize-like profile and generated data are illustrations. This adapter takes LAI as input. Validate your LAI retrieval separately before interpreting differences in dry mass.

## 1. Define what you harvest

Use the same dry mass basis for calibration and testing. For grain, a common choice is aboveground dry mass including grain. For storage roots, include the harvested roots in total biomass. Keep all masses in g m⁻². The adapter estimates dry mass. Fresh yield requires a separate moisture conversion.

## 2. Prepare two tables per site and growing season

| Table | Required columns | Checks |
| --- | --- | --- |
| Visits | `plot`, `date`, `emergence`, `progress`, `lai` | Unique plot and date. One emergence date before all visits per plot. Nonnegative LAI and nondecreasing progress from 0 to 1. |
| Calibration visits | Also `observed_biomass`, `observed_harvest` | Positive biomass. Harvest can be missing at some visits. Supply valid harvest fractions at three or more distinct progress values. |
| Daily weather | `date`, `par` | One row daily from the day after emergence through the final visit. PAR in MJ m⁻² d⁻¹. |

Use YYYY-MM-DD dates. Define progress consistently from emergence to maturity using your crop calendar or phenological model. Keep all dates for the same plot together. Reserve a whole site or season if the goal is geographic or temporal transfer.

## 3. Fit and transfer a profile

```python
from dataclasses import replace
from agrotrace_crop import custom

visits, weather = custom.synthetic()
initial = replace(custom.Crop.load(), crop="Demo cereal",
                  mass_basis="aboveground dry biomass", harvested_organ="grain",
                  extinction=0.50, breaks=(0.30, 0.70), rue=(1.2, 1.5, 1.1))
profile = custom.calibrate(visits[visits.split == "train"], weather, initial)
profile.save("cereal.json")
held_out = visits.loc[visits.split == "test"].drop(
    columns=["observed_biomass", "observed_harvest"]
)
result = custom.predict(held_out, weather, custom.Crop.load("cereal.json"))
```

Extinction and phase boundaries stay fixed. Choose one RUE value per phase. Calibration fits nonnegative RUE coefficients to accumulated intercepted PAR by phase and a logistic HI curve to observed harvest fractions. If the fit lacks independent observations across phases, combine phases or collect additional visits. For another season, pass its own weather and visits to `predict` with the saved profile.

## 4. Replace one process at a time

Pass `production(frame, basis, crop)` or `allocation(frame, crop)` to `custom.predict` as keyword arguments. Each returns one value per visit in input order. The basis matrix contains cumulative intercepted PAR per phase. Production returns nonnegative dry mass and allocation returns HI in [0, 1]. The allocation function can access predicted `frame.biomass`.

Keep custom function code alongside your JSON. The built-in calibration fits only the default process equations. Fit alternative rules separately on training data, freeze them, then compare held-out biomass, HI and harvest using the [diagnostics guide](diagnostics.md).
