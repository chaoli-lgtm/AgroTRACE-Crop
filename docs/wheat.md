# Adapt the framework to winter wheat

Use the frozen potato network as a baseline, adapt its LAI prediction head and estimate grain yield with locally fitted wheat production and allocation models. The example uses the same 25 adaptation subsets as the study and three seeds per subset. Only numerical model parameters are packaged. Both field tables in the tutorial are generated from artificial inputs.

## Run an offline example

With the package installed, run `python examples/04_wheat.py` or open [04_wheat.ipynb](../notebooks/04_wheat.ipynb). The CPU implementation supports prediction, local head adaptation and production calibration without PyTorch.

```python
from agrotrace_crop import wheat

visits, weather = wheat.synthetic()
prediction = wheat.predict(visits, weather, scenario="S2")
print(prediction.dropna(subset=["grain_pred"]))
```

The default synthetic partition produces 49 rows for seven test plots. AGB is estimated at seven visits. Harvest index (HI) and grain yield are reported only at maturity. The scripts do not train on test outcomes.

## Prepare two independent trials

The optional LAI trial supplies measured labels for new head adaptation. The production trial supplies biomass and grain measurements for calibration. Keep the plots independent even when both trials come from one location.

| Table | Required fields | Meaning |
|---|---|---|
| Production visits | plot, date, split | One row per plot and date. Assign each plot to train or test for all visits. |
| Production visits | cultivar, drilled, seed_rate | Cultivar ID, 1 for drilled sowing or 0 for the comparison method, and seed rate in kg ha⁻¹. Within-plot values must be constant. |
| Both trials | blue, green, red, red_edge, nir | Reflectance fractions between 0 and 1 in the five study bands, in that spectral order. |
| Production visits | agb, grain | Aboveground dry biomass at each visit and dry grain yield at maturity, both in g m⁻². Leave grain blank at earlier visits. |
| Daily weather | date, par, tmean | Daily incident PAR in MJ m⁻² d⁻¹ and daily air temperature in °C, calculated as the average of minimum and maximum temperatures. |
| Optional LAI trial | plot, date, lai | Independent measured leaf area index in m² m⁻² paired with the five bands. |

Use one calendar per production trial. Weather begins at the emergence anchor with LAI set to zero and continues every day through maturity. Dates use YYYY-MM-DD. Each plot must have seven common visits in chronological order from seedling, jointing, heading and flowering through grain filling, grain ripening and maturity. These positions define the process phases. For another schedule, change the phase boundaries and senescence intervals and validate the result.

Training plots need observed AGB and grain. Leave test outcomes empty for prediction. For scoring, supply outcomes on all plots. The count of cultivars can vary. For reliable estimation, represent each test cultivar in calibration.

```python
import pandas as pd
from agrotrace_crop import wheat

visits = pd.read_csv("production.csv")
weather = pd.read_csv("weather.csv")
by_plot = wheat.predict(visits, weather, scenario="S2")
by_plot.to_csv("wheat_predictions.csv", index=False)
```

## Compare canopy inputs

**S1** uses the frozen joint potato MST-Net Pro network. **S2** replaces the prediction head with fitted wheat heads while retaining the encoder, the simulation-derived scales and the batch normalization moments. The three seeds are averaged within each calibration subset.

To estimate a new head, use independent field LAI labels. All dates for one plot stay within a single fold. For each repeat the routine permutes plot IDs, forms five test folds and draws ten remaining plots per fit. The default five repeats produce 25 sets of estimates. Each fit starts from the same potato checkpoint and uses 50 full-batch AdamW updates with smooth L1 loss, learning rate 0.0003 and weight decay 0.001.

```python
labels = pd.read_csv("lai_trial.csv")
heads, oof = wheat.adapt_local(labels, visits)
adapted = wheat.predict(visits, weather, lai=heads)
print(oof.groupby("repeat").size())
```

The first return value contains LAI predictions in the order of the supplied production table, with shape (subsets, rows). The second provides out-of-fold LAI predictions and measured values. An external LAI time series in the original row order can also be passed through `lai=`. Keep red and NIR reflectance available for the production model. Use the same canopy data and assignment rules for each comparison.

## How production differs from potato

- Aboveground biomass (AGB) supplies the denominator for wheat HI. Dry grain yield equals maturity AGB times HI.
- Shape-preserving interpolation gives daily LAI. The intercepted fraction is 1 − exp(−0.5 LAI). Accumulated intercepted PAR (AIPAR) is the unweighted cumulative sum of intercepted radiation.
- A temperature multiplier rises linearly from zero at 4 °C to one at 16 °C. The production model integrates temperature-weighted radiation in three phases ending at visits 2, 4 and 7. Nonnegative least squares fits a separate RUE for each phase.
- Visit-specific corrections use management, LAI, relative LAI decline, NDVI and NDRE. The two indices are recomputed from calibrated bands using NDVI = (NIR − red) / (NIR + red) and NDRE = (NIR − red edge) / (NIR + red edge). Any supplied index columns are ignored. An undefined ratio stops the calculation. The network itself receives only the five reflectances.
- The allocation predictors include final relative LAI decline and the changes in NDVI and NDRE from the fifth to the seventh visit, computed as visit 5 minus visit 7. The growth and allocation models are always calibrated with the same spectral definition.
- The log-HI regression uses cultivar, sowing method, seed rate, cultivar interactions, canopy changes and maturity AGB. The prediction step uses estimated AGB. Scaling, fitting and baseline HI estimation use calibration plots only.
- For a process ablation pass `dynamic_rue=False`, `dynamic_hi=False` or both. These retain the three baseline RUE coefficients or fixed HI, respectively.

The shipped heads were adapted to one winter wheat LAI trial. Process coefficients are refitted locally on each user-supplied calibration split. The cross-species test therefore measures adaptation with field observations.

## Evaluate transfer and sensitivity

```python
from agrotrace_crop import wheat

visits, weather = wheat.synthetic()
s1 = wheat.evaluate(visits, weather, scenario="S1", n_splits=1000)
s2 = wheat.evaluate(visits, weather, scenario="S2", n_splits=1000)
print(s2[["agb_rmse", "grain_r2", "grain_rmse"]].median())
print((s1.grain_rmse - s2.grain_rmse).quantile([0.25, 0.5, 0.75]))
impact = wheat.sensitivity(visits, weather, permutations=50)
print(impact[["scenario", "parameters", "aipar", "grain_rmse"]])
```

A single split uses the supplied labels. Multiple splits reassign all plots, reserving seven by default for each test. Split seeds begin at 3407. Use this option with fully labeled plots only. The 24-plot study used 17 calibration plots and seven test plots per split. Aggregate split scores by their median. Report average AIPAR across splits.

For S2, each head subset receives a separate process fit. The prediction API averages the resulting predictions for applications. The evaluation API averages the **scores** of the 25 fits within each split, which follows the paper. As a result, computing a score on the mean predictions can produce a different value. Similarly, mean predicted yield is the average of individual AGB × HI products.

The sensitivity routine diagnoses one supplied partition at a time. It holds the baseline S2 process coefficients fixed or refits them after each change.

| Input | Change | Question |
|---|---|---|
| S1 | Frozen potato LAI | How much does adaptation affect the result? |
| S2 | Adapted wheat LAI | What is the local reference score? |
| S3 | Training mean LAI at each visit | How informative is plot-specific leaf area? |
| S4 | Permute complete LAI trajectories within each partition | Does matching canopy history to the correct plot matter? |
| S5 | Scale LAI by ±10%, ±20% or ±30% | How sensitive are interception, production and yield to systematic errors? |

S4 holds other spectral features fixed. Its mean AIPAR should remain unchanged within each partition. Compare grain RMSE before and after shuffling to assess the contribution of matching LAI to the correct plot. The sensitivity experiment measures model response. The yield trial has no independent AIPAR observations.

## Repeat the plot-level comparison

Run `python examples/08_wheat_repeated.py --shuffle-all` for a quick synthetic trial. For the full partition and permutation counts, use

```sh
python examples/08_wheat_repeated.py --full --shuffle-all --visits production.csv --weather weather.csv
```

This fits the process model independently for 25 adaptation subsets, each with 1,000 whole-plot partitions and 50 exchanges per partition. Supply observed AGB at all visits and grain at maturity on every plot. IDs are sorted before split generation. Use the same ID types and plot order across experiments when reproducing a preassigned split. The default test size is seven plots. Each exchange stays within its training or test partition. The optional joint arm moves LAI, NDVI and NDRE together. The full calculation can take substantially longer than the example.

## Verification scope

The release uses standard NDRE for every wheat workflow. This produced median grain R² of 0.863 and RMSE of 19.72 g m⁻² over the 1,000 original whole-plot splits. See [the numerical record](validation-wheat.md). The LAI adaptation measurements and prediction heads are independent of this choice.

Use `wheat.spectral_features(visits)` to audit both indices. The desktop and CLI export `wheat_features.csv` and `wheat_settings.json`. Check them before comparing runs. For an explicit legacy comparison only, set `auxiliary="nir"` in predict, evaluate or sensitivity, or use `--auxiliary nir`. This switches the second signal and its late decline to NIR reflectance. Keep all other settings and data splits fixed. Report which feature set you used.

