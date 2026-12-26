# Diagnose errors in harvested dry mass

Run the [worked notebook](../notebooks/06_diagnostics.ipynb) to compare potato formulations and trace the error in a biomass × HI model. All example data are synthetic.

## Prepare paired observations

Add `observed_biomass` and `observed_tuber` to potato visits in g m⁻². For tuber evaluation, use positive total biomass and tuber mass between zero and that total. Mark ineligible rows with Boolean `tuber_eligible=False` or leave missing tuber observations empty. Keep these visits for canopy reconstruction. To test LAI, add `reference_lai` from independent measurements.

```python
from agrotrace_crop import potato
from agrotrace_crop.diagnostics import ablation, potato_diagnostics

visits, weather = potato.synthetic()
visits["reference_lai"] = 0.90 * visits.lai  # Artificial perturbation for this example
runs = ablation(visits, weather)
summary, terms = potato_diagnostics(visits, weather)
print(runs.pivot(index="model", columns="target", values="rmse"))
print(summary[["selection", "scenario", "n", "rmse", "reduction_pct"]])
```

## Compare formulations and substitutions

In `DD`, `CC`, `DC` and `CD`, the first letter describes RUE and the second HI. D means dynamic and C means constant. The omission runs remove one correction from DD at a time. S denotes senescence, R photothermal load and G canopy expansion. Equal scores can occur when a correction has little or no effect on the supplied examples.

| Potato scenario | Calculation |
| --- | --- |
| S1 | Full model |
| S2 | Rerun with reference LAI on complete plots, retaining the original root share |
| S3 | Observed biomass × predicted HI |
| S4 | Predicted biomass × observed HI |
| S5 | S2 biomass × observed HI |

The `all` comparison uses S1, S3 and S4 on eligible rows. The `matched` comparison includes all five scenarios only for experiment and plot combinations with complete reference LAI. Use the S1 baseline within the same selection. A positive `reduction_pct` means lower RMSE. A zero baseline makes the percentage undefined. Substitutions can affect shared inputs, so their reductions should not be added. Wheat uses its own scenario definitions.

## Check signed errors for any crop

Call `decompose(observed_biomass, observed_hi, predicted_biomass, predicted_hi)` on aligned vectors. For observed biomass B, observed HI H and errors defined as predicted minus observed, harvest error is H ΔB + B ΔH + ΔB ΔH. These terms sum to each record's signed error. Their means sum to bias. The `opposing` flag identifies opposite signs in the first two terms.

Use `scores(observed, predicted)` for RMSE, bias, MAE, R² and NRMSE. NRMSE divides RMSE by the observed range. R² and NRMSE are undefined for a constant observed series. Inspect both bias and RMSE because signed errors may cancel.
