# Winter wheat verification

## Independent LAI and production trials

The LAI experiment provided 256 observations on 32 plots. Five repeats of fivefold adaptation gave 1,280 held-out LAI predictions. Maximum absolute deviation from the study calculation was below 0.000003 m² m⁻². S2 mean LAI R², RMSE and MAE were 0.290, 1.075 and 0.859. The separate trial provided 168 aboveground dry biomass (AGB) measurements on 24 plots with grain measurements at maturity. Only aggregate summaries and fitted parameters are distributed.

## Spectral inputs

The release recalculates NDVI = (NIR − red) / (NIR + red) and NDRE = (NIR − red edge) / (NIR + red edge) from the five calibrated reflectances. Standard NDRE ranged from 0.1519 to 0.5173 in the production trial. These inputs affect the visit-specific production adjustment and the decline terms used to estimate HI. LAI retrieval and accumulated interception do not depend on this choice.

An earlier worksheet column labeled NDRE was numerically twice NIR reflectance at all 168 visits. Its contents are ignored. An optional legacy comparison uses NIR and adjusts the numerical stabilizer to preserve the original training-standardized feature. All current results below use recomputed NDRE.

## Repeated whole-plot evaluation

The same 1,000 partitions of 17 calibration plots and seven test plots were used. S2 scores were averaged over 25 adaptation subsets within each partition before taking medians. All wheat process coefficients were refitted for the new features.

| LAI input | AGB R² | AGB RMSE | Maturity AGB RMSE | HI RMSE | Grain R² | Grain RMSE | Grain MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 frozen | 0.967 | 120.14 | 113.31 | 0.0260 | 0.856 | 20.17 | 16.52 |
| S2 adapted | 0.968 | 117.78 | 113.84 | 0.0257 | 0.863 | 19.72 | 16.08 |

Dry mass errors are in g m⁻². HI is a fraction. Across four checks combining S1 or S2 with either signal, all 16 scoring fields on each partition agreed with the independent calculation within 0.0001. Standard NDRE gave lower S2 yield RMSE than the earlier signal in 487 of 1,000 splits. The choice of NDRE follows the spectral definition. The comparison does not establish a consistent accuracy gain.

## Plot-level LAI sensitivity

Complete LAI histories were exchanged within training and test groups separately, leaving NDVI and NDRE attached to their original plots. The same 50 permutations were used for all 25 S2 subsets. Across 1,000 splits, mean AIPAR stayed at 738.70 MJ m⁻². Refitting after shuffling raised median grain RMSE from 19.71645 to 22.30960 g m⁻² (+13.2%). The median paired increase was 2.63 g m⁻². S2 had lower error in 916 splits. Results describe resampling of one trial.

The interactive sensitivity function evaluates a single supplied partition. It uses five shuffles by default. A synthetic example or a single partition will produce different numbers.

