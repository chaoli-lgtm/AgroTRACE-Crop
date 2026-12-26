# Model verification and scope

These values are aggregate comparisons with the final study calculations on authorized inputs. The example CSVs and artificial images are independent of those inputs.

## LAI retrieval

| Evaluation | Number scored | RMSE (m² m⁻²) |
|---|---:|---:|
| Zhejiang sample split | 122 | 0.402410 |
| Hebei held out | 120 | 0.294563 |
| Chongqing held out | 93 | 0.479054 |

The largest absolute deviation of the CPU prediction from the archived network output was below 0.000002 m² m⁻². One complete Hebei refit with seed 3407, using the selected 23 epochs, reproduced the stored model parameters. The bundled 30,000 simulated reflectance and LAI pairs were checked against the selected library. New pretraining was smoke tested for one epoch. The distributed checkpoints retain the original training.

## Potato dry mass

Predictions were compared across 1,078 total dry mass and 988 paired tuber observations. Absolute differences were below 0.000000001 g m⁻² for the checked process calculations, including the four RUE and HI combinations, correction omissions and matched LAI substitutions. The fitted shared parameters and six leave-one-experiment-out banks were also checked by refitting. These checks establish numerical agreement with the study implementation.

| Transfer group | Constant RUE and HI RMSE | Dynamic RUE and HI RMSE | Dynamic R² |
|---|---:|---:|---:|
| Zhejiang, Exp. 7 | 168.20 | 55.08 | 0.857 |
| Hebei, Exp. 8 | 208.73 | 112.07 | 0.893 |
| Hebei, Exp. 9 | 267.95 | 83.66 | 0.815 |
| Chongqing, Exps. 10-14 | 116.95 | 68.03 | 0.817 |

RMSE is expressed in g m⁻². Process coefficients were calibrated in Zhejiang, Exps. 1-6. Exps. 8 and 10-14 informed selection of the RUE corrections. Only Exps. 7 and 9 were withheld from both process fitting and correction selection. In Chongqing the dynamic RUE and constant HI combination performed better than the fully dynamic combination.

## Winter wheat and further crops

See the [winter wheat validation](validation-wheat.md) for recalibration, permutation and production checks with standard NDRE. The wheat LAI network uses the five reflectance bands directly. NDVI and NDRE are calculated only for the wheat process terms.

The wheat production test used one season. The maize profile demonstrates how to add a crop. No maize field performance is claimed. Map fixtures have artificial spatial coordinates and test conservation of georeferencing and no-data masks.

