# Transfer to another region

## Decide which information is available

A retrieved LAI is a canopy input. Radiation conversion and allocation have separate coefficients. Choose the retrieval checkpoint and the process calibration independently.

| Intended use | LAI checkpoint | Potato process bank | Information used |
|---|---|---|---|
| New site outside the study | joint | shared | All available source calibration labels and Zhejiang process coefficients |
| Hebei LAI test | hebei | shared | Hebei LAI excluded |
| Chongqing LAI test | chongqing | shared with --exclude-roots where applicable | Chongqing LAI excluded |
| Zhejiang sample split | zhejiang | loo1 to loo6 for respective source experiment checks | 122 observations reserved for LAI scoring |

A regional checkpoint is named after the withheld LAI region. The simulation library was screened with unlabeled imagery including the study targets. Target field LAI was excluded in the respective regional tests. If an incoming sensor or crop differs markedly, review spectral coverage before relying on predictions.

## Run an unlabeled target

```sh
agrotrace templates --out inputs
agrotrace regional --input inputs/synthetic/regional_visits.csv --weather inputs/synthetic/regional_weather.csv --model hebei --out holdout
```

1. Replace the two CSVs with your own visits and weather using the [potato schema](potato.md). Each plot needs an emergence date and a full ordered series. The five bands are measured as reflectance fractions. Target biomass labels are ignored.
2. Inspect `spectral_coverage.json`. Compare spectral distances with your own reference domain. They describe support in reflectance space and do not provide prediction intervals.
3. Check `regional.csv` for LAI, intercepted PAR, RUE, HI and tuber dry mass. Review the last visit only for maturity predictions. Never interpret dry matter as fresh yield.
4. Keep target measurements separate for scoring. Record all target information used to select parameters, corrections and preprocessing. A shared canopy calendar may require observations from later visits. Use this workflow for retrospective estimation.

## Refit coefficients on a separate source

```sh
agrotrace fit-potato --input inputs/synthetic/potato_visits.csv --weather inputs/synthetic/potato_weather.csv --out source
agrotrace regional --input inputs/synthetic/regional_visits.csv --weather inputs/synthetic/regional_weather.csv --parameters source/fitted_potato.json --out transfer
agrotrace validate --input inputs/synthetic/validation_visits.csv --weather inputs/synthetic/validation_weather.csv --group experiment --out cv
```

The first command requires source LAI, total dry mass including roots and tuber observations. The second uses the stored JSON unchanged. The third refits the process model with one experiment withheld at a time. For region or season splits, add a `region` or `season` column, pass its name to `--group` and use unique experiment IDs. Supply independently retrieved LAI in the validation table. This command evaluates the process model only. For end-to-end transfer, also refit the LAI model on each source fold and freeze all decisions before scoring the withheld group.

## A stronger future test

Hold back the whole target site and season before any correction selection. Use disjoint plots for fitting and model choice. Score complete trajectories with the same dry matter definition. Document whether target imagery guided simulation screening. Report both total and tuber error and check whether the same component dominates across regions.

