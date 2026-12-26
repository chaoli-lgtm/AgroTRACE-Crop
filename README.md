# AgroTRACE-Crop

**Regional transfer of UAV crop models · Winter wheat adaptation · New crop development**

Can a canopy model trained in one environment estimate underground potato biomass in another? AgroTRACE-Crop connects five reflectances to leaf area index (LAI), intercepted radiation, dry matter production and allocation. The intermediate quantities remain available for checking where an estimate changes. A separate winter wheat workflow shows how to adapt the canopy model and replace the production and allocation equations.

**Version 1.0.0** · Python 3.10+ · Windows x64 desktop and portable editions · Offline inference

## Run the first example

**Windows.** Install the x64 MSI for your account and open **AgroTRACE-Crop** in the Start menu. Alternatively, extract the entire portable ZIP and double-click `AgroTRACE-Crop.exe`. Choose **Run the complete offline demo**, then **Run workflow** and **Open results**. The runtime and model parameters are included. See the [Windows guide](docs/windows.md).

**Python.** From the extracted source directory in a Python environment, run

```sh
python -m pip install .
python -m agrotrace_crop demo --out demo
```

For the release wheel, use `python -m pip install agrotrace_crop-1.0.0-py3-none-any.whl`. Initial Python installation requires the dependencies or access to a package index. The Windows editions already contain these dependencies.

Read `demo/regional.csv` for the canopy-to-tuber calculation, `demo/wheat_comparison.csv` for frozen and adapted wheat predictions, and `demo/maps/tuber.tif` in a GIS. The demo uses artificial trials. All results are written locally.

## Choose a workflow

| Question | Guide | Script | Notebook |
|---|---|---|---|
| How is LAI estimated without target LAI labels? | [MST-Net Pro](docs/retrieval.md) | [01](examples/01_lai.py) | [01](notebooks/01_lai.ipynb) |
| How are radiation and dry matter linked? | [Potato process model](docs/potato.md) | [02](examples/02_potato.py) | [02](notebooks/02_potato.ipynb) |
| How can a whole region be held out? | [Regional transfer](docs/transfer.md) | [03](examples/03_regional_transfer.py) | [03](notebooks/03_regional_transfer.ipynb) |
| What must change for winter wheat? | [Wheat adaptation](docs/wheat.md) | [04](examples/04_wheat.py) | [04](notebooks/04_wheat.ipynb) |
| How can I implement a different crop? | [Custom crop](docs/custom-crop.md) | [05](examples/05_custom_crop.py) | [05](notebooks/05_custom_crop.ipynb) |
| Does production or allocation dominate error? | [Diagnostics](docs/diagnostics.md) | [06](examples/06_diagnostics.py) | [06](notebooks/06_diagnostics.ipynb) |
| Can I map a registered flight series? | [GeoTIFF mapping](docs/mapping.md) | [07](examples/07_mapping.py) | [07](notebooks/07_mapping.ipynb) |

For a repeated whole-plot test, run [08_wheat_repeated.py](examples/08_wheat_repeated.py) with the synthetic defaults first. The [wheat guide](docs/wheat.md) explains how to use 1,000 splits and 50 permutations with your own observations.

## What the package contains

1. **Leaf area.** Five reflectance fractions are passed through PROSAIL-pretrained MST-Net Pro. A residual CNN and Transformer exchange band features and are combined by channel gating. Three fitted seeds are averaged. Choose the checkpoint according to the labels withheld.
2. **Potato production and allocation.** Daily radiation interception is accumulated between visits. Radiation use efficiency (RUE) responds to canopy senescence, photothermal load and canopy expansion. Three logistic harvest index (HI) estimates are averaged. Tuber dry mass equals total dry mass times HI.
3. **Transfer and diagnosis.** Keep source coefficients fixed or implement whole-group validation. Compare constant and dynamic process terms, remove RUE corrections and use matched substitutions to trace errors.
4. **Crop adaptation.** Compare frozen potato LAI with wheat head adaptation and fit wheat-specific production and allocation on training plots. NDVI and standard NDRE are computed directly from the calibrated bands. The optional legacy comparison uses NIR in place of NDRE. A separate maize example implements an editable profile and replaceable functions. Its coefficients are illustrative.

## Use your own data

```sh
agrotrace templates --out inputs
agrotrace regional --input inputs/synthetic/regional_visits.csv --weather inputs/synthetic/regional_weather.csv --model joint --out trial
agrotrace wheat --input inputs/synthetic/wheat_visits.csv --weather inputs/synthetic/wheat_weather.csv --scenario S2 --out cereal
agrotrace custom --input inputs/synthetic/custom_visits.csv --weather inputs/synthetic/custom_weather.csv --profile inputs/maize.json --fit --out custom
```

Inspect `inputs/synthetic` before filling the empty CSVs in `inputs/templates`. Use ISO dates, reflectance fractions, daily incident PAR in MJ m⁻² d⁻¹ and dry mass in g m⁻². Use a new output directory per CLI run. Get command options with `agrotrace --help` or `agrotrace regional --help`.

## Evidence and scope

The [validation record](docs/validation.md) and [wheat checks](docs/validation-wheat.md) report agreement with the paper calculations. Unlabeled target spectra informed simulation selection. Exps. 7 and 9 were excluded from both potato process fitting and correction selection. Exps. 8 and 10-14 contributed to correction selection. Wheat required crop-specific calibration. Check local performance before extending these results to other environments.

The [data statement](DATA_AVAILABILITY.md) distinguishes the public summary workbook, fitted parameters and artificial examples. Plot records and source imagery are excluded. The examples reproduce the workflow. Exact field scores require authorized access to the study observations.

## Develop and test

```sh
python -m pip install -e ".[tutorials]"
python -m unittest discover -s tests -v
jupyter lab notebooks
```

Use the [optional training environment](docs/training-environment.md) for network retraining or new PROSAIL simulations. CPU inference, wheat head fitting and process calibration work with the base dependencies. See [Windows build instructions](packaging/windows/README.md) and [contributing](CONTRIBUTING.md).

## Citation and license

Cite **AgroTRACE-Crop, version 1.0.0** using [CITATION.cff](CITATION.cff) and the accompanying regional transfer study when reporting results. The earlier potato framework is described in [Li et al. (2026)](https://doi.org/10.1016/j.plaphe.2026.100307). See [LICENSE](LICENSE) for the code and [data availability](DATA_AVAILABILITY.md) for study materials.

