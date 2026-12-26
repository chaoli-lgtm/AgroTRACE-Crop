# LAI retrieval and regional transfer

Use the Windows build or the base Python package for inference and prediction-head adaptation. The terminal example is `python examples/01_lai.py`. For an interactive exercise, open [01_lai.ipynb](../notebooks/01_lai.ipynb). Network training and new PROSAIL simulations require the optional training environment.

## 1. Select the right source

Each entry uses one numerical state per seed (3407, 3408 and 3409). Prediction averages LAI across the three seeds before calculating accuracy. Checkpoint names identify the evaluation domain.

| Checkpoint | Field calibration records | Evaluation use |
|---|---|---|
| `zhejiang` | 286 from Zhejiang | Within-region sample split, 122 reserved observations |
| `hebei` | 286 from Zhejiang and 93 from Chongqing | All 120 labeled Hebei records withheld |
| `chongqing` | 286 from Zhejiang and 120 from Hebei | All 93 labeled Chongqing records withheld |
| `joint` | 499 from the three regions | Starting point for new crops and regions, including winter wheat |
| `pretrained` | No field labels | Simulation-trained MST-Net backbone for fine-tuning |

The shared 30,000-pair library used unlabeled target spectra for screening. The regional results demonstrate transfer without **local LAI labels**. Testing a previously unseen region requires excluding its imagery from simulation selection as well as its labels from training. The supplied joint model includes labels from Hebei and Chongqing and cannot serve as a held-out model for those regions.

The five reflectance fractions must follow 450, 560, 650, 730 and 840 nm. Use calibrated reflectance in [0, 1], never raw digital counts or percentages. Check sensor response functions before substituting another instrument. Predictions are in m² m⁻² and are not clipped.

```python
import numpy as np
from agrotrace_crop.retrieval import predict_lai, simulation, spectral_coverage

x = np.array([[.042, .073, .049, .192, .281],
              [.028, .054, .031, .209, .388]])
reference, _ = simulation()
print(spectral_coverage(reference, x))
print(predict_lai(x, model="hebei"))  # approximately 1.423 and 3.788
```

The coverage check reports the fraction inside all five band ranges. It also gives the median and 95th percentile of Euclidean distances to the nearest reference spectrum after dividing each band by its reference standard deviation. Compare target and source samples using the same reference library. Coverage is a diagnostic and cannot establish accuracy by itself.

## 2. Adapt to a small labeled target sample

Split by whole plot for a new field. For transfer to a different environment, hold out complete regions or seasons before selecting calibration settings. Keep each plot's visits together. The following example uses artificial values only.

```python
from agrotrace_crop.retrieval import adapt_head

# Ten artificial calibration plots, two visits per plot.
rng = np.random.default_rng(12)
calibration_x = np.tile(x, (10, 1)) * rng.uniform(.95, 1.05, (20, 5))
calibration_y = np.tile([1.1, 3.8], 10) + rng.normal(0, .1, 20)
new_x = np.array([[.029, .063, .042, .245, .392]])

frozen = predict_lai(new_x, model="joint")
states = adapt_head(calibration_x, calibration_y, model="joint")
adapted = predict_lai(new_x, model=states)
print(frozen, adapted)
```

The wheat S2 procedure uses a fixed 256-dimensional representation and fits the regression head separately for each seed. The default is 50 full-batch AdamW updates with Smooth L1 loss, learning rate 0.0003 and weight decay 0.001. Dropout stays off and batch normalization uses the source moments. The NumPy implementation differentiates the head directly. Adaptation leaves the original files unchanged.

For persistence, save numerical arrays only. Each file includes the backbone, head and normalization parameters.

```python
for i, state in enumerate(states):
    np.savez_compressed(f"adapted_{i}.npz", **state)
restored = []
for i in range(3):
    with np.load(f"adapted_{i}.npz", allow_pickle=False) as f:
        restored.append(dict(f))
np.testing.assert_allclose(adapted, predict_lai(new_x, restored))
```

## 3. Generate a new simulation library

Install the source package with `python -m pip install ".[training]"` in a separate Python environment. For the included library, call `simulation()` without installing these extras. It contains synthetic reflectance and simulated LAI only.

The optional generator implements the study's PROSPECT-5 and 4SAIL workflow. The full settings use Latin hypercube designs for 10,000 potato, 10,000 wheat and 40,000 extended candidates. Mean reflectance uses inclusive windows of ±16 nm in the four visible and red-edge bands and ±26 nm in the NIR. The diffuse fraction weights HDR and the remaining fraction weights SDR. `BOUNDS` and `PARAMETERS` expose the exact ranges and their order.

The selection retains the potato set and samples 6,500 screened spectra from each auxiliary pool. It fills the 7,000 remaining places first with neighbors of individual target spectra, then by proximity to the nearest target. Screening ceilings for the five bands are 0.11, 0.24, 0.17, 0.52 and 0.72. Distances here use **target** standard deviations. Keep the target sample spectrally diverse. No field LAI is used in this step.

```python
from agrotrace_crop.retrieval.prosail import build_lut

# Small execution check. Use real, unlabeled spectra from the intended domain
# for a new training library. The two illustrative rows here are only a demo.
sim_x, sim_y = build_lut(x, sizes=(8, 50, 60), random_per_pool=5, extra=8)
assert sim_x.shape == (26, 5)
# Full study allocation with your own spectra:
# sim_x, sim_y = build_lut(unlabeled_spectra)
```

For a new crop, pass `scenarios=(crop_bounds, "wheat", "extended")`. Supply lower and upper arrays in `PARAMETERS` order. Confirm the target band definitions, adjust screening ceilings when justified, and evaluate on untouched test plots. A new library changes the scaling and requires new pretraining.

## 4. Train a new backbone or refit a released one

MST-Net Pro introduces the projected first CNN block into the Transformer. Attention weights pool both streams. A skip projection uses local CNN features and mean Transformer outputs. The complementary gate scales these streams by 1 + g and 1 − g. The bridge, skip and final gate layer start at zero when loading the pretrained backbone.

```python
from agrotrace_crop.retrieval import load_state
from agrotrace_crop.retrieval.training import select_and_refit, save_state

# Exclude the final two artificial calibration plots for setting selection only.
inner_validation = np.repeat(np.arange(10) >= 8, 2)
trained = []
for seed in (3407, 3408, 3409):
    backbone = load_state("pretrained", seed)
    fitted, settings = select_and_refit(
        calibration_x, calibration_y, inner_validation, backbone,
        seed=seed, max_epochs=1,
    )
    trained.append(fitted)
    print(seed, settings)
print(predict_lai(new_x, trained))
```

One epoch checks execution only. Omit `max_epochs=1` for the full six-setting search with up to 300 epochs per candidate. Selection uses validation RMSE for the base network. The winning epoch count and optimizer settings are then applied to the full MST-Net Pro using all calibration records. The final test group is excluded throughout.

To replace the supplied backbone, call `pretrain(sim_x, sim_y, seed=seed, epochs=60)` from `agrotrace_crop.retrieval.training` after generating the full library. Pretraining uses batches of 128, learning rate 0.001, Huber loss, Gaussian perturbations and random single-band masking. Use `finetune` if the training settings are already fixed. The PyTorch class accepts `base`, `cross`, `gate` and `pro` modes for architectural comparisons. Evaluate partial ablations directly in PyTorch. The NumPy predictor supports the base and full Pro paths.

## 5. Validation scope

Numerical replay compared the three regional ensembles against the archived CPU predictions for 335 held-out potato records. Maximum absolute deviation was below 0.000002 LAI. Winter wheat checks covered the frozen baseline and 25 adapted heads per seed, including 168 observations from the separate yield trial. Differences stayed below 0.000003 LAI. These are implementation checks, not new model accuracy estimates. All test inputs distributed in the project are synthetic. Original study records remain outside this release.

