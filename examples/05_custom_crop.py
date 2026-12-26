"""Calibrate an illustrative cereal and then change its allocation rule."""
import numpy as np
from agrotrace_crop import custom
from agrotrace_crop.diagnostics import scores

v, w = custom.synthetic()
train = v[v.split == "train"]
test = v[v.split == "test"]
assert set(train["plot"]).isdisjoint(test["plot"])
profile = custom.calibrate(train, w)
inputs = test.drop(columns=["observed_biomass", "observed_harvest"])
baseline = custom.predict(inputs, w, profile)


def grain_fill(frame, crop):
    """Example replacement. Start grain allocation at 55% of the crop cycle."""
    return crop.hi_max * np.clip((frame.progress - 0.55) / 0.45, 0, 1)


alternative = custom.predict(inputs, w, profile, allocation=grain_fill)
print("Synthetic example only. No maize field validation.")
for name, result in [("Logistic", baseline), ("Linear grain filling", alternative)]:
    print(name, scores(test.observed_harvest, result.harvest))

