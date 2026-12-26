"""Winter wheat. Frozen and adapted LAI, local production fitting and diagnostics."""

import numpy as np
import pandas as pd

from .canopy import retrieve_lai, adapt_local
from .process import predict, spectral_features
from .evaluation import evaluate, sensitivity

__all__ = ["retrieve_lai", "adapt_local", "predict", "spectral_features", "evaluate", "sensitivity",
           "synthetic", "synthetic_lai", "demo"]


def synthetic_lai(seed=168):
    """Independent artificial LAI trial with eight observations on each of 32 plots."""
    rng = np.random.default_rng(seed)
    p = np.arange(32)
    vigor = rng.uniform(0.8, 1.2, (len(p), 1))
    leaf = np.array([1.7, 2.3, 3.5, 4.2, 4.9, 4.8, 4.4, 2.1]) * vigor
    cover = 1 - np.exp(-0.48 * leaf)

    def band(open_soil, canopy):
        return (open_soil + cover*(canopy-open_soil) + rng.normal(0, 0.004, leaf.shape)).ravel()

    return pd.DataFrame({
        "plot": np.repeat([f"CAL-{i+1:02d}" for i in p], 8),
        "date": np.tile(pd.date_range("2021-02-04", periods=8, freq="13D"), len(p)),
        "blue": band(0.064, 0.021), "green": band(0.096, 0.051),
        "red": band(0.104, 0.018), "red_edge": band(0.157, 0.180),
        "nir": band(0.178, 0.385),
        "lai": (leaf + rng.normal(0, 0.10, leaf.shape)).ravel(),
    })


def synthetic(seed=537):
    """Return an artificial seven-visit trial and daily weather for an offline demo."""
    rng = np.random.default_rng(seed)
    n = 24
    days = np.arange(193)
    dates = pd.date_range("2020-11-10", periods=len(days))
    weather = pd.DataFrame({
        "date": dates,
        "tmean": 10 - 5 * np.cos((days - 52) / 43) + rng.normal(0, 1.8, len(days)),
        "par": 6 - 2.5 * np.cos((days - 35) / 48) + rng.normal(0, 0.8, len(days)),
    })
    idx = [28, 91, 123, 139, 157, 177, 192]
    vigor = rng.uniform(0.88, 1.12, (n, 1))
    leaf = np.minimum(1.0, vigor * np.array([0.30, 0.71, 0.94, 0.92, 0.82, 0.59, 0.21]))
    def band(open_soil, canopy):
        return (open_soil + leaf*(canopy-open_soil) + rng.normal(0, 0.004, leaf.shape)).ravel()

    base = np.array([95, 380, 745, 1010, 1315, 1530, 1640])
    agb = base * vigor * rng.normal(1.0, 0.025, leaf.shape)
    grain = np.full_like(agb, np.nan)
    grain[:, -1] = agb[:, -1] * (0.415 + rng.uniform(-0.04, 0.04, n))
    p = np.arange(n)
    held = np.random.RandomState(3407).permutation(n)[:7]
    visits = pd.DataFrame({
        "plot": np.repeat([f"SYN-{i+1:02d}" for i in p], 7),
        "date": np.tile(dates[idx], n),
        "cultivar": np.repeat(np.array(["Demo-A", "Demo-B", "Demo-C"])[p % 3], 7),
        "drilled": np.repeat((p//3) % 2, 7),
        "seed_rate": np.repeat(120.0 + 30 * (p//6), 7),
        "blue": band(0.061, 0.020), "green": band(0.091, 0.052),
        "red": band(0.105, 0.018), "red_edge": band(0.151, 0.177),
        "nir": band(0.179, 0.383),
        "agb": agb.ravel(), "grain": grain.ravel(),
        "split": np.repeat(np.where(np.isin(p, held), "test", "train"), 7),
    })
    return visits, weather


def demo():
    """Run all 25 S2 subsets on synthetic inputs without network access."""
    return predict(*synthetic(), scenario="S2")

