"""Wheat canopy transfer using the joint potato source and adapted LAI heads."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ["blue", "green", "red", "red_edge", "nir"]
SEEDS = (3407, 3408, 3409)


@lru_cache(maxsize=1)
def _heads():
    with np.load(Path(__file__).with_name("s2_heads.npz"), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def spectra(visits):
    """Validate reflectance order and physical units."""
    missing = set(BANDS) - set(visits.columns)
    if missing:
        raise ValueError("Missing reflectance columns " + ", ".join(sorted(missing)))
    x = visits[BANDS].to_numpy(dtype=float)
    if not len(x) or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("Expected finite five-band reflectance fractions in [0, 1].")
    return x


def retrieve_lai(visits, scenario="S2"):
    """Return (heads, rows) LAI. S1 has one frozen ensemble and S2 has 25.

    A seed ensemble is evaluated within each adaptation subset. Keep subsets
    separate through process fitting and scoring for the study protocol.
    """
    from ..retrieval import encode, load_state, regress

    if scenario not in ("S1", "S2"):
        raise ValueError("Choose S1 for frozen LAI or S2 for adapted LAI.")
    x = spectra(visits)
    out = np.zeros((25 if scenario == "S2" else 1, len(x)))
    for i, seed in enumerate(SEEDS):
        state = load_state("joint", seed)
        for start in range(0, len(x), 512):
            stop = min(start + 512, len(x))
            features = encode(x[start:stop], state)
            for j in range(len(out)):
                model = state
                if scenario == "S2":
                    model = {**state, **{k: v[i, j] for k, v in _heads().items()}}
                out[j, start:stop] += np.asarray(regress(features, model)).reshape(-1) / len(SEEDS)
    return out


def adapt_local(labeled, new_visits, *, repeats=5, folds=5, training_plots=10, seed=34070):
    """Fit the prediction head to a separate field LAI trial on the CPU.

    Return predictions for a separate production trial (subsets by rows)
    and a table of held-out LAI predictions for every repeat. The user must
    supply disjoint LAI and production trials. All dates of one calibration
    plot stay together. No production labels are read.
    """
    from ..retrieval import adapt_head, predict_lai

    if not {"plot", "lai"}.issubset(labeled) or labeled["plot"].isna().any():
        raise ValueError("The LAI trial requires plot and lai columns.")
    idx = labeled["plot"].to_numpy()
    groups = np.unique(idx)
    if folds < 2 or folds > len(groups) or repeats < 1:
        raise ValueError("Invalid repeat or fold count.")
    if not 1 <= training_plots <= len(groups) - int(np.ceil(len(groups) / folds)):
        raise ValueError("Too few training plots outside the largest test fold.")
    x, xnew = spectra(labeled), spectra(new_visits)
    y = labeled["lai"].to_numpy(dtype=float)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Measured LAI must be finite and nonnegative.")
    estimates, held_out = [], []
    for rep in range(repeats):
        rng = np.random.default_rng(seed + rep)
        oof = np.full(len(y), np.nan)
        for test in np.array_split(rng.permutation(groups), folds):
            train = rng.permutation(np.setdiff1d(groups, test))[:training_plots]
            i, j = np.isin(idx, train), np.isin(idx, test)
            weights = adapt_head(x[i], y[i], model="joint", epochs=50)
            oof[j] = predict_lai(x[j], model=weights)
            estimates.append(predict_lai(xnew, model=weights))
        held_out.append(pd.DataFrame({"repeat": rep, "plot": idx, "lai": y, "lai_pred": oof}))
    return np.stack(estimates), pd.concat(held_out, ignore_index=True)

