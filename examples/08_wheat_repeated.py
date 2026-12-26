"""Repeat the S2 and S4 wheat comparison on whole plots with standard NDRE.

Run python examples/08_wheat_repeated.py for a short synthetic example.
Add --full for 1,000 splits and 50 permutations per split and --shuffle-all
for joint spectral permutation. Supply --visits and --weather CSV files
using the wheat schema to evaluate your own fully labeled data. Existing
split labels are ignored. Each run uses all 25 adaptation subsets.
"""

import argparse
import os

# Small repeated matrix solves typically run fastest with one BLAS worker.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from agrotrace_crop import wheat
from agrotrace_crop.wheat.process import _features, _lai, _prepare, _ridge


def _standardize(x, train):
    fit = x[np.arange(len(train))[:, None], train]
    return np.clip((x - fit.mean(1, keepdims=True)) /
                   (fit.std(1, keepdims=True) + 1e-9), -3, 3)


def _batch_rmse(t, train, test, features, order, joint, management):
    """Vectorize independent fits over splits using the package model equations."""
    _, flux, canopy, loss = features
    row = np.arange(len(train))[:, None]
    b = t.biomass[train]
    baseline = flux[order]
    rates = np.stack([nnls(f.reshape(-1, 3), a.ravel())[0]
                      for f, a in zip(baseline[row, train], b)])
    energy = np.maximum((baseline * rates[:, None, None, :]).sum(-1), 1)
    ratio = b / energy[row, train]
    offset = ratio.mean(1, keepdims=True)
    x, v = canopy[order], loss[order]
    # S4 permutes LAI, its decline and intercepted radiation together.
    # NDVI, NDRE and their changes retain their original plot identities.
    if not joint:
        x[..., 1:3] = canopy[None, ..., 1:3]
        v[..., 1:] = loss[None, ..., 1:]
    m, m2 = management
    tiled = np.broadcast_to(m[:, :, None, :], (*x.shape[:3], m.shape[-1]))
    design = np.concatenate([tiled, 0.25 * _standardize(x, train)], axis=-1)
    beta = _ridge(design[row, train].swapaxes(1, 2), (ratio - offset).swapaxes(1, 2))
    correction = offset + (design[row, test] * beta[:, None]).sum(-1)
    maturity = energy[row, test, -1] * correction[..., -1].clip(0.05, 4)
    log_b = np.log(b[..., -1])
    log_hi = np.log(t.grain[train] / b[..., -1])
    mean_hi = log_hi.mean(1, keepdims=True)
    center = log_b.mean(1, keepdims=True)
    scale = log_b.std(1, keepdims=True) + 1e-8
    inputs = np.concatenate([m2, 0.35 * _standardize(v, train)], axis=-1)

    def allocation(ids, mass):
        term = 3 * (mass - center) / scale
        return np.concatenate([inputs[row, ids], term[..., None]], axis=-1)

    gamma = _ridge(allocation(train, log_b), log_hi - mean_hi)
    z = allocation(test, np.log(maturity.clip(1)))
    hi = np.exp(np.minimum(mean_hi + (z * gamma[:, None]).sum(-1), 0))
    return np.sqrt(np.mean((maturity * hi - t.grain[test]) ** 2, axis=1))


def repeated(visits, weather, splits=5, permutations=2, test_plots=7, shuffle_all=False):
    """Return one row per split with mean RMSE over heads and permutations."""
    t = _prepare(visits.drop(columns=["split"], errors="ignore"), weather, "ndre")
    n = len(t.plots)
    if not 1 <= test_plots <= n - 2 or splits < 1 or permutations < 1:
        raise ValueError("Reserve two or more training plots and use positive counts.")
    if (not np.isfinite(t.biomass).all() or not np.isfinite(t.grain).all()
            or (t.biomass < 0).any() or (t.grain <= 0).any()
            or (t.grain > t.biomass[:, -1]).any()):
        raise ValueError("Supply valid AGB at every visit and positive maturity grain.")
    ids = np.stack([np.random.RandomState(3407 + i).permutation(n) for i in range(splits)])
    train, test = ids[:, test_plots:], ids[:, :test_plots]
    original = np.broadcast_to(np.arange(n), (splits, n))

    def standard(x):
        return _standardize(x[original], train)

    m = standard(t.management)
    management = m, np.concatenate([m, 0.5 * standard(t.interactions)], axis=2)
    heads = _lai(t, "S2", None)
    result = {"S2": np.zeros(splits), "S4": np.zeros(splits)}
    if shuffle_all:
        result["joint"] = np.zeros(splits)
    for lai in heads:
        features = _features(t, lai)
        # Reuse identical permutations for every head. Generate all training
        # orders first, then all test orders, once per permutation.
        rng = np.random.default_rng(362221)
        result["S2"] += _batch_rmse(t, train, test, features, original, True, management)
        for _ in range(permutations):
            order = original.copy()
            for group in (train, test):
                order[np.arange(splits)[:, None], group] = rng.permuted(group, axis=1)
            result["S4"] += _batch_rmse(
                t, train, test, features, order, False, management
            ) / permutations
            if shuffle_all:
                result["joint"] += _batch_rmse(
                    t, train, test, features, order, True, management
                ) / permutations
    return pd.DataFrame(result) / len(heads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visits")
    parser.add_argument("--weather")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--shuffle-all", action="store_true")
    parser.add_argument("--test-plots", type=int, default=7)
    args = parser.parse_args()
    if bool(args.visits) != bool(args.weather):
        parser.error("Supply both CSV files or neither.")
    if args.visits:
        visits, weather = pd.read_csv(args.visits), pd.read_csv(args.weather)
    else:
        visits, weather = wheat.synthetic()
        print("Synthetic demonstration. These scores do not represent field accuracy.")
    splits, repeats = (1000, 50) if args.full else (5, 2)
    print(f"{splits} splits, {repeats} permutations per split, 25 heads. All models refitted.")
    scores = repeated(visits, weather, splits, repeats, args.test_plots, args.shuffle_all)
    print("Median grain yield RMSE (g m^-2)")
    print(scores.median().round(4).to_string())
    for column in scores.columns[1:]:
        change = scores[column] - scores.S2
        print(f"{column} minus S2, median paired difference {change.median():.4f}, "
              f"S2 wins {(change > 0).mean():.1%}")
        if scores.S2.median() > 0:
            print(f"Change in median RMSE {scores[column].median()/scores.S2.median()-1:+.1%}")


if __name__ == "__main__":
    main()
