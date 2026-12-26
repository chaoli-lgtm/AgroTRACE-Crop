"""Whole-plot wheat evaluation and the five input scenarios."""

import numpy as np
import pandas as pd

from .process import _prepare, _partition, _features, _fit, _apply, _lai


def _metrics(t, features, model, test, dynamic_rue=True, dynamic_hi=True):
    a, y, h = _apply(features, model, test, dynamic_rue, dynamic_hi)
    result = {"aipar": features[0][test, -1].mean()}
    ag = t.biomass[test]
    grain = t.grain[test]
    if (not np.isfinite(grain).all() or not np.isfinite(ag).all() or (ag < 0).any()
            or (ag[:, -1] <= 0).any() or (grain < 0).any() or (grain > ag[:, -1]).any()):
        raise ValueError("Evaluation requires valid test AGB and maturity grain measurements.")
    for key, obs, pred in [
        ("agb", ag, a), ("maturity_agb", ag[:, -1], a[:, -1]),
        ("grain", grain, y), ("hi", grain / ag[:, -1], h)
    ]:
        delta = pred - obs
        denom = ((obs - obs.mean())**2).sum()
        result[key+"_rmse"] = np.sqrt(np.mean(delta**2))
        result[key+"_r2"] = 1 - np.sum(delta**2) / denom if denom > 0 else np.nan
        result[key+"_mae"] = np.mean(np.abs(delta))
        result[key+"_bias"] = delta.mean()
    return result


def evaluate(visits, weather, scenario="S2", *, auxiliary="ndre", lai=None, n_splits=1, test_plots=7,
             seed=3407, dynamic_rue=True, dynamic_hi=True):
    """Compute per-split scores, averaging metrics across adaptation subsets first.

    One split uses the input plot labels. Two or more splits generate independent
    whole-plot partitions on all plots with RandomState(seed + split number).
    """
    if n_splits < 1:
        raise ValueError("n_splits must be positive.")
    t = _prepare(visits, weather, auxiliary)
    if n_splits == 1:
        splits = [_partition(t)]
    else:
        if not 1 <= test_plots <= len(t.plots) - 2:
            raise ValueError("Reserve at least two calibration plots.")
        splits = []
        for i in range(n_splits):
            ids = np.random.RandomState(seed + i).permutation(len(t.plots))
            splits.append((ids[test_plots:], ids[:test_plots]))
    heads = _lai(t, scenario, lai)
    rows = [{"split": i} for i in range(n_splits)]
    for values in heads:
        features = _features(t, values)
        for row, (train, test) in zip(rows, splits):
            fitted = _fit(t, features, train)
            for key, val in _metrics(t, features, fitted, test, dynamic_rue, dynamic_hi).items():
                row[key] = row.get(key, 0.0) + val / len(heads)
    return pd.DataFrame(rows)


def sensitivity(visits, weather, *, auxiliary="ndre", lai=None, frozen_lai=None, permutations=5, seed=362221,
                changes=(-30, -20, -10, 10, 20, 30)):
    """Compare fixed and refitted process parameters within the supplied split.

    S3 averages training LAI by date. S4 exchanges whole canopy trajectories
    among plots *within* each partition, keeping other spectral features fixed.
    S5 scales only LAI. Each score is averaged over heads, and over shuffles
    where appropriate. This is a single-split diagnostic.
    """
    t = _prepare(visits, weather, auxiliary)
    train, test = _partition(t)
    if permutations < 1:
        raise ValueError("Choose one or more permutations.")
    if any(not np.isfinite(v) or v <= -100 for v in changes) or len(set(changes)) != len(changes):
        raise ValueError("Use unique finite percentage changes above -100.")
    heads = _lai(t, "S2", lai)
    frozen = _lai(t, "S1", frozen_lai)
    if len(frozen) != 1:
        raise ValueError("Supply one frozen trajectory per plot for S1.")
    frozen_features = _features(t, frozen[0])
    rng = np.random.default_rng(seed)
    swaps = []
    for _ in range(permutations):
        order = np.arange(len(t.plots))
        for ix in [train, test]:
            order[ix] = rng.permutation(ix)
        swaps.append(order)
    totals = {}
    for values in heads:
        baseline = _features(t, values)
        model = _fit(t, baseline, train)

        def add(name, features, count=1):
            recalibrated = model if name == "S2" else _fit(t, features, train)
            for mode, parameters in [("fixed", model), ("refit", recalibrated)]:
                result = totals.setdefault((name, mode), {})
                for k, v in _metrics(t, features, parameters, test).items():
                    result[k] = result.get(k, 0.0) + v / (count * len(heads))

        add("S2", baseline)
        add("S1", frozen_features)
        avg = np.broadcast_to(values[train].mean(axis=0), values.shape)
        add("S3", _features(t, avg))
        for order in swaps:
            add("S4", _features(t, values[order]), len(swaps))
        for change in changes:
            add(f"S5 {change:+g}%", _features(t, values * (1 + change/100)))
    return pd.DataFrame([{"scenario": s, "parameters": p, **vals}
                         for (s, p), vals in totals.items()])

