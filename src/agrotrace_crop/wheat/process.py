"""Temperature-weighted wheat radiation conversion and maturity allocation.

All estimated regression terms and scaling statistics come from calibration
plots. Dates index complete trajectories rather than independent samples.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import nnls

from .canopy import retrieve_lai, spectra

STAGES = 7


def _required(df, cols):
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError("Missing columns " + ", ".join(sorted(missing)))
    if df[list(cols)].isna().any().any():
        raise ValueError("Plot IDs, management and meteorological inputs cannot be empty.")


def _dates(x):
    dates = pd.to_datetime(x, errors="raise")
    if dates.isna().any() or dates.dt.tz is not None or (dates.dt.normalize() != dates).any():
        raise ValueError("Use calendar dates without time zones or times of day.")
    return dates


def _scale_fit(x, auxiliary=None):
    epsilon = np.full(x.shape[-1], 1e-9)
    if auxiliary == "nir":
        # Both the raw NIR signal and its change are now in reflectance units.
        # (2*x - 2*mean)/(2*std + 1e-9) = (x - mean)/(std + 5e-10).
        epsilon[2] = 5e-10
    return x.mean(axis=0), x.std(axis=0) + epsilon


def _scale(x, stats):
    return np.clip((x - stats[0]) / stats[1], -3, 3)


def _ridge(x, y):
    xt = x.swapaxes(-1, -2)
    lhs = xt @ x + 2 * np.eye(x.shape[-1])
    return np.linalg.solve(lhs, xt @ y[..., None])[..., 0]


@dataclass
class _Trial:
    visits: pd.DataFrame
    plots: np.ndarray
    par: np.ndarray
    weights: np.ndarray
    offsets: np.ndarray
    management: np.ndarray
    interactions: np.ndarray
    ndvi: np.ndarray
    signal: np.ndarray
    auxiliary: str
    biomass: np.ndarray
    grain: np.ndarray
    order: np.ndarray


def spectral_features(visits, auxiliary="ndre"):
    """Recompute NDVI and either NIR or standard NDRE from calibrated bands.

    Any stored vegetation-index columns in the input are ignored.
    """
    bands = spectra(visits)
    red, edge, nir = bands[:, 2], bands[:, 3], bands[:, 4]
    if auxiliary not in ("nir", "ndre"):
        raise ValueError("Select nir or ndre for the auxiliary wheat feature.")
    if (nir + red <= 0).any():
        raise ValueError("The NDVI denominator must be positive.")
    ndvi = (nir - red) / (nir + red)
    if auxiliary == "ndre":
        if (nir + edge <= 0).any():
            raise ValueError("The NDRE denominator must be positive.")
        signal = (nir - edge) / (nir + edge)
    else:
        signal = nir.copy()
    return pd.DataFrame({"ndvi": ndvi, auxiliary: signal}, index=visits.index)


def _prepare(visits, weather, auxiliary="ndre"):
    if not len(visits) or not len(weather):
        raise ValueError("Both visits and weather are required.")
    _required(visits, ["plot", "date", "cultivar", "drilled", "seed_rate"])
    _required(weather, ["date", "par", "tmean"])
    v = visits.copy()
    v["date"] = _dates(v["date"])
    v["_input_order"] = np.arange(len(v))
    v = v.sort_values(["plot", "date"]).reset_index(drop=True)
    order = v.pop("_input_order").to_numpy()
    g = v.groupby("plot", sort=False, observed=True)
    if not g.size().eq(STAGES).all() or v.duplicated(["plot", "date"]).any():
        raise ValueError("Each wheat plot needs seven visits on distinct dates.")
    if v.date.nunique() != STAGES:
        raise ValueError("All wheat plots must follow the same visit calendar.")
    if (g[["cultivar", "drilled", "seed_rate"]].nunique() > 1).any().any():
        raise ValueError("Management must stay constant within each plot.")
    if "split" in v and (g["split"].nunique(dropna=False) > 1).any():
        raise ValueError("All visits for a plot must be assigned to the same split.")
    m = v.iloc[STAGES-1::STAGES]
    plots = m["plot"].to_numpy()
    if len(plots) < 3:
        raise ValueError("Supply at least two calibration plots and one test plot.")
    c = pd.get_dummies(m["cultivar"], dtype=float).to_numpy()
    drilled, rate = m[["drilled", "seed_rate"]].to_numpy(dtype=float).T
    if not np.isin(drilled, [0, 1]).all() or (rate <= 0).any() or not np.isfinite(rate).all():
        raise ValueError("drilled must be 0 or 1 and seed_rate must be positive.")
    management = np.column_stack([c, drilled, rate])
    interaction = np.column_stack([
        c * (drilled[:, None] - 0.5), c * ((rate[:, None] - 168.75) / 37.5)
    ])
    features = spectral_features(v, auxiliary)
    ndvi = features.ndvi.to_numpy().reshape(-1, STAGES)
    signal = features[auxiliary].to_numpy().reshape(-1, STAGES)
    w = weather.copy()
    w["date"] = _dates(w["date"])
    w = w.sort_values("date")
    w = w[w["date"] <= v.date.max()]
    if not len(w) or w.date.iloc[0] >= v.date.min():
        raise ValueError("Start weather at the zero-LAI anchor before the first flight.")
    if (w.date.diff().dropna() != pd.Timedelta(days=1)).any() or w.date.max() != v.date.max():
        raise ValueError("Supply complete daily weather through maturity without duplicates.")
    offsets = (v.date.iloc[:STAGES] - w.date.iloc[0]).dt.days.to_numpy()
    par, tmean = w[["par", "tmean"]].to_numpy(dtype=float).T
    if not np.isfinite([par, tmean]).all() or (par < 0).any():
        raise ValueError("Nonnegative PAR and finite temperatures are required.")
    stage = np.interp(np.arange(len(w)), np.r_[0, offsets], np.arange(STAGES+1))
    group = (stage > 2).astype(int) + (stage > 4).astype(int)
    weights = np.clip((tmean - 4) / 12, 0, 1)[:, None] * np.eye(3)[group]
    for name in ["agb", "grain"]:
        if name not in v:
            raise ValueError("Provide labeled calibration rows for " + name)
    a = v.agb.to_numpy(dtype=float, na_value=np.nan).reshape(-1, STAGES)
    y = v.grain.to_numpy(dtype=float, na_value=np.nan).reshape(-1, STAGES)[:, -1]
    return _Trial(v, plots, par, weights, offsets, management, interaction, ndvi, signal, auxiliary, a, y, order)


def _partition(trial):
    v = trial.visits
    if "split" not in v or not v.split.isin(["train", "test"]).all():
        raise ValueError("Use train and test in the split column.")
    train = v.split.to_numpy()[::STAGES] == "train"
    if train.sum() < 2 or train.all():
        raise ValueError("Use at least two training plots and one test plot.")
    return np.flatnonzero(train), np.flatnonzero(~train)


def _lai(trial, scenario, lai):
    if lai is None:
        values = retrieve_lai(trial.visits, scenario)
    else:
        values = np.atleast_2d(np.asarray(lai, dtype=float))
        if values.ndim != 2 or values.shape[1] != len(trial.visits) or not len(values):
            raise ValueError("Expected one or more arrays with one LAI value per input row.")
        values = values[:, trial.order]
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Check reflectance coverage or supply nonnegative LAI estimates.")
    return values.reshape(-1, len(trial.plots), STAGES)


def _features(trial, lai, ndvi=None, signal=None):
    """Interpolate from a zero anchor, then integrate daily and weighted PAR."""
    if ndvi is None:
        ndvi = trial.ndvi
    if signal is None:
        signal = trial.signal
    x = np.r_[0, trial.offsets]
    y = np.column_stack([np.zeros(len(lai)), lai])
    daily = PchipInterpolator(x, y, axis=1)(np.arange(len(trial.par))).clip(min=0)
    ip = (1 - np.exp(-0.5 * daily)) * trial.par
    aipar = ip.cumsum(axis=1)[:, trial.offsets]
    flux = (ip[:, :, None] * trial.weights).cumsum(axis=1)[:, trial.offsets]
    peak = np.maximum.accumulate(lai, axis=1)
    decline = 1 - np.divide(lai, peak, out=np.ones_like(lai), where=peak > 0)
    canopy = np.stack([lai, ndvi, signal, decline], axis=2)
    senescence = np.column_stack([
        decline[:, -1], ndvi[:, 4] - ndvi[:, -1], signal[:, 4] - signal[:, -1]
    ])
    return aipar, flux, canopy, senescence


def _calibration(t, train):
    a = t.biomass[train]
    grain = t.grain[train]
    if not np.isfinite(a).all() or (a < 0).any() or (a[:, -1] <= 0).any():
        raise ValueError("Calibration plots require nonnegative AGB and positive maturity AGB.")
    if not np.isfinite(grain).all() or (grain <= 0).any() or (grain > a[:, -1]).any():
        raise ValueError("Calibration grain yield must be positive and no greater than maturity AGB.")
    m = _scale(t.management, _scale_fit(t.management[train]))
    interactions = _scale(t.interactions, _scale_fit(t.interactions[train]))
    m2 = np.column_stack([m, 0.5 * interactions])
    log_a = np.log(a[:, -1])
    log_h = np.log(grain / a[:, -1])
    return m, m2, log_a.mean(), log_a.std() + 1e-8, log_h.mean()


def _basis(m, canopy):
    tiled = np.broadcast_to(m[:, None, :], (*canopy.shape[:2], m.shape[1]))
    return np.concatenate([tiled, 0.25 * canopy], axis=2)


def _allocation(m2, senescence, log_a, mu, sd):
    return np.column_stack([m2, 0.35 * senescence, 3 * (log_a - mu) / sd])


def _fit(t, features, train):
    _, flux, canopy, senescence = features
    info = _calibration(t, train)
    m, m2, mu, sd, hm = info
    a = t.biomass[train]
    y = t.grain[train]
    tx = _scale_fit(canopy[train], t.auxiliary)
    tv = _scale_fit(senescence[train], t.auxiliary)
    f = flux[train]
    rue = nnls(f.reshape(-1, 3), a.ravel())[0]
    ratio = a / np.maximum(f @ rue, 1)
    offset = ratio.mean(axis=0)
    x = _basis(m[train], _scale(canopy[train], tx))
    beta = _ridge(x.swapaxes(0, 1), (ratio - offset).T)
    h = _allocation(m2[train], _scale(senescence[train], tv), np.log(a[:, -1]), mu, sd)
    gamma = _ridge(h, np.log(y / a[:, -1]) - hm)
    fixed = np.dot(a[:, -1], y) / np.dot(a[:, -1], a[:, -1])
    return info, tx, tv, rue, offset, beta, gamma, fixed


def _apply(features, model, test, dynamic_rue=True, dynamic_hi=True):
    _, flux, canopy, senescence = features
    info, tx, tv, rue, offset, beta, gamma, fixed = model
    m, m2, mu, sd, hm = info
    baseline = flux[test] @ rue
    if dynamic_rue:
        x = _basis(m[test], _scale(canopy[test], tx))
        a = np.maximum(baseline, 1) * np.clip(offset + (x * beta).sum(axis=2), 0.05, 4)
    else:
        a = baseline
    if dynamic_hi:
        h = _allocation(
            m2[test], _scale(senescence[test], tv), np.log(np.maximum(a[:, -1], 1)), mu, sd
        )
        hi = np.clip(np.exp(np.minimum(hm + h @ gamma, 0)), 0, 1)
    else:
        hi = np.full(len(test), fixed)
    return a, a[:, -1] * hi, hi


def predict(visits, weather, scenario="S2", *, auxiliary="ndre", lai=None, dynamic_rue=True, dynamic_hi=True):
    """Fit only on train plots. Return predictions for test plots in plot/date order.

    auxiliary selects standard NDRE (default) or NIR (legacy comparison) alongside NDVI.
    Optional lai overrides the canopy model and follows visits in the supplied
    row order, either shape (rows,) or (subsets, rows). Outputs are means of
    predictions after fitting each subset. HI and grain apply to maturity only.
    """
    t = _prepare(visits, weather, auxiliary)
    train, test = _partition(t)
    estimates = _lai(t, scenario, lai)
    result = np.zeros((len(test), STAGES, 5))
    for values in estimates:
        features = _features(t, values)
        model = _fit(t, features, train)
        a, y, hi = _apply(features, model, test, dynamic_rue, dynamic_hi)
        result[..., 0] += values[test]
        result[..., 1] += features[0][test]
        result[..., 2] += a
        result[:, -1, 3] += hi
        result[:, -1, 4] += y
    result /= len(estimates)
    result[:, :-1, 3:] = np.nan
    frame = pd.DataFrame(result.reshape(-1, 5), columns=[
        "lai", "aipar", "agb_pred", "hi_pred", "grain_pred"
    ])
    frame.insert(0, "date", np.tile(t.visits.date.to_numpy()[:STAGES], len(test)))
    frame.insert(0, "plot", np.repeat(t.plots[test], STAGES))
    return frame

