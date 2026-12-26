"""Fit potato baseline RUE, three HI curves and weather thresholds on source plots."""
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import least_squares

from .model import _Design


def _fit(loss, initial, lower, upper, limit):
    fit = least_squares(loss, initial, jac=lambda x: loss(x, True),
                        bounds=(lower, upper), max_nfev=limit)
    if not fit.success:
        raise RuntimeError("Calibration did not converge: " + fit.message)
    return fit.x


def _fit_rue(h, biomass, weights, intercept):
    # Penalized experiment effects are discarded before transfer.
    m = intercept.shape[1]
    design = np.column_stack([h.X, intercept])
    penalty = np.r_[0., 0., 0., 0., 12., 12., np.full(m, 8.75)]
    weight = weights / np.sqrt(100 + biomass)

    def residual(x, jac=False):
        u = design @ x
        if jac:
            slope = h.ipar * ((u > 0) & (u < 6))
            gradient = h.accum(design * slope[:, None])
            return np.vstack([gradient * weight[:, None], np.diag(penalty)])
        err = h.accum(h.ipar * u.clip(0, 6)) - biomass
        return np.r_[weight * err, x * penalty]

    return _fit(residual, np.r_[2.6, .35, .5, .1, .04, .04, np.zeros(m)],
                np.r_[np.zeros(4), np.full(m+2, -1.5)],
                np.r_[6, 1.2, 5, 3, 2, 2, np.full(m, 1.5)], 150)[:6]


def _fit_hi(h, obs, weights, intercept, j):
    n, m = intercept.shape
    p = 4 if j == 2 else 5
    top = np.zeros((n, p+m))
    top[:, 0] = 1
    top[:, 3] = h.hi_features[int(j > 0)]
    top[:, p:] = intercept
    middle = np.zeros_like(top)
    middle[:, 2] = 1
    if p == 5:
        middle[:, 4] = h.local
    penalty = np.r_[[0., 0., 0., 6., 7.][:p], np.full(m, 2.5)]

    def residual(x, jac=False):
        peak = top @ x
        center = h.clock - middle @ x
        f = expit(x[1] * center)
        amplitude = peak.clip(.1, .98)
        if jac:
            gradient = top * (f * ((peak > .1) & (peak < .98)))[:, None]
            gradient -= middle * (x[1] * amplitude * f * (1-f))[:, None]
            gradient[:, 1] = amplitude * f * (1-f) * center
            return np.vstack([gradient * weights[:, None], np.diag(penalty)])
        return np.r_[(amplitude * f - obs) * weights, x * penalty]

    fit = _fit(residual, np.r_[.73, 7., .4, np.zeros(p-3+m)],
               np.r_[[.35, 1., .05, -.22, -.15][:p], np.full(m, -.25)],
               np.r_[[.98, 30., 1., .22, .15][:p], np.full(m, .25)], 200)
    return fit[:p].tolist() + ([0.] if p == 4 else [])


def calibrate(visits, weather, *, k=0.5):
    """Fit JSON-ready source parameters using whole-plant totals including roots.

    Add observed_biomass and observed_tuber in g m⁻² to the input visits.
    Mark unmeasured tubers with NaN or set tuber_eligible to False.
    Withhold validation plots before fitting. S, R and G multipliers stay fixed.
    """
    h = _Design(visits, weather, k)
    v = h.visits
    if not {"observed_biomass", "observed_tuber"}.issubset(v.columns):
        raise ValueError("Calibration needs observed_biomass and observed_tuber.")
    biomass = v.observed_biomass.to_numpy(dtype=float)
    tuber = v.observed_tuber.to_numpy(dtype=float)
    if np.any(biomass <= 0) or not np.isfinite(biomass).all():
        raise ValueError("Use positive, finite dry biomass observations including roots.")
    has = ~np.isnan(tuber)
    if "tuber_eligible" in v:
        if not v.tuber_eligible.isin([True, False]).all():
            raise ValueError("Use a boolean tuber_eligible flag.")
        has &= v.tuber_eligible.to_numpy(dtype=bool)
    if has.sum() < 5 or len(v) < 6:
        raise ValueError("At least 6 total DM and 5 tuber records are required for fitting.")
    if not np.isfinite(tuber[has]).all() or np.any((tuber[has] < 0) | (tuber[has] > biomass[has])):
        raise ValueError("Measured tuber dry matter must be in [0, total biomass].")
    obs = np.where(has, tuber / biomass, 0)
    sites, labels = pd.factorize(v.experiment)
    m = len(labels)
    intercept = np.eye(m)[sites]
    wt = np.where(v.stage.eq("M"), 2., 1.)
    weights = np.sqrt((len(v) / m) * wt / np.bincount(sites, weights=wt)[sites])
    rue = _fit_rue(h, biomass, weights, intercept)
    hi = [_fit_hi(h, obs, weights*has, intercept, j) for j in range(3)]
    ipar = h.accum(h.ipar)
    fixed_rue = (ipar @ biomass) / (ipar @ ipar)
    fixed_hi = (biomass[has] @ tuber[has]) / (biomass[has] @ biomass[has])
    hot = np.sort(h.rate)[-max(1, int(.25*len(v))):]
    knots, counts = np.unique(hot, return_counts=True)
    return {
        "rue": rue.tolist(), "hi": hi,
        "constant": [float(fixed_rue), float(fixed_hi)],
        "light_q75": float(np.quantile(h.light, .75)),
        "rate_iqr": np.quantile(h.rate, [.25, .75]).tolist(),
        "heat_hinges": np.column_stack([knots, counts / len(hot)]).tolist(),
    }

