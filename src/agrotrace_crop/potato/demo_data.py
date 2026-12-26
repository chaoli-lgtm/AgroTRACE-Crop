"""Deterministic, artificial trajectories. No field observations are embedded."""
import numpy as np
import pandas as pd

from .model import predict


def synthetic(region="temperate", n_plots=6, seed=210):
    """Generate an artificial field campaign with multispectral and weather inputs.

    The two synthetic regions differ in temperature, radiation and crop timing.
    The biomass labels are simulated to exercise calibration, never for validation.
    """
    if region not in ("temperate", "highland"):
        raise ValueError("Choose temperate or highland.")
    if not isinstance(n_plots, int) or n_plots < 1:
        raise ValueError("Use a positive integer n_plots.")
    warm = region == "highland"
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2040-06-01" if warm else "2040-03-01")
    experiment = "Demo-" + region
    offsets = np.asarray([11, 23, 38, 51, 65] if warm else [12, 24, 40, 55, 72])
    day = np.arange(offsets[-1]+1)
    temp = 13.2 + 5.2*day/day.max() + np.sin(.7*day) + 3.8*warm
    par = 6.2 + 1.3*np.sin(.24*day) + 3.5*warm + .6*rng.normal(size=len(day))
    dates = pd.date_range(start, periods=len(day))
    weather = pd.DataFrame({"experiment": experiment, "date": dates, "par": par,
                            "tmin": temp - 5.5, "tmax": temp + 5.5})
    thermal = np.cumsum(temp[1:])
    rows = []
    for plot in range(n_plots):
        vigor = rng.uniform(.87, 1.15)
        leaf = np.array([.9, 2.2, 3.8, 4.3, 1.65])*vigor + rng.uniform(-.1, .1, 5)
        for i, (j, stage) in enumerate(zip(offsets, ("VG", "TI", "TB I", "TB II", "M"))):
            coverage = 1 - np.exp(-.6 * leaf[i])
            rows.append(dict(experiment=experiment, plot=f"P{plot+1:02d}", date=dates[j],
                             emergence=start, stage=stage, thermal_time=thermal[j-1],
                             lai=leaf[i], blue=.059-.031*coverage,
                             green=.098-.028*coverage, red=.093-.072*coverage,
                             red_edge=.141+.063*coverage, nir=.12+.355*coverage))
    visits = pd.DataFrame(rows)
    gen = predict(visits, weather)
    visits["observed_biomass"] = gen.biomass * rng.uniform(.88, 1.1, len(visits))
    visits["observed_tuber"] = visits.observed_biomass * (gen.hi + rng.normal(0, .025, len(visits))).clip(0, .95)
    return visits, weather


def demo():
    """Return dry matter and interval diagnostics for an artificial field."""
    return predict(*synthetic())

