"""Daily interception, interval dry matter production and dynamic potato allocation."""
from copy import deepcopy
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import expit

from ._coefficients import BANK, ROOT_DONORS

CAPS = {"VG": 0.20, "TI": 0.40, "TB": 0.68, "TB I": 0.58, "TB II": 0.78, "M": 1.0}
VISIT_COLUMNS = ("experiment", "plot", "date", "emergence", "stage", "lai", "nir")
WEATHER_COLUMNS = ("experiment", "date", "par")


def frozen_parameters(name="shared"):
    """Return a JSON-serializable copy. loo1...loo6 exclude the given Zhejiang trial."""
    if name not in BANK:
        raise ValueError("Choose one of " + ", ".join(BANK))
    return deepcopy(BANK[name])


def _input(frame, columns, numeric):
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("Use a nonempty DataFrame with unique column names.")
    missing = sorted(set(columns + tuple(numeric)) - set(frame.columns))
    if missing:
        raise ValueError("Required columns missing: " + ", ".join(missing))
    a = frame.copy()
    for col in columns:
        if a[col].isna().any() or a[col].astype(str).str.strip().eq("").any():
            raise ValueError("Missing values in " + col)
        if col in ("date", "emergence"):
            days = pd.to_datetime(a[col], format="%Y-%m-%d", errors="raise")
            if days.dt.tz is not None or not days.eq(days.dt.normalize()).all():
                raise ValueError("Use calendar dates without time or time zone.")
            a[col] = days
    for col in numeric:
        a[col] = pd.to_numeric(a[col], errors="raise").astype(float)
        if not np.isfinite(a[col].to_numpy()).all():
            raise ValueError("Nonfinite values in " + col)
    return a


def _sum_plot(x, first):
    """Cumulative sum reset at each plot. Supports an extra parameter dimension."""
    y = np.cumsum(x, axis=0)
    start = np.concatenate([np.zeros_like(y[:1]), y[:-1]])
    return y - start[first]


def _roots(tt, lai, ipar, groups):
    """Frozen six-donor organ mapping used only for totals excluding roots."""
    result = np.zeros_like(tt)
    for ix in groups:
        tau = tt[ix]
        age = (tau - tau[np.argmax(lai[ix])]).clip(0)
        veg_sum = np.zeros(len(ix))
        root_sum = np.zeros(len(ix))
        for base, penalty, curves in ROOT_DONORS:
            mass = np.cumsum(ipar[ix] * (base - penalty * age).clip(0))
            hi = sum(a * expit(b * (tau - c)) for a, b, c, *_ in curves)
            fraction = sum(d + e * np.exp(-f * tau) for *_, d, e, f in curves)
            vegetation = mass * (1 - hi)
            root_sum += vegetation * fraction
            veg_sum += vegetation
        result[ix] = root_sum / veg_sum
    return result


class _Design:
    """Prepare plot histories and same-flight context before accessing any outcomes."""

    def __init__(self, visits, weather, k, *, field_mean=None):
        if not np.isfinite(k) or k <= 0:
            raise ValueError("The extinction coefficient must be positive.")
        supplied = "thermal_time" in visits
        v = _input(visits, VISIT_COLUMNS, ["lai", "nir"] + (["thermal_time"] if supplied else []))
        w = _input(weather, WEATHER_COLUMNS, ["par"] + ([] if supplied else ["tmin", "tmax"]))
        if (v.lai < 0).any() or (~v.nir.between(0, 1)).any() or (w.par < 0).any():
            raise ValueError("LAI and PAR must be nonnegative and NIR must be a fraction in [0, 1].")
        if w.duplicated(["experiment", "date"]).any():
            raise ValueError("Weather must have one record per experiment and day.")
        if v.duplicated(["experiment", "plot", "date"]).any():
            raise ValueError("Duplicate experiment, plot and date.")
        if not v.stage.isin(CAPS).all():
            raise ValueError("Unknown stage. Use " + ", ".join(CAPS))
        if not supplied:
            if (w.tmin > w.tmax).any():
                raise ValueError("tmin cannot exceed tmax.")
            w["gdd"] = ((w.tmin + w.tmax) / 2).clip(lower=0)
        keyed = {key: g.set_index("date") for key, g in w.groupby("experiment", observed=True)}
        v = v.reset_index(drop=True).sort_values(["experiment", "plot", "date"])
        self.restore = np.argsort(v.index.to_numpy())
        v = v.reset_index(drop=True)
        by_plot = v.groupby(["experiment", "plot"], sort=False, observed=True)
        self.groups = list(by_plot.indices.values())
        n = len(v)
        self.first = np.empty(n, int)
        ti = np.empty(n, int)
        captured, intensity, light = np.zeros((3, n))
        days = (v.date - v.emergence).dt.days.to_numpy()
        if np.any(days <= 0) or (by_plot.emergence.nunique() != 1).any():
            raise ValueError("Use one emergence date per plot, before its first visit.")
        tt = v.thermal_time.to_numpy().copy() if supplied else np.empty(n)
        self.lai = lai = v.lai.to_numpy()
        stages = v.stage.to_numpy()
        caps = v.stage.map(CAPS).to_numpy(dtype=float)
        # A common calendar lets an entire raster block share one PCHIP call.
        # Heterogeneous plots still use their own original time grids.
        same = (v.experiment.nunique() == 1 and v.emergence.nunique() == 1
                and len({len(ix) for ix in self.groups}) == 1)
        if same:
            grids = days.reshape(len(self.groups), -1)
            codes = stages.reshape(len(self.groups), -1)
            same = (grids == grids[0]).all() and (codes == codes[0]).all()
        batches = [np.arange(n).reshape(len(self.groups), -1)] if same else (
            ix[None, :] for ix in self.groups
        )
        for block in batches:
            ix = block[0]
            self.first[block] = block[:, :1]
            anchor = ix[stages[ix] == "TI"]
            if len(anchor) != 1 or (np.diff(caps[ix]) < 0).any():
                raise ValueError("Each plot needs one TI visit and chronologically ordered stages.")
            if "TB" in stages[ix] and np.isin(stages[ix], ["TB I", "TB II"]).any():
                raise ValueError("Use TB or the split TB I and TB II labels within a plot.")
            ti[block] = block[:, [anchor[0] - ix[0]]]
            key = v.experiment.iat[ix[0]]
            if key not in keyed:
                raise ValueError(f"No weather for experiment {key}.")
            x = days[ix]
            dates = pd.date_range(v.emergence.iat[ix[0]], periods=int(x[-1]) + 1)[1:]
            daily = keyed[key].reindex(dates)
            par = daily.par.to_numpy()
            if not np.isfinite(par).all():
                raise ValueError(f"Missing daily PAR in experiment {key}.")
            if not supplied:
                tt[block] = np.cumsum(daily.gdd.to_numpy())[x - 1]
            # The emergence anchor has zero leaf area and intercepts no radiation.
            starts = np.r_[0, x[:-1]]
            for start in range(0, len(block), 2048):
                subset = block[start:start + 2048]
                knots = np.column_stack([np.zeros(len(subset)), lai[subset]])
                interp = PchipInterpolator(np.r_[0, x], knots, axis=1)
                ld = interp(np.arange(1, x[-1] + 1)).clip(0)
                ip = -np.expm1(-k * ld) * par
                z = np.add.reduceat(ip, starts, axis=1)
                if np.any(z <= 0):
                    raise ValueError("Interval interception must be positive. Check PAR, dates and LAI.")
                captured[subset] = z
                intensity[subset] = np.add.reduceat(ip * par, starts, axis=1) / z
                light[subset] = np.add.reduceat(ip**2 / np.maximum(ld, .001), starts, axis=1) / z
        v["thermal_time"] = tt
        self.visits = v
        self.tt = tt
        self.ipar = captured
        self.light = light
        self.rate = tt / days
        self.clock = np.minimum(tt / 1000, caps)
        if field_mean is None:
            mean = v.groupby(["experiment", "date"], observed=True).lai.transform("mean").to_numpy()
        else:
            mean = np.asarray(field_mean, dtype=float)
            if not same or mean.shape != (len(self.groups[0]),) or not np.isfinite(mean).all() or np.any(mean < 0):
                raise ValueError("Field means require a common visit grid with one LAI mean per date.")
            mean = np.tile(mean, len(self.groups))
        self.local = lai - mean
        previous = np.maximum(np.arange(n)-1, self.first)
        start = self.first == np.arange(n)
        lag_tt = np.where(start, 0., tt[previous])
        if np.any(tt < lag_tt):
            raise ValueError("Accumulated thermal time must be nonnegative and nondecreasing.")
        duration = days - np.where(start, 0, days[previous])
        mean_heat = (tt - lag_tt) / duration
        elapsed = np.maximum(days - days[ti], 0) / 30
        age = elapsed.clip(0, 1)
        peak = by_plot.lai.cummax().to_numpy()
        q = 1 - lai / np.maximum(peak, .01)
        climate = 5 * ((tt - tt[ti]).clip(0) / 1000 - elapsed * .55)
        self.X = np.column_stack([
            np.ones(n), peak - 3, -q, -np.exp(-(tt + lag_tt) / 700),
            np.where(elapsed > 0, 0, (intensity - 7) / 3), climate,
        ])
        nir = v.nir.to_numpy()
        self.senescence = (age * q * (nir[previous] - nir).clip(0)
                           * (intensity - 8).clip(0) * (mean_heat - 18).clip(0))
        self.growth = age * ((lai - lai[previous]) / np.maximum(.5, lai[previous])).clip(0, 1)
        self.hi_features = (
            elapsed * (1.5 - .25 * lai[ti]).clip(0, 1) - 1,
            elapsed**2 * (4 - lai[ti]).clip(0, 2) - 1,
        )

    def accum(self, x):
        return _sum_plot(x, self.first)

    def response(self, p):
        lo, hi = p["rate_iqr"]
        weight = ((self.rate - lo) / (hi - lo)).clip(0, 1) if hi > lo else np.zeros_like(self.rate)
        heat = sum(w * (self.rate - cut).clip(0) for cut, w in p["heat_hinges"])
        load = heat * (self.light - p["light_q75"]).clip(0)
        return self.senescence, load, self.growth * weight

    def harvest(self, p):
        results = []
        for j, (a, b, c, m, d) in enumerate(p["hi"]):
            f = self.hi_features[int(j > 0)]
            top = (a + m*f).clip(.10, .98)
            results.append(top * expit(b * (self.clock - c - d*self.local)))
        return np.mean(results, axis=0)


def _validate_parameters(p):
    if isinstance(p, str):
        return frozen_parameters(p)
    if not isinstance(p, Mapping):
        raise ValueError("Expected a frozen parameter name or a calibration dictionary.")
    shapes = {"rue": (6,), "hi": (3, 5), "constant": (2,), "rate_iqr": (2,), "light_q75": ()}
    for field, shape in shapes.items():
        data = np.asarray(p.get(field), dtype=float)
        if data.shape != shape or not np.isfinite(data).all():
            raise ValueError(f"Invalid {field} coefficients.")
    knots = np.asarray(p.get("heat_hinges"), dtype=float)
    if (knots.ndim != 2 or knots.shape[1] != 2 or not np.isfinite(knots).all()
            or np.any(knots < 0) or not np.isclose(knots[:, 1].sum(), 1)):
        raise ValueError("Invalid heat response.")
    if p["constant"][0] < 0 or not 0 <= p["constant"][1] <= 1:
        raise ValueError("Invalid fixed RUE or HI.")
    return p


def predict(visits, weather, *, parameters="shared", modules="SRG", exclude_roots=False,
            k=0.5, configuration="DD", field_mean=None):
    """Predict dry matter in g m⁻² in input order. No outcome columns are used.

    The first configuration letter selects RUE, the second HI (D dynamic, C constant).
    Use an empty modules string for baseline dynamic RUE without S, R and G.
    Set exclude_roots=True only for totals defined without roots. The optional
    root_share column can hold a fixed mapping for input-substitution experiments.
    For raster blocks, field_mean supplies one field-wide LAI mean per date in
    chronological order. The default is the date mean over all supplied plots.
    """
    if configuration not in ("CC", "DC", "CD", "DD"):
        raise ValueError("Choose CC, DC, CD or DD.")
    if not isinstance(modules, str) or set(modules) - set("SRG") or len(set(modules)) != len(modules):
        raise ValueError("Modules must be a subset of SRG without repeats.")
    p = _validate_parameters(parameters)
    h = _Design(visits, weather, k, field_mean=field_mean)
    v = h.visits.copy()
    base = (h.X @ np.asarray(p["rue"])).clip(0, 6)
    s, r, g = h.response(p)
    rue = base.copy()
    if "S" in modules:
        rue *= np.exp(-2*s)
    if "G" in modules:
        rue *= 1 + .5*g
    if "R" in modules:
        rue /= 1 + .375*r
    rue = rue.clip(0, 6)
    raw_hi = h.harvest(p)
    if configuration[0] == "C":
        rue.fill(p["constant"][0])
    if configuration[1] == "C":
        raw_hi.fill(p["constant"][1])
    mass = h.accum(h.ipar * rue)
    share = np.zeros(len(v))
    if exclude_roots:
        if "root_share" in v:
            share = v.root_share.to_numpy(dtype=float)
        else:
            share = _roots(h.tt, h.lai, h.ipar, h.groups)
        if not np.isfinite(share).all() or np.any((share < 0) | (share >= 1)):
            raise ValueError("Root share of vegetative mass must be in [0, 1).")
    correction = 1 - share * (1 - raw_hi)
    v["interval_ipar"] = h.ipar
    v["aipar"] = h.accum(h.ipar)
    v["rue_base"] = base
    v["senescence"], v["photothermal_load"], v["expansion"] = s, r, g
    v["rue"] = rue
    v["root_share"] = share
    v["biomass"] = mass * correction
    v["hi"] = raw_hi / correction
    v["tuber"] = mass * raw_hi
    if "tuber_eligible" in v:
        flags = v.tuber_eligible
        if flags.isna().any() or not flags.isin([True, False]).all():
            raise ValueError("tuber_eligible must contain booleans or 0 and 1.")
        v.loc[~flags.astype(bool), ["hi", "tuber"]] = np.nan
    return v.iloc[h.restore].reset_index(drop=True)

