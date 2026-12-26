"""Reference adapter for new crops. All default numbers are illustrative."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, nnls
from scipy.special import expit


@dataclass(frozen=True)
class Crop:
    crop: str
    mass_basis: str
    harvested_organ: str
    extinction: float
    breaks: tuple
    rue: tuple
    hi_max: float
    hi_rate: float
    hi_midpoint: float

    def __post_init__(self):
        object.__setattr__(self, "breaks", tuple(self.breaks))
        object.__setattr__(self, "rue", tuple(self.rue))
        params = (self.extinction, self.hi_max, self.hi_rate, self.hi_midpoint, *self.rue, *self.breaks)
        if not np.isfinite(params).all() or not all([self.crop, self.mass_basis, self.harvested_organ]):
            raise ValueError("Specify the crop, dry mass basis, harvested organ and finite parameters.")
        if len(self.rue) != 1 + len(self.breaks) or min(self.rue) < 0 or self.extinction <= 0:
            raise ValueError("Provide positive extinction and one nonnegative RUE per interval.")
        if min(np.diff([0., *self.breaks, 1.])) <= 0:
            raise ValueError("Breaks must increase strictly inside (0, 1).")
        if not (0 < self.hi_max <= 1 and self.hi_rate > 0 and 0 <= self.hi_midpoint <= 1):
            raise ValueError("Invalid logistic harvest index parameters.")

    @classmethod
    def load(cls, path=None):
        path = Path(path) if path else Path(__file__).parent / "presets" / "maize.json"
        return cls(**json.loads(path.read_text(encoding="utf-8-sig")))

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _basis(visits, weather, crop):
    v = visits.copy().reset_index(drop=True)
    w = weather.copy()
    for a, fields in ((v, ["plot","date","emergence","progress","lai"]), (w, ["date","par"])):
        if not len(a) or not set(fields).issubset(a) or a[fields].isna().any().any():
            raise ValueError("Supply complete columns " + ", ".join(fields))
        a["date"] = pd.to_datetime(a.date, format="%Y-%m-%d")
    v["emergence"] = pd.to_datetime(v.emergence, format="%Y-%m-%d")
    if w.date.duplicated().any() or v.duplicated(["plot","date"]).any():
        raise ValueError("Provide one weather series and unique plot visits per site-season.")
    w = w.set_index("date")
    mass_basis = np.zeros((len(v), len(crop.rue)))
    for _, part in v.sort_values("date").groupby("plot"):
        day = (part.date - part.emergence).dt.days.to_numpy()
        if part.emergence.nunique() != 1 or day[0] < 1:
            raise ValueError("Use one emergence date before all visits for each plot.")
        daily = np.arange(1, day[-1]+1)
        idx = pd.date_range(part.emergence.iloc[0], periods=day[-1]+1)[1:]
        par = w.par.reindex(idx).to_numpy(float)
        stage, lai = part.progress.to_numpy(float), part.lai.to_numpy(float)
        if not np.isfinite(np.r_[par, lai, stage]).all() or min(par) < 0 or min(lai) < 0:
            raise ValueError("Finite LAI and complete nonnegative daily PAR are required.")
        if min(stage) < 0 or max(stage) > 1 or (np.diff(stage) < 0).any():
            raise ValueError("Progress must increase from emergence (0) toward maturity (1).")
        curve = PchipInterpolator(np.r_[0,day], np.r_[0,lai])(daily).clip(0)
        progress = np.interp(daily,np.r_[0,day],np.r_[0,stage])
        cls = np.searchsorted(crop.breaks, progress)
        ip = -np.expm1(-crop.extinction * curve) * par
        flux = np.eye(len(crop.rue))[cls] * ip[:,None]
        mass_basis[part.index] = np.cumsum(flux,axis=0)[day-1]
    return v, mass_basis


def predict(visits, weather, crop=None, *, production=None, allocation=None):
    """Override either function. Both must return one value in input order per visit."""
    c = crop or Crop.load()
    v, basis = _basis(visits,weather,c)
    v["aipar"] = basis.sum(axis=1)
    v["biomass"] = basis @ c.rue if production is None else np.asarray(production(v.copy(),basis,c))
    v["hi"] = (c.hi_max * expit(c.hi_rate * (v.progress-c.hi_midpoint))
               if allocation is None else np.asarray(allocation(v.copy(),c)))
    if (not np.isfinite(v[["biomass","hi"]]).all().all() or (v.biomass < 0).any()
            or not v.hi.between(0,1).all()):
        raise ValueError("Biomass must be nonnegative and HI between zero and one.")
    v["harvest"] = v.biomass * v.hi
    return v


def calibrate(visits, weather, initial=None):
    """Estimate interval RUE and a logistic allocation curve on calibration plots only."""
    c = initial or Crop.load()
    if "split" in visits and not visits.split.eq("train").all():
        raise ValueError("Pass train rows only. Hold out all dates for evaluation plots.")
    v, basis = _basis(visits,weather,c)
    if not {"observed_biomass","observed_harvest"}.issubset(v):
        raise ValueError("Need observed_biomass and observed_harvest to fit the custom crop.")
    obs = v.observed_biomass.to_numpy(float)
    hi = v.observed_harvest.to_numpy(float) / np.where(obs>0,obs,np.nan)
    if not np.isfinite(obs).all() or min(obs) <= 0 or np.linalg.matrix_rank(basis)<len(c.rue):
        raise ValueError("Need positive biomass and observations spanning the RUE phases.")
    used = np.isfinite(hi)
    x = v.progress.to_numpy(float)[used]
    if len(np.unique(x)) < 3 or np.any((hi[used]<0)|(hi[used]>1)):
        raise ValueError("Need valid HI at three or more progress values.")
    rue = nnls(basis,obs)[0]
    def fun(p):
        return p[0]*expit(p[1]*(x-p[2]))-hi[used]
    fit = least_squares(fun,[c.hi_max,c.hi_rate,c.hi_midpoint],bounds=([.001,.01,0],[1,100,1]))
    if not fit.success:
        raise ValueError(fit.message)
    return replace(c,rue=tuple(rue),hi_max=fit.x[0],hi_rate=fit.x[1],hi_midpoint=fit.x[2])


def synthetic():
    """Artificial maize-like trajectories, without any trial observations."""
    rng = np.random.default_rng(88)
    dates = pd.date_range("2040-05-01",periods=121)
    weather = pd.DataFrame({"date":dates,"par":rng.uniform(6,12,len(dates))})
    data = []
    for i in range(12):
        canopy = rng.uniform(.78,1.2) * np.array([.48,1.6,3.1,4.5,3.9,1.5])
        for age,leaf in zip([15,35,55,75,95,120],canopy):
            data.append((f"DEM-{i:02}",dates[age],dates[0],age/120,leaf,"train" if i<8 else "test"))
    v = pd.DataFrame(data,columns=["plot","date","emergence","progress","lai","split"])
    y = predict(v,weather)
    v["observed_biomass"] = y.biomass*rng.uniform(.95,1.05,len(v))
    v["observed_harvest"] = v.observed_biomass*y.hi*rng.uniform(.97,1.03,len(v))
    return v,weather


def demo():
    v,w = synthetic()
    return predict(v[v.split=="test"],w,calibrate(v[v.split=="train"],w))

