"""Application to new regions and source-only group validation."""
import numpy as np
import pandas as pd

from . import potato
from .diagnostics import scores
from .retrieval import predict_lai, simulation, spectral_coverage

BANDS = ["blue","green","red","red_edge","nir"]


def spectra(frame):
    missing = set(BANDS) - set(frame)
    if missing:
        raise ValueError("Missing reflectance columns " + ", ".join(sorted(missing)))
    return frame[BANDS].to_numpy(float)


def transfer(visits, weather, model="joint", **settings):
    """Append fresh LAI predictions and pass unlabeled histories to the potato process model."""
    x = spectra(visits)
    inputs = visits.drop(columns=["reference_lai","observed_biomass","observed_tuber","root_share"],
                         errors="ignore").copy()
    inputs["lai"] = predict_lai(x, model=model)
    if (inputs.lai<0).any():
        raise ValueError("Negative retrieved LAI. Inspect units and spectral coverage before modeling.")
    return potato.predict(inputs, weather, **settings), spectral_coverage(simulation()[0], x)


def group_folds(frame, group="experiment"):
    """Hold out a whole region, season, trial or plot group. Never separate a trajectory."""
    if frame.empty or frame[group].isna().any() or frame[group].nunique()<2:
        raise ValueError("At least two labeled groups are required.")
    if group not in ("experiment","plot"):
        if (frame.groupby(["experiment","plot"])[group].nunique()>1).any():
            raise ValueError("Every visit for a plot must belong to one group.")
    for label in pd.unique(frame[group]):
        mask = frame[group].eq(label).to_numpy()
        yield label,frame.iloc[np.where(~mask)[0]].copy(),frame.iloc[np.where(mask)[0]].copy()


def validate_groups(visits,weather,group="experiment"):
    """Refit potato process coefficients on source groups. Supply independently estimated LAI.

    Does not refit the LAI network. Use root-inclusive labels with a common dry mass basis.
    """
    rows = []
    for key,src,dst in group_folds(visits,group):
        params = potato.calibrate(src,weather)
        output = potato.predict(dst.drop(columns=["observed_biomass","observed_tuber"]),
                                weather,parameters=params)
        for c in ["biomass","tuber"]:
            obs = dst["observed_"+c].to_numpy(float)
            pred = output[c].to_numpy()
            valid = np.isfinite(obs) & np.isfinite(pred)
            if valid.any():
                rows.append({"held_out":key,"target":c,**scores(obs[valid],pred[valid])})
    return pd.DataFrame(rows)

