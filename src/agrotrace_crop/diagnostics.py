"""Performance, paired substitutions and signed biomass-allocation contributions."""
import numpy as np
import pandas as pd

from . import potato


def scores(observed, predicted):
    """Calculate on aligned observations. Constant outcomes have undefined R2 and NRMSE."""
    x, y = np.asarray(observed, float), np.asarray(predicted, float)
    if x.ndim != 1 or x.shape != y.shape or not len(x) or not np.isfinite([x, y]).all():
        raise ValueError("Two finite vectors of equal length are required.")
    e = y - x
    rmse = np.sqrt(np.mean(e ** 2))
    sst = np.sum((x - x.mean()) ** 2)
    return dict(n=len(x), r2=1-e@e/sst if np.ptp(x)>0 else np.nan, rmse=rmse,
                nrmse=rmse/np.ptp(x) if np.ptp(x)>0 else np.nan,
                mae=np.mean(abs(e)), bias=e.mean())


def decompose(observed_biomass, observed_hi, predicted_biomass, predicted_hi):
    """Split the signed error in harvested dry mass for any B × HI model."""
    b,h,B,H = [np.asarray(x,float) for x in
               (observed_biomass, observed_hi, predicted_biomass, predicted_hi)]
    if any(x.shape != b.shape for x in (h,B,H)) or b.ndim != 1 or not len(b):
        raise ValueError("Supply four aligned one-dimensional vectors.")
    if not np.isfinite([b,h,B,H]).all() or min(b.min(),B.min()) < 0:
        raise ValueError("Biomass must be nonnegative and all inputs finite.")
    if (h<0).any() or (h>1).any() or (H<0).any() or (H>1).any():
        raise ValueError("Expected HI fractions between zero and one.")
    a, c = h*(B-b), b*(H-h)
    return pd.DataFrame(dict(biomass_term=a, hi_term=c, interaction=(B-b)*(H-h),
                             net_error=B*H-b*h, opposing=a*c<0))


def _truth(v):
    if not {"observed_biomass","observed_tuber"}.issubset(v):
        raise ValueError("Supply observed_biomass and observed_tuber columns.")
    b,t = v.observed_biomass.to_numpy(float), v.observed_tuber.to_numpy(float)
    ok = np.isfinite(b) & np.isfinite(t)
    if "tuber_eligible" in v:
        ok &= v.tuber_eligible.to_numpy(bool)
    if not ok.any() or (b[ok]<=0).any() or ((t[ok]<0)|(t[ok]>b[ok])).any():
        raise ValueError("Valid reference tuber and positive total dry masses are required.")
    return b,t,ok


def ablation(visits, weather, **settings):
    """Evaluate all RUE/HI combinations and separately omit each correction."""
    b,t,ok = _truth(visits)
    rows = []
    cases = [(x,"SRG",x) for x in ["DD","CC","DC","CD"]]
    cases += [("DD",m,"omit_"+k) for m,k in [("RG","S"),("SG","R"),("SR","G")]]
    for configuration, modules, label in cases:
        y = potato.predict(visits,weather,configuration=configuration,modules=modules,**settings)
        for name,obs,mask in (("biomass",b,np.isfinite(b)),("tuber",t,ok)):
            rows.append(dict(model=label,target=name,**scores(obs[mask],y[name].to_numpy()[mask])))
    return pd.DataFrame(rows)


def potato_diagnostics(visits, weather, **settings):
    """Return paired substitution metrics and row-level error decomposition.

    S1/S3/S4 use all valid tuber observations. If field LAI is supplied, the
    five-way comparison uses only plots with a complete reference trajectory.
    """
    v = visits.copy().reset_index(drop=True)
    b,t,ok = _truth(v)
    y = potato.predict(v,weather,**settings)
    B,H = y.biomass.to_numpy(), y.hi.to_numpy()
    h = np.divide(t,b,out=np.full(len(v),np.nan),where=b>0)
    terms = decompose(b[ok],h[ok],B[ok],H[ok])
    ids = v.loc[ok,["experiment","plot","date"]].reset_index(drop=True)
    out = []
    models = {"S1":B*H,"S3":b*H,"S4":B*h}
    def add(selection, keep):
        base = scores(t[keep],models["S1"][keep])["rmse"]
        for name,p in sorted(models.items()):
            m = scores(t[keep],p[keep])
            change = 100*(1-m["rmse"]/base) if base>0 else np.nan
            out.append(dict(selection=selection,scenario=name,**m,reduction_pct=change))
    add("all",ok)
    if "reference_lai" in v:
        matched = v.groupby(["experiment","plot"]).reference_lai.transform(lambda x: x.notna().all()).to_numpy(bool)
        if (ok & matched).any():
            sub = v.copy()
            sub["lai"] = np.where(matched,v.reference_lai,v.lai)
            sub["root_share"] = y.root_share
            z = potato.predict(sub,weather,**settings)
            models.update(S2=z.tuber.to_numpy(),S5=z.biomass.to_numpy()*h)
            add("matched",ok&matched)
    return pd.DataFrame(out),pd.concat([ids,terms],axis=1)

