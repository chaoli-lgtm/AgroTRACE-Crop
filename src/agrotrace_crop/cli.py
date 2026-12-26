"""AgroTRACE-Crop offline command line and Windows application backend."""
import argparse
import json
import os
from pathlib import Path
import sys

from . import __version__


def _parser():
    p = argparse.ArgumentParser(prog="agrotrace",description="UAV canopy retrieval, regional transfer and crop adaptation")
    p.add_argument("--version",action="version",version="AgroTRACE-Crop " + __version__)
    subs = p.add_subparsers(dest="action",required=True)
    for name, help_text in [
        ("demo","Run the offline examples on artificial observations"),
        ("templates","Write synthetic CSVs, empty headers and a custom crop profile"),
        ("lai","Predict LAI from five reflectance fractions and check spectral coverage"),
        ("regional","Run MST-Net Pro and the frozen potato model"),
        ("potato","Use an existing LAI series with the potato model"),
        ("fit-potato","Fit shared potato coefficients on labeled sources"),
        ("validate","Hold out one complete source group at a time"),
        ("wheat","Fit one wheat production split and predict its test plots"),
        ("adapt-wheat","Refit LAI heads on a separate wheat LAI trial"),
        ("sensitivity","Run fixed and refitted wheat sensitivity scenarios"),
        ("custom","Predict with a crop profile or fit it on the training split"),
        ("diagnostics","Run potato ablations, substitutions and error decomposition"),
        ("map","Make potato maps from a registered five-band GeoTIFF schedule")]:
        sub = subs.add_parser(name, help=help_text)
        sub.add_argument("--out",type=Path,required=True,help="Output directory")
        if name in ("templates","demo"):
            continue
        sub.add_argument("--input",type=Path,required=True,help="Visits or map schedule CSV")
        if name!="lai":
            sub.add_argument("--weather",type=Path,required=True,help="Daily weather CSV")
        if name in ("lai","regional","map"):
            sub.add_argument("--model",choices=["joint","hebei","chongqing","zhejiang"],default="joint")
        if name in ("regional","potato","diagnostics"):
            sub.add_argument("--parameters",default="shared",help="shared, loo1 to loo6, or a fitted JSON file")
            sub.add_argument("--exclude-roots",action="store_true")
        if name=="potato":
            sub.add_argument("--modules",default="SRG",help="Subset of S, R and G")
            sub.add_argument("--configuration",default="DD",choices=["CC","DC","CD","DD"])
        if name=="validate":
            sub.add_argument("--group",default="experiment")
        if name in ("wheat","adapt-wheat","sensitivity"):
            sub.add_argument("--auxiliary",choices=["ndre","nir"],default="ndre",
                             help="Use NDVI with standard NDRE (default) or NIR reflectance (legacy comparison)")
        if name=="wheat":
            sub.add_argument("--scenario",choices=["S1","S2"],default="S2")
        if name=="adapt-wheat":
            sub.add_argument("--labels",type=Path,required=True,help="Independent wheat LAI calibration CSV")
        if name=="custom":
            sub.add_argument("--profile",type=Path,help="Crop definition in JSON")
            sub.add_argument("--fit",action="store_true")
        if name=="map":
            sub.add_argument("--scale",type=float,default=1.0)
    return p


def _csv(path):
    import pandas as pd
    return pd.read_csv(path,encoding="utf-8-sig",dtype={"plot":str,"experiment":str,"cultivar":str})


def _write(d,name,frame):
    frame.to_csv(d/(name+".csv"),index=False,encoding="utf-8",date_format="%Y-%m-%d",float_format="%.10g")
    print(f"  {name}.csv     {len(frame)} rows",flush=True)


def _json(d,name,data):
    (d/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def templates(folder):
    import pandas as pd
    from . import potato,wheat,custom
    from .transfer import BANDS
    p, pw = potato.synthetic()
    h, hw = potato.synthetic("highland",seed=331)
    w, ww = wheat.synthetic()
    c, cw = custom.synthetic()
    p["reference_lai"] = p.lai * .90
    target = h.drop(columns=["lai","observed_biomass","observed_tuber"])
    data = dict(spectra=target[BANDS],potato_visits=p,potato_weather=pw,
                regional_visits=target,regional_weather=hw,wheat_visits=w,
                wheat_weather=ww,wheat_labels=wheat.synthetic_lai(),custom_visits=c,custom_weather=cw)
    data["validation_visits"] = pd.concat([p.drop(columns="reference_lai"),h],ignore_index=True)
    data["validation_weather"] = pd.concat([pw,hw],ignore_index=True)
    for where in ("synthetic","templates"):
        dest = folder / where
        dest.mkdir(parents=True, exist_ok=True)
        for key, frame in data.items():
            _write(dest,key,frame if where=="synthetic" else frame.iloc[:0])
    custom.Crop.load().save(folder/"maize.json")


def _demo(d):
    import pandas as pd
    import numpy as np
    from . import potato, wheat, custom, diagnostics, mapping
    from .transfer import transfer
    print("Synthetic demonstration. These outputs are not field performance estimates.", flush=True)
    templates(d/"inputs")
    v,w = potato.synthetic("highland",seed=331)
    data,info = transfer(v,w,model="hebei")
    _write(d,"regional",data)
    _json(d,"spectral_coverage",info)
    if not np.allclose(data.biomass*data.hi,data.tuber):
        raise ValueError("Mass balance check failed.")
    v,w = potato.synthetic()
    v["reference_lai"] = v.lai * .90
    _write(d,"potato",potato.predict(v,w))
    _write(d,"ablation",diagnostics.ablation(v,w))
    sub,terms = diagnostics.potato_diagnostics(v,w)
    _write(d,"substitutions",sub)
    _write(d,"error_terms",terms)
    v,w = wheat.synthetic()
    _write(d,"wheat_features",v[["plot","date"]].join(wheat.spectral_features(v)))
    _json(d,"wheat_settings",{"auxiliary":"ndre","action":"demo","lai":"S1-S5"})
    results = []
    for scenario in ("S1","S2"):
        _write(d,"wheat_"+scenario,wheat.predict(v,w,scenario))
        results.append(wheat.evaluate(v,w,scenario).assign(scenario=scenario))
    _write(d,"wheat_comparison",pd.concat(results))
    _write(d,"wheat_sensitivity",wheat.sensitivity(v,w,permutations=2))
    _write(d,"custom_crop",custom.demo())
    paths = mapping.demo(d/"maps")
    print(f"  Spatial example     {len(paths)} files")
    (d/"README.txt").write_text(
        "Synthetic example outputs only. Start with regional.csv, wheat_comparison.csv and custom_crop.csv.\n"
        "All dry masses are g per square metre. AIPAR is MJ per square metre. HI is a fraction.\n"
        "Synthetic input files are in inputs/synthetic. Blank headers are in inputs/templates.\n",
        encoding="utf-8")


def run(a):
    from . import custom, diagnostics, potato, transfer, wheat
    d=a.out.resolve()
    d.mkdir(parents=True,exist_ok=True)
    action=a.action
    if action=="demo":
        return _demo(d)
    if action=="templates":
        return templates(d)
    v=_csv(a.input)
    if action=="lai":
        from .retrieval import predict_lai,simulation,spectral_coverage
        x=transfer.spectra(v)
        _write(d,"lai",v.assign(lai_pred=predict_lai(x,a.model)))
        return _json(d,"spectral_coverage",spectral_coverage(simulation()[0],x))
    w=_csv(a.weather)
    if action=="fit-potato":
        if "split" in v and not v.split.eq("train").all():
            raise ValueError("Use calibration plots only.")
        return _json(d,"fitted_potato",potato.calibrate(v,w))
    if action=="validate":
        return _write(d,"group_validation",transfer.validate_groups(v,w,a.group))
    if action=="map":
        from .mapping import potato_maps
        v["path"]=[str((a.input.parent / p).resolve()) for p in v.path]
        return potato_maps(v,w,d,model=a.model,scale=a.scale)
    if action in ("regional","potato","diagnostics"):
        params=a.parameters
        if params.endswith(".json"):
            params=json.loads(Path(params).read_text(encoding="utf-8-sig"))
        kw=dict(parameters=params,exclude_roots=a.exclude_roots)
        if action=="regional":
            y,info=transfer.transfer(v,w,a.model,**kw)
            _write(d,"regional",y)
            return _json(d,"spectral_coverage",info)
        if action=="potato":
            return _write(d,"potato",potato.predict(v,w,configuration=a.configuration,modules=a.modules,**kw))
        sub,terms=diagnostics.potato_diagnostics(v,w,**kw)
        _write(d,"substitutions",sub)
        _write(d,"error_terms",terms)
        return _write(d,"ablation",diagnostics.ablation(v,w,**kw))
    if action=="custom":
        profile=custom.Crop.load(a.profile)
        if a.fit:
            if "split" not in v or set(v.split)!={"train","test"} or v.groupby("plot").split.nunique().max()!=1:
                raise ValueError("Assign whole plots to train or test for calibration.")
            profile=custom.calibrate(v[v.split=="train"],w,profile)
            profile.save(d/"fitted_crop.json")
            v=v[v.split=="test"]
        return _write(d,"custom_crop",custom.predict(v,w,profile))
    if action in ("wheat","adapt-wheat","sensitivity"):
        print("Wheat canopy features: NDVI and",a.auxiliary.upper())
        selected = wheat.spectral_features(v, a.auxiliary)
        _write(d,"wheat_features",v[["plot","date"]].join(selected))
        _json(d,"wheat_settings",{"auxiliary":a.auxiliary,"action":action,"lai":getattr(a,"scenario","local" if action=="adapt-wheat" else "S1-S5")})
    if action=="wheat":
        return _write(d,"wheat_"+a.scenario,wheat.predict(v,w,a.scenario,auxiliary=a.auxiliary))
    if action=="adapt-wheat":
        lai,oof=wheat.adapt_local(_csv(a.labels),v)
        _write(d,"wheat_lai_validation",oof)
        return _write(d,"wheat_local",wheat.predict(v,w,lai=lai,auxiliary=a.auxiliary))
    if action=="sensitivity":
        return _write(d,"wheat_sensitivity",wheat.sensitivity(v,w,auxiliary=a.auxiliary))
    raise ValueError("Unknown action.")


def main(argv=None):
    for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ.setdefault(variable,"1")
    args=_parser().parse_args(argv)
    try:
        run(args)
        print("Completed. Results in",args.out.resolve())
        return 0
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ImportError) as exc:
        print("Cannot complete request.",exc,file=sys.stderr)
        return 2

