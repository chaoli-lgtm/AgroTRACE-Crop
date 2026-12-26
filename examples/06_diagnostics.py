"""Measure the effect of substituting field LAI, biomass or harvest index."""
import numpy as np
from agrotrace_crop import potato
from agrotrace_crop.diagnostics import ablation, potato_diagnostics

v, w = potato.synthetic()
v["reference_lai"] = v.lai * 0.90
v.loc[v["plot"] == "P01", "reference_lai"] = np.nan
print("Synthetic potato ablations")
print(ablation(v,w).round(4).to_string(index=False))
summary, terms = potato_diagnostics(v,w)
print(summary.round(4).to_string(index=False))
print("Fraction with opposing contributions", terms.opposing.mean())
assert np.allclose(terms.net_error, terms.biomass_term + terms.hi_term + terms.interaction)

