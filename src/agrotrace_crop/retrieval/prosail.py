"""Generate new PROSPECT-5 / 4SAIL lookup tables from unlabeled spectra."""
import numpy as np
from scipy.spatial import cKDTree

from . import _features

PARAMETERS = "N Cab Car Cbrown Cw Cm LAI ALA hspot SZA VZA RAA rsoil psoil skyl".split()
BOUNDS = {
    "potato": (
        [1.5, 10, 1, 0, .01, .003, 1, 30, .01, 20, 0, 0, 1, .3, .1],
        [2, 65, 16, .05, .03, .012, 7, 60, .1, 35, 0, 0, 1, .8, .2]),
    "wheat": (
        [1, 20, 0, 0, .005, .002, .05, 25, .01, 15, 0, 0, .5, 0, .1],
        [1.6, 80, 20, .1, .03, .012, 8.5, 70, .3, 60, 10, 180, 2, 1, .2]),
    "extended": (
        [1, 5, 0, 0, .004, .002, .05, 15, .01, 10, 0, 0, .15, 0, .05],
        [2.2, 90, 25, .7, .035, .02, 9, 85, .35, 68, 15, 180, 2, 1, .5]),
}
CAPS = (.11, .24, .17, .52, .72)


def sample_parameters(scenario, n, seed=20261218):
    """Draw n Latin hypercube samples. Supply a name or (lower, upper) bounds."""
    from scipy.stats import qmc
    limits = BOUNDS[scenario] if isinstance(scenario, str) else scenario
    limits = np.asarray(limits, dtype=float)
    if (n < 1 or limits.shape != (2, 15) or not np.isfinite(limits).all()
            or np.any(limits[1] < limits[0])):
        raise ValueError("Use positive n and 15 ordered, finite parameter bounds.")
    design = qmc.LatinHypercube(15, seed=seed).random(n)
    return design * (limits[1] - limits[0]) + limits[0]


def simulate(parameters):
    """Return n rows with five reflectance bands and the simulated LAI."""
    try:
        from prosail import run_prosail
    except ImportError as exc:
        raise ImportError("Install prosail==2.0.5 to generate new spectra.") from exc
    params = np.asarray(parameters, dtype=float)
    if params.ndim != 2 or params.shape[1] != 15 or not len(params) or not np.isfinite(params).all():
        raise ValueError("Expected a finite n x 15 matrix ordered as PARAMETERS.")
    bands = [(50, 16), (160, 16), (250, 16), (330, 16), (440, 26)]
    result = np.empty((len(params), 6))
    for i, p in enumerate(params):
        s = run_prosail(*p[:12], prospect_version="5", factor="ALL", rsoil=p[12], psoil=p[13])
        spectrum = (1-p[14])*s[0] + p[14]*s[3]
        result[i, :5] = [spectrum[c-h:c+h+1].mean() for c, h in bands]
        result[i, 5] = p[6]
    return result


def select_simulations(pools, target, random_per_pool=6500, extra=7000,
                       caps=CAPS, seed=20261218):
    """Keep the first pool and sample two auxiliary pools, then select neighbors.

    pools is a sequence of three (n, 6) arrays from simulate(). Target labels
    are neither required nor accepted. Returns (five-band reflectances, LAI).
    """
    target = _features(target)
    scale = target.std(0)
    if (scale < 1e-10).any():
        raise ValueError("The target sample must vary in all five bands.")
    if len(pools) != 3 or random_per_pool < 0 or extra < 0:
        raise ValueError("Supply three pools and non-negative selection counts.")
    arrays = [np.asarray(v, dtype=float) for v in pools]
    if any(v.ndim != 2 or v.shape[1] != 6 or len(v) == 0 for v in arrays):
        raise ValueError("Each pool needs five reflectances and one simulated LAI.")
    pool = np.vstack(arrays)
    x = pool[:, :5]
    groups = np.repeat(np.arange(3), [len(v) for v in arrays])
    rng = np.random.default_rng(seed)
    good = np.isfinite(pool).all(1) & (pool >= 0).all(1) & (x < np.asarray(caps)).all(1)
    chosen = set(range(len(arrays[0])))
    for group in [1, 2]:
        eligible = np.flatnonzero((groups == group) & good)
        if len(eligible) < random_per_pool:
            raise ValueError(f"Pool {group} is too small after reflectance screening.")
        chosen.update(rng.choice(eligible, random_per_pool, replace=False))
    goal = len(chosen) + extra
    eligible = np.flatnonzero(good & (groups != 0))
    if len(eligible) < goal-len(arrays[0]):
        raise ValueError("Insufficient screened candidates. Increase the pool sizes.")
    ids = np.flatnonzero(good)
    if extra:
        # Leave part of the budget for a global nearest-observation ordering.
        k = min(10, len(ids))
        nn = cKDTree(x[ids]/scale).query(target/scale, k=k)[1].reshape(len(target), k)
        threshold = goal - int(round(extra * 1300 / 7000))
        for rank in nn.T:
            if len(chosen) >= threshold:
                break
            fresh = np.setdiff1d(np.unique(ids[rank]), list(chosen))
            if len(fresh) > goal-len(chosen):
                fresh = rng.choice(fresh, goal-len(chosen), replace=False)
            chosen.update(fresh)
        dist = cKDTree(target/scale).query(x[ids]/scale)[0]
        for idx in ids[np.argsort(dist)]:
            if len(chosen) == goal:
                break
            chosen.add(idx)
    lut = pool[rng.permutation(sorted(chosen))]
    if not np.isfinite(lut[:, 5]).all() or np.min(lut[:, 5]) < 0:
        raise ValueError("Invalid simulated LAI in the retained samples.")
    return _features(lut[:, :5]), lut[:, 5]


def build_lut(target, sizes=(10000, 10000, 40000), seed=20261218,
              scenarios=("potato", "wheat", "extended"), **selection):
    """Generate a target-guided LUT. Full generation may take several minutes."""
    if len(sizes) != 3 or len(scenarios) != 3:
        raise ValueError("Supply three scenarios and their sample counts.")
    pools = [simulate(sample_parameters(s, n, seed+i))
             for i, (s, n) in enumerate(zip(scenarios, sizes))]
    return select_simulations(pools, target, seed=seed, **selection)

