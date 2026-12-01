import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sobol as S

PARS = None # default: is top total order indice parameters, if npt need to adapt settings function
TOP = 6 # number of top
RANK_BY = "ecs_pmf_in_V_ST" # what to rank by
NVAL = 7 # evaluation per parameter (6 + 1 reference)
FACTORS = np.geomspace(0.5, 2, NVAL) # normal parameters
SHIFTS = np.linspace(-0.5, 0.5, NVAL) # pH parameters
NUMBER_BG = 200 # number of random parameter sets to mimic sobol
PROT = "ecs" # over whcih protocol to rund
OUT = f"{S.OUT}_fixed_background"

# bounds from sobol
bounds = np.array(S.problem["bounds"], dtype=float)
rng = np.random.default_rng(2)
BACKGROUNDS = rng.uniform(bounds[:, 0], bounds[:, 1], size=(NUMBER_BG, len(S.names)))   # same space as Sobol


#  same function as in sobol but for ecs only
def evaluate_ecs(x):
    try:
        c, v = S.SIMULATIONS[PROT](S.to_params(x), S.F.DATASETS[PROT]["protocol"])
        t = c.index.to_numpy(dtype=float)
        return np.concatenate([np.interp(S.GRIDS[PROT], t, c[var].to_numpy(dtype=float))
                               for var in S.output])
    except Exception as e:
        print(f"failed: {type(e).__name__}: {e}", flush=True)
        return np.full(len(S.output) * S.N_points, np.nan)

# load in sobol results and rank parameters by total order indices
def top_parameters():
    d = np.load(os.path.join(S.OUT, "sobol_time.npz"))
    st = np.nanmean(d[RANK_BY], axis=1)
    names = list(d["names"])
    order = np.argsort(st)[::-1][:TOP]
    return [names[k] for k in order]

def settings(par):
    i = S.names.index(par)
    lo, hi = bounds[i]
    v = S.best[par]
    if par in S.PH_LIKE:
        vals = np.clip(v + SHIFTS, lo, hi) #clips them to stay inside bounds
        vals = np.unique(np.round(vals, 6)) # make unique values in case of narrow bounds
        labels = [f"{x - v:+.2f}" if not np.isclose(x, v) else "reference" for x in vals]# create labels for each value, reference is the closest to v
    else:
        vals = np.clip(np.log10(v * FACTORS), lo, hi)
        vals = np.unique(np.round(vals, 6))
        labels = [f"x{10 ** x / v:.2g}" if not np.isclose(10 ** x, v) else "reference" for x in vals]
    return list(vals), labels


os.makedirs(OUT, exist_ok=True)
pars = PARS
if pars is None:
    print(f"TOP {TOP} parameters by {RANK_BY}:")
    pars = top_parameters()
for par in pars:
    if par not in S.names: # should be analyzed in sobol before this
        continue
    f_out = os.path.join(OUT, f"{par}.npz")
    if os.path.exists(f_out): #checking if already done for this parameter
        continue
    i = S.names.index(par)
    values, labels = settings(par)
    results = {}
    with ProcessPoolExecutor(S.WORKERS) as ex:
        for val, lab in zip(values, labels):
            X = BACKGROUNDS.copy()
            X[:, i] = val
            Y = np.array(list(ex.map(evaluate_ecs, X, chunksize=4)), dtype=float)
            results[lab] = Y.reshape(NUMBER_BG, len(S.output), S.N_points)
    np.savez(f_out, labels=np.array(labels), values=np.array(values),
             reference=S.best[par], ph_like=par in S.PH_LIKE,
             outputs=np.array(S.output), grid=S.GRIDS[PROT], best_file=S.BEST,
             **{f"Y_{lab}": Y for lab, Y in results.items()})