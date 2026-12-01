import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.argv = ["fitting.py", "--data", "gas", "npq", "ecs", "--params", "v3e"]
import fitting as F
from fns import simulate_assimilation, simulate_ecs, simulate_npq1
from SALib.analyze import sobol
from SALib.sample import sobol as sobol_sample

BEST = "profile_likelihood/optimum.json" # start at optimum
N = 256 * 2  # base sample size (power of 2); runs = N * (D + 2)
WORKERS = 29
OUT = "sobol"
EXCLUDE = {"kf_tr_inactivation","kf_tr_activation","kf_ferredoxin_thioredoxin_reductase", 
           "gamma0", "gamma1", "gamma2", "gamma3", "k2_tr_inactivation", 
           "ksat_violaxanthin_deepoxidase", "ksat_lhc_protonation" }  
FIT_FACTOR = 2 # vary parameters by a factor 2
FIXED_FACTOR = 2
PH_TYPE = 0.5 # pH parameters are inside +- 0.5
PH_LIKE = ["pKreg", "ksat_violaxanthin_deepoxidase", "ksat_lhc_protonation", "KEA3_pH_reg"]
# range of additional not fitted parameters
EXTRA = {"kf_atp_synthase": (10,40), "kf_cyclic_electron_flow": (0.5,2), "PSII_total":(1.25,5), "PSI_total":(1.25,5),
         "kcat_rubisco_carboxylase":(2.72/2,2.72*2), "kcat_fbpase":(1.6/2, 1.6*2), "kcat_SBPase":(0.32/2, 0.32*2)}

# model output columns
delta_psi_col, delta_pH_col, pmf_col = "delta_psi", "deltapH_in_volts", "pmf_in_V"
output = ["pmf_in_V", "delta_psi", "deltapH_in_volts"]

SIMULATIONS = {"gas": simulate_assimilation, "npq": simulate_npq1, "ecs": simulate_ecs}
N_points = 500

def protocol_end(key):
    return F.DATASETS[key]["protocol"].index.total_seconds().to_numpy()[-1]

# define grid over protocol, so we have 500 timepoints at which sobol indices are calculated
GRIDS = {key: np.linspace(0, protocol_end(key), N_points) for key in SIMULATIONS}

# load in best set and bounds
best = json.load(open(BEST))["params"]
fit_lower = dict(zip(F.names, 10 ** F.lower))
fit_upper = dict(zip(F.names, 10 ** F.upper))

names, bounds = [], []
# iterate over the fitted parameters
for p in F.names:      
    if p in EXCLUDE: # skip if not included
        continue
    v = best[p]
    if p in PH_LIKE: # vary in that range if pH parameter
        low, high = v - PH_TYPE, v + PH_TYPE
    else:
        low, high = v / FIT_FACTOR, v * FIT_FACTOR
    low, high = max(low, fit_lower[p]), min(high, fit_upper[p])      # stay inside the fit bounds
    names.append(p)
    bounds.append([low, high] if p in PH_LIKE else [np.log10(low), np.log10(high)])

# additional model parameter
for p, (low, high) in EXTRA.items():
    names.append(p)
    bounds.append([np.log10(low), np.log10(high)])

problem = {"num_vars": len(names), "names": names, "bounds": bounds}

def to_params(x):
    params = {**F.FIXED, **best}
    for name, value in zip(names, x):
        params[name] = value if name in PH_LIKE else 10 ** value
    return params

def evaluate(x):
    result = []
    for key, simulate in SIMULATIONS.items():
        try:
            c, v = simulate(to_params(x), F.DATASETS[key]["protocol"])
            t = c.index.to_numpy(dtype=float)
            for var in output:
                result += list(np.interp(GRIDS[key], t, c[var].to_numpy(dtype=float)))
        except Exception as e:
            print(f"[{key}] failed: {type(e).__name__}: {e}", flush=True)
            result += [np.nan] * (len(output) * N_points)
    return result


N_out = len(SIMULATIONS) * len(output) * N_points # 1800

if __name__ == "__main__":

    os.makedirs(OUT, exist_ok=True)

    # create samples for sobol where each row of X is equivalent to a parameter set
    X = sobol_sample.sample(problem, N, calc_second_order=False, seed=1)
    print(f"{len(names)} parameters, {len(X)} simulations")

    y_file = os.path.join(OUT, "Y.npy")
    # check for sobol analysis result file, if existent load in 
    if os.path.exists(y_file):
        Y = np.load(y_file) 
    # if non-existent create new with all rows NaN
    else:
        np.full((len(X), N_out), np.nan)

    todo = np.where(np.all(np.isnan(Y), axis=1))[0] # all rows with NaN
    with ProcessPoolExecutor(WORKERS) as ex:
        for k in range(0, len(todo), 1000):
            rows = todo[k:k + 1000]
            # give workers parameter sets to evaluate
            Y[rows] = list(ex.map(evaluate, X[rows], chunksize=4))
            np.save(y_file, Y)

    # SALib cannot compute with NaN so if simulation failed replace with the column mean
    failed = np.any(np.isnan(Y), axis=1)
    print(f"failed: {failed.sum()} of {len(Y)}")
    Y = np.where(np.isnan(Y), np.nanmean(Y, axis=0), Y)

    Y = Y.reshape(len(Y), len(SIMULATIONS), len(output), N_points) # rows, protocol, variable, time
    results = {}
    for i, key in enumerate(SIMULATIONS):
        for j, var in enumerate(output):
            # empty holder for first and total order indices 
            S1 = np.full((len(names), N_points), np.nan)
            ST = np.full((len(names), N_points), np.nan)
            # at each 
            for k in range(N_points):
                # each different simulation, each output and at each timepoint
                y = Y[:, i, j, k]
                if np.var(y) == 0:
                    continue
                Si = sobol.analyze(problem, y, calc_second_order=False)
                S1[:, k] = Si["S1"]
                ST[:, k] = Si["ST"]
            results[f"{key}_{var}_S1"] = S1
            results[f"{key}_{var}_ST"] = ST
            
    np.savez(os.path.join(OUT, "sobol_time.npz"), names=np.array(names),
             **{f"grid_{key}": GRIDS[key] for key in SIMULATIONS}, **results)
