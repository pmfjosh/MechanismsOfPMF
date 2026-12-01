import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
from mxlbricks import names as n
from scipy.optimize import least_squares, differential_evolution
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, message="overflow encountered in exp") # native version of function
from fns import DATASETS

# command line option for file
parser = argparse.ArgumentParser() # create object that reads command line
parser.add_argument("--start", default=None, help="JSON file with start parameters") # takes file with start values, default are fit_params from this file
parser.add_argument("--params", default="v1", choices=["v1"])
parser.add_argument("--data", nargs="+", default=["gas"],
                    help="one or more of: npq ecs gas (several = global fit)") # datasets used for the fit, e.g.: single: gas, double: gas npq, triplet: gas npq ecs
parser.add_argument("--workers", type=int, default=1) # number of parallel processes
parser.add_argument("--max_nfev", type=int, default=600) # max number of evalutions from least squares
parser.add_argument("--global_opt", action="store_true", help="run differential evolution first") # if True run global optimization before lq
parser.add_argument("--popsize", type=int, default=5) # arg for DE; points per generation = popsize * number of parameters
parser.add_argument("--de_iter", type=int, default=100) # arg for DE; max number of DE generations
parser.add_argument("--out", default="results", help="folder for output files") # output folder
args, _ = parser.parse_known_args() # reads the given args in command line and stores them

OUT_DIR = args.out # stores output folder in variable
os.makedirs(OUT_DIR, exist_ok=True) # creates the folder if it doesn't exist
PENALTY = 1e3 # penalty value for simulations that crashed
RUN_NAME = "_".join(args.data) # creates variable for the name of the run, depending on data used for fitting
CHI2_TARGET = 1.0          # stop once the real reduced chi² drops below this
DE_MAX_HOURS = 2.0
H = 1e-3
# class to end lq one chi^2 is below 1, so we dont wait on termination through lq conditions
class StopFit(Exception):
    """end the fit early when the target chi2 is reached."""

# function that puts output folder name infront of file name
def out_path(name):
    new_file = os.path.join(OUT_DIR, name)
    return new_file

# function to calculate residuals: Deviation from model simulations to data
def residuals(logx, active): # logx is array of the fitted parameters in log10 space
    params = {**FIXED, **dict(zip(names, 10 ** logx))} # transform parameter back to linear space and pairs value with correct parameter name to store in dict
    res = [] # saves residuals fo each dataset
    for d in active: # iterate over list of datasets: d is a dict containing mean, SEM, time, protocol and simulation function
        try:
            out = d["simulate"](params, d["protocol"]) # runs simulation of given data
            if d["name"] == "gas":
                c, v = out
                sim = np.interp(d["t"], c.index.to_numpy(dtype=float),
                                c["Assimilation"].to_numpy(dtype=float)) # match timepoints of simulation to measurement time
            elif d["name"] == "ecs":
                c, v = out
                dpsi = np.interp(d["t"], c.index.to_numpy(dtype=float),
                                 c["delta_psi"].to_numpy(dtype=float)) # matching timepoints
                # unit discrepancy between model and data; determine best linear mapping of model unit to data: data = a*dpsi+b
                A = np.column_stack([dpsi, np.ones_like(dpsi)]) # define matrix with dpsi and 1s for offset
                coef, *_ = np.linalg.lstsq(A, d["mean"], rcond=None) # lstsq finds the coef = [a, b] that minimize the sum of (data − (a·Δψ + b))²
                sim = A @ coef # conversion of dpsi to absorbance               
            else:
                sim = np.asarray(out, dtype=float).ravel() # flatten into 1d array; npq sim matches data
            if sim.shape != d["mean"].shape or not np.all(np.isfinite(sim)): # checking for same amount of timepoints
                raise ValueError(f"bad output: shape {sim.shape}, expected {d['mean'].shape}")
            res.append((d["mean"] - sim) / d["sem"] / np.sqrt(len(d["mean"]))) # residuals; divide by SEM of data to compensate for unit difference in data and then division by root of amount of timepoints for different amount of timepoints
        except Exception as e:
            print(f"[{d['name']}] simulation failed: {e}", flush=True)
            res.append(np.full(d["mean"].shape, PENALTY))
    return np.concatenate(res)

# function for turning residuals in a scalar value for DE to use
def cost(logx): 
    r = residuals(logx)
    return 0.5 * np.sum(r ** 2) # squared so deviations in both directions count equally and devations are disproportionally penalized
    # 0.5 as factor because least_squares does the same so DE and lq are directly comparabale

# function to calculate reduced chi2 as statistical measure of the goodness of the fit
def real_chi2_red(r):

    chi2, i = 0.0, 0
    for nk in N_DATAPOINTS:
        rk = r[i:i + nk] * np.sqrt(nk) # back to (data - model) / SEM so no weighting to length of data
        chi2 += np.sum(rk ** 2) # standard chi2
        i += nk
    return chi2 / (N_TOTAL - len(names)) # divide by degrees of freedom for reduced chi2

# same as residuals, but writes into a file so progress can be watched while fits run
def residuals_logged(logx):
    r = residuals(logx)
    cost = 0.5 * np.sum(r ** 2)
    BEST["nfev"] += 1
    with open(out_path(f"progress_{RUN_NAME}.csv"), "a") as f:
        f.write(",".join(map(str, 10 ** logx)) + f",{cost}\n")
    if cost < BEST["cost"]:
        BEST.update(cost=cost, x=logx.copy(), r=r.copy())
        if real_chi2_red(r) < CHI2_TARGET:
            raise StopFit(f"target reached: reduced chi2 = {real_chi2_red(r):.3f}")
    return r

active = []
for key in args.data:
    d = DATASETS[key]
    loaded = d["load"]()
    mean, sem = loaded[0], loaded[1]
    t_data = loaded[2] if len(loaded) > 2 else None
    active.append(dict(name=key, mean=mean, sem=np.maximum(sem, d["sem_floor"]),
                       t=t_data, simulate=d["simulate"], protocol=d["protocol"]))


fit_params = {
    "ClCe_ATP_threshold": (0.1, 0.001, 0.5),
    "Cl_leak_PQ": (12, 6, 15),
    "K_delta_psi_treshold": (0.081468073076241584, 1e-3, 0.1),
    "VCCN_delta_psi_treshold": (0.080009009793326773, 1e-3, 0.1),
    "k_Cl_leak": (50, 1e-1, 1e2),
    "k_NDH1": (1, 1e-2, 10),
    "perm_K": (1.6, 0.1, 100),
    "k_VCCN1": (5, 0.1, 100),
    "k_ClCe": (0.5, 1e-2, 1),
    "KEA3_pH_reg": (7.69, 7.4, 8),
    "k_KEA": (50, 10, 100),
    "pKreg": (6.3, 6.3, 7),
    "kActATPase": (0.1, 1e-4, 1),
    "kDeactATPase": (0.002, 0.0001, 0.1),
    "gamma0": (0.02379, 1e-3, 1),
    "gamma1": (0.66, 1e-3, 10),
    "gamma2": (1.851, 1e-3, 10),
    "gamma3": (0.6, 1e-3, 10),
    "ksat_violaxanthin_deepoxidase": (6.2, 5.5, 6.5),
    "kf_violaxanthin_deepoxidase": (0.003849, 1e-5, 1),
    "kf_zeaxanthin_epoxidase": (0.0008757, 1e-5, 1),
    "ksat_lhc_protonation": (6.3, 5.5, 6.5),
    "kf_lhc_deprotonation": (0.07647, 1e-3, 1),
    "kf_lhc_protonation": (0.3422, 1e-3, 1),
    "K_total": (60, 25, 1e2),
    "Cl_total": (50, 1, 50),
    n.kh(n.violaxanthin_deepoxidase()): (4, 1, 20),
    n.kh(n.lhc_protonation()): (6.4, 1, 20),
    n.kf(n.ferredoxin_thioredoxin_reductase()): (0.167, 1e-3, 5),
    "k2_tr_inactivation": (0.038, 1e-3, 1),
    n.kf(n.tr_activation()):(0.0003237, 1e-5, 0.1),
    n.kf(n.tr_inactivation()):(0.000822, 1e-5, 1),
}

fixed_params = {
    "KEA3_ATP_treshold": 0.01,
    "b6f_content": 1,
    "bH": 200, 
    "stroma_buffering": 500,
    "volts_per_charge": 0.000769481926574965,
    "max_b6f": 300
}


FIXED = {}
sets = {"v1": (fit_params, fixed_params)} # can be extended in case you would want to investigate more parameter

if args.params in sets:
    fit_params, FIXED = sets[args.params]

names = list(fit_params)
start = []
lower = []
upper = []
for p in names:
    start.append(np.log10(fit_params[p][0]))
    lower.append(np.log10(fit_params[p][1]))
    upper.append(np.log10(fit_params[p][2]))

#start = np.log10([fit_params[p][0] for p in names])
#lower = np.log10([fit_params[p][1] for p in names])
#upper = np.log10([fit_params[p][2] for p in names])

start = np.clip(start, lower + 1e-9, upper - 1e-9)

if args.start: # loads in a different starting point then fit params if given
    start = []
    with open(args.start) as f:
        parameter_start = json.load(f) # needs to be .json
    parameter_start = parameter_start.get("params", parameter_start) # json file needs to have a dict called "params" in which the wanted starting parameter are stored 
    for p in names:
        start.append(np.log(parameter_start.get(p, fit_params[p][0])))
    #start = np.array([np.log10(parameter_start.get(p, fit_params[p][0])) for p in names])
    start = np.clip(start, lower + 1e-9, upper - 1e-9) # if start is close to bounds, can cause error, therefore we make it stay inside by a small amount
    print(f"Start values from {args.start}", flush=True)

N_DATAPOINTS = [len(d["mean"]) for d in active]  #list with lenghts of each dataset
N_TOTAL  = sum(N_DATAPOINTS) #total length
BEST = {"cost": np.inf, "x": None, "r": None, "nfev": 0}

# calculate jacobian: matrix with one row per slightly perturbed parameter +1 for unchanged; 
# needs to be nested because lq calls jac with only parameter vector as arg; but we need to pass the pool of worker to jac for running it in parallel
# each entry tells you the change of the residual when the parameter changes -> guides the optimizer in the correct direction
def make_jac(executor):
    def jac(logx):
        xs = [logx] + [logx + H * np.eye(len(logx))[i] for i in range(len(logx))]
        rs = list(executor.map(residuals, xs)) if executor else [residuals(x) for x in xs] # simulate the 38 in parallel or sequentially with xs
        r0 = rs[0] # unchanged parameter set
        cols = []
        for name, r in zip(names, rs[1:]):
            if np.any(r == PENALTY) and not np.any(r0 == PENALTY): # if simulation fails
                print(f"jac: perturbation of {name} failed, column set to 0", flush=True)
                cols.append(np.zeros_like(r0))
            else:
                cols.append((r - r0) / H) # calculates residuals with change - residuals without change / H for a rate of change (derivative)
        return np.column_stack(cols) # tables the columns
    return jac

# function to write results into .json
def save_results(x, r, status, message, jac=None, runtime=0.0):
    best = dict(zip(names, (10 ** x).tolist())) # converts parameter back to linear values
    # create dictionary with everything to save
    out = dict(data=args.data, param_set=args.params, integrator=os.environ.get("MXL_INTEGRATOR", "native"), fixed=FIXED, params=best, cost=float(0.5 * np.sum(r ** 2)),
               chi2_red_real=float(real_chi2_red(r)), status=status,
               message=message, nfev=BEST["nfev"], runtime_h=runtime / 3600)
    with open(out_path(f"results_{RUN_NAME}.json"), "w") as f: # save dict
        json.dump(out, f, indent=2)
    if jac is not None:
        np.save(out_path(f"jac_{RUN_NAME}.npy"), jac) # save jacobian
    print(json.dumps(out, indent=2), flush=True)

_de_t0 = time.time()

# stop DE from running to long: max 2 hours
def de_callback(*args, **kwargs):
    """Stop DE after DE_MAX_HOURS. Returning True ends the optimization."""
    return (time.time() - _de_t0) / 3600 > DE_MAX_HOURS

if __name__ == "__main__": # only run this code when started from this file and not imported; its imported by the workers in windows, same if we import function from this file
 
    print(f"Fitting {len(names)} parameters to {args.data} with {args.workers} worker(s)", flush=True)
    t0 = time.time()
    # create pool of workers if workers > 0
    executor = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    x_start = start # write start for optimization
    try:
        if args.global_opt: # if we ant DE first
            print("Differential evolution ...", flush=True)
            de = differential_evolution(
                cost,
                bounds=list(zip(lower, upper)),
                x0=start,
                popsize=args.popsize,
                maxiter=args.de_iter,
                tol=1e-3,
                init="latinhypercube",
                polish=False,
                updating="deferred",
                workers=executor.map if executor else 1,
                seed=0,
                disp=True,
                callback=de_callback
            )
            x_start = de.x # overwrites start for lq to run on
            np.save(out_path(f"de_best_{RUN_NAME}.npy"), de.x) # saves best DE run
            print(f"DE done: cost {de.fun:.4g}, {de.nfev} evaluations", flush=True)

        res = least_squares(residuals_logged, x_start, jac=make_jac(executor),
                            bounds=(lower, upper), x_scale=1.0,
                            ftol=1e-6, xtol=1e-10, max_nfev=args.max_nfev, verbose=2)
        save_results(res.x, res.fun, int(res.status), res.message,
                     jac=res.jac, runtime=time.time() - t0)
    except (StopFit, KeyboardInterrupt) as e: # interrupt optimization when chi2 is reached or ctrl+c on keyborard
        msg = str(e) if isinstance(e, StopFit) else "interrupted by user"
        print(msg, flush=True)
        if BEST["x"] is not None:
            save_results(BEST["x"], BEST["r"], -1, msg, runtime=time.time() - t0)
    finally: # finally runs in every case: shutsdown worker pool, to end all active and queued proceses
        if executor:
            executor.shutdown(cancel_futures=True)


