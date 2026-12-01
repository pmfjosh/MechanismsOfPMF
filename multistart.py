import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc
import fitting as F  
# command line option for file
parser = argparse.ArgumentParser()
parser.add_argument("--data", nargs = "+", default = ["gas", "npq", "ecs"])
parser.add_argument("--params", default = "v1", choices = ["v1"])
parser.add_argument("--workers", type = int, default = 30)
parser.add_argument("--screen", type = int, default = 500)
parser.add_argument("--starts", type = int, default = 36)
parser.add_argument("--max_nfev", type = int, default = 80)
parser.add_argument("--include", default = "results_triplet/results_gas_npq_ecs.json",)
parser.add_argument("--out", default = "results_multistart")
parser.add_argument("--seed", type = int, default = 0)
args, _ = parser.parse_known_args()
 
# same setup as fitting.py
sys.argv = ["fitting.py", "--data", *args.data, "--workers", str(args.workers), "--params", args.params]

FTOL = 1e-6
XTOL = 1e-10
X_SCALE = 1.0

def cost(r):
    return 0.5 * np.sum(r ** 2)

def is_penalty(r):
    return bool(np.any(r == F.PENALTY))

def real_chi2(r):
    return float(F.real_chi2_red(r)) if hasattr(F, "real_chi2_red") else float("nan")

os.makedirs(args.out, exist_ok=True) # creates folder if none existent
names = F.named
lower = F.lower
upper = F.upper 
print(f"Multistart on {args.data}: {len(names)} parameters", flush=True)

executor = ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=50) #creates worker pool
try:
    sample_file = os.path.join(args.out, "sampling.npz") # create filepath to sampling results
    if os.path.exists(sample_file): # if screening completed once, loads in the results of that
        s = np.load(sample_file)
        X, costs, failed = s["X"], s["costs"], s["failed"]
        print(f"Loaded screening: {len(X)} points", flush=True)
    else: # if screening was not run:
        # generate the screening points for the multistart optimization
        # give amount of parameters and seed for same points, if you re-sample
        # latin hypercube divided parameter range into N intervals for N points, taking one point per interval
        X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=args.seed).random(args.screen),
                      lower, upper)
        t0 = time.time()
        res = list(executor.map(F.residuals, X))
        costs = []
        failed = []
        for r in res:
             cost.append(0.5 * np.sum(r ** 2))
             failed.append(bool(np.any(r == F.PENALTY)))
        #costs = np.array([cost(r) for r in res])
        #failed = np.array([is_penalty(r) for r in res])
        np.savez(sample_file, X=X, costs=costs, failed=failed) # save screening file
        print(f"Screening done in {(time.time() - t0) / 3600:.2f} h,", flush=True)
        
    starts = []
    x0 = []
    # include best fit from the previous fitting procedure as additional start 
    if args.include and os.path.exists(args.include):
        p0 = json.load(open(args.include))["params"] # load parameters
        for n in names:
            x0.append(np.log10(p0[n]))
        #x0 = np.log10([p0[n] for n in names]) # transform to log10 space
        starts.append(("fit", np.clip(x0, lower + 1e-9, upper - 1e-9)))
    
    # get list of indices with succesful screening points
    ok = np.where(~failed)[0] # failed is the arry with one entry per screening point, true if simulation failed ~inverts the bool: True for succes
    
    # random number with same seed for reproducability
    rng = np.random.default_rng(args.seed) 
    # define distribution of starts
    number_best = args.starts // 2 # half of starts for multistart: best screening points
    number_distance = args.starts // 4  # quarter: as far apart from each other
    number_random = args.starts - number_best - number_distance # rest: random successful points
    ranked = ok[np.argsort(costs[ok])] # sorting the succesful screening points from best to worst
    chosen = list(ranked[:number_best]) # choose half of to optimize from the best starts
    # normalize screening points, becausey they span vastly different orders of magnitude, used later for distance based parameter sets
    X_norm = (X - lower) / (upper - lower)
    candidates = list(ranked[number_best:]) # remaining candidates
    for i in range(number_distance): # get screening points, that are as far apart from the chosen as possible
        if not candidates:
            break
        # simple subtraction paris the rows one by one: canditate 1 with chosen point 1 and so on
        # extra axes to make all combinations: candidates with shape (x,1,37) and chosen with shape(1,y,37)
        # by subtraction numpy stretches the size 1 axes: each candidate row is repeated y times and sheet of chosen points is repeated x times
        # results is a stack (x,y,37) where each x is the difference to each of y chosen points
        # from that compute length of each vector of the 37 parameters, to get euclidean distance from each candidate to each chose point
        # then for each candidate take smallest of the y distances, so d = distance of each candidate to its nearest chosen point
        d = np.min(np.linalg.norm(X_norm[candidates][:, None, :] - X_norm[chosen][None, :, :], axis=2), axis=1)
        # finds candidate whose nearest chosen point is the farthest away, remove from the canditate pool and add to chosen pool
        chosen.append(candidates.pop(int(np.argmax(d))))
    rest = [i for i in ok if i not in chosen] # get rest of succesful screening points, that were not chosen
    chosen += list(rng.choice(rest, size=min(number_random, len(rest)), replace=False)) # randomly (with fixed seed) choose n_rand points
    # build start list for optimization, that includes screening index and parameters
    for i in chosen:
        starts.append((f"screen_{i}", X[i]))

    # builds jacobian function from fitting
    jac = F.make_jac(executor)
    # iterate over all starts chosen from screening
    for k, (label, x0) in enumerate(starts):
        fname = os.path.join(args.out, f"start_{k:02d}.json") # create filename of start
        if os.path.exists(fname): # check if alreadly complete, so no repetition
            continue

        t0 = time.time()
        r0 = F.residuals(x0) # residuals at start
        # same residual function as for fitting with same args and value, so it can be compared to optimization from before
        try:
            res = least_squares(F.residuals, x0, jac=jac, bounds=(lower, upper),
                                x_scale=X_SCALE, ftol=FTOL, xtol=XTOL,
                                max_nfev=args.max_nfev, verbose=1)
            # create dict where results are stored
            out = dict(label=label, fixed=F.FIXED, start_cost=cost(r0), cost=float(res.cost),
                       chi2_red_real=real_chi2(res.fun), status=int(res.status),
                       message=res.message, nfev=int(res.nfev),
                       runtime_h=(time.time() - t0) / 3600,
                       start_params=dict(zip(names, (10 ** x0).tolist())),
                       params=dict(zip(names, (10 ** res.x).tolist())))
            # if fail, record error
        except Exception as e:
            out = dict(label=label, fixed=F.FIXED, start_cost=cost(r0), cost=float("nan"),
                       message=f"failed: {e}", runtime_h=(time.time() - t0) / 3600,
                       start_params=dict(zip(names, (10 ** x0).tolist())))
        # writes results dict into json
        with open(fname, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[{k:02d}] done: cost {out['cost']:.4g}, {out['message']}, "
              f"{out['runtime_h']:.2f} h", flush=True)
# shutdown workers and queued work
finally:
    executor.shutdown(cancel_futures=True)