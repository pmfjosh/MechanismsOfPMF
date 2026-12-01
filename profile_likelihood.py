import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import fitting as F 
parser = argparse.ArgumentParser()

parser.add_argument("--params", default="v3")
parser.add_argument("--data", nargs="+", default=["gas", "npq", "ecs"])
parser.add_argument("--best", default=None, help="results JSON of the best fit")
parser.add_argument("--names", nargs="*", default=None, help="parameters to profile (default: all)")
parser.add_argument("--workers", type=int, default=29)
parser.add_argument("--out", default="profiles_pypesto")
parser.add_argument("--refine_only", action="store_true", help="only optimize and save optimum.json")
parser.add_argument("--maxfun_start", type=int, default=300)
args, _ = parser.parse_known_args()

sys.argv = ["fitting.py", "--data", *args.data, "--workers", str(args.workers), "--params", args.params]

if not args.best:
    raise SystemExit()
import pypesto
import pypesto.optimize as optimize
import pypesto.profile as profile
import logging
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
logging.getLogger("pypesto.profile").setLevel(logging.DEBUG)

os.makedirs(args.out, exist_ok=True)
# load in the needed variables from fitting: names, lower, upper
names = list(F.names) 
lower = F.lower
upper = F.upper
best = json.load(open(args.best))["params"] # load in best start, best case from multistart
x_best = np.clip(np.log10([best[p] for p in names]), lower + 1e-9, upper - 1e-9) # clipping so they are not at bounds
to_profile = args.names or names
executor = ProcessPoolExecutor(max_workers=args.workers)

try:
    jac = F.make_jac(executor)
    # noise calibration: weighted reduced chi2 at the best fit
    r_best = F.residuals(x_best) # WSSR
    s2 = float(np.sum(r_best ** 2)) / (len(r_best) - len(names)) # s2 for wssr in noise units
    scale = 1.0 / np.sqrt(s2)
    cache = {"x": None, "r": None}
    def res_scaled(x): # residuals at each  data point
        x = np.asarray(x, dtype=float)
        if cache["x"] is None or not np.array_equal(x, cache["x"]):
            cache["x"], cache["r"] = x.copy(), F.residuals(x) * scale
        return cache["r"]
    def sres_scaled(x): # sensitivity of the residuals to parameter change (jacobian) scaled by s
        return jac(np.asarray(x, dtype=float)) * scale
    def fun(x): # cost from residuals
        r = res_scaled(x)
        return 0.5 * float(np.sum(r ** 2))
    def grad(x): # gradient of the cost function, how does total residuals change with each parameter
        return sres_scaled(x).T @ res_scaled(x)

    # create pypesto objective to minimize the cost (fun)
    objective = pypesto.Objective(
        fun=fun, grad=grad,
        res=res_scaled, sres=sres_scaled,
        x_names=names)
    # create pypesto Problem, includes objective and the limitations like bounds and parameters to solve problem
    problem = pypesto.Problem(objective, lb=lower, ub=upper, x_guesses=[x_best], x_names=names)
    # optimizer to use for profile likelihood
    optimizer = optimize.ScipyOptimizer(method="ls_trf", tol=1e-6, options={"maxfun": 60})
    # profile likelihood options
    profile_options = profile.ProfileOptions(
        default_step_size_absolute=0.02, min_step_size_absolute=0.01, max_step_size_absolute=0.2,
        default_step_size_relative=0.0, min_step_size_relative=0.0, max_step_size_relative=0.0,
        delta_ratio_max=0.2,
        ratio_min=0.05)
    # create optimizer for initial optimization, before we start PL to ensure we are at the optimum
    opt_start = optimize.ScipyOptimizer(method="ls_trf", tol=1e-8, options={"maxfun": args.maxfun_start})
    # start initial optimization
    result = optimize.minimize(problem, optimizer=opt_start, n_starts=1, progress_bar=False)
    x_opt = result.optimize_result.list[0].x
    f_opt = result.optimize_result.list[0].fval
    print(f"optimum used for profiling: fval {f_opt:.4f} "
          f"(max change in log10 params vs. best file: {np.max(np.abs(x_opt - x_best)):.3g})", flush=True)
    # parameters from the initial optimization into log space
    opt_params = {n: float(10 ** v) for n, v in zip(names, x_opt)}
    # write parameters into json, to save and load in again
    with open(os.path.join(args.out, "optimum.json"), "w") as f:
        json.dump(dict(params=opt_params, fixed=F.FIXED, cost=float(f_opt * s2),
                       fval_scaled=float(f_opt), source=f"pypesto start optimization from {args.best}"),
                  f, indent=2)
    # quit if we only want to optimize
    if args.refine_only:
        raise SystemExit(0)

    # Profile likelihood
     #set confidence L = 95%
    conf_ratio = profile.chi2_quantile_to_ratio(0.95)
    for pname in to_profile:
        #create file for parameter that is profiled
        file_name = os.path.join(args.out, f"profile_{pname}.json")
        if os.path.exists(file_name):
            print(f"[{pname}] already done, skipping", flush=True)
            continue
        k = names.index(pname)
        t0 = time.time()
        # run profile likelihood for each parameter
        result = profile.parameter_profile(
            problem=problem, result=result, optimizer=optimizer,
            profile_index=[k], result_index=0, progress_bar=False,
            profile_options=profile_options
        )
        prof = result.profile_result.list[-1][k] #
        xs = np.asarray(prof.x_path)[k, :] # log10 values of the profiled parameter
        ratios = np.asarray(prof.ratio_path) 

        # calculate CI with pyPesto, but will be done later by hand 
        try:
            ci_lo, ci_hi = profile.calculate_approximate_ci(xs=xs, ratios=ratios,
                                                            confidence_ratio=conf_ratio)
            
        except Exception as e: # in case the profile doesnt cross threshold
            ci_lo, ci_hi = np.nan, np.nan

        # create dicitionary to write into json
        out = dict(
            parameter=pname, params_set=args.params, best_file=args.best, s2=s2,
            best_log10=float(x_opt[k]), best_value=float(10 ** x_opt[k]),
            bounds=[float(10 ** lower[k]), float(10 ** upper[k])],
            log10=xs.tolist(), value=(10 ** xs).tolist(),
            fval=np.asarray(prof.fval_path).tolist(), ratio=ratios.tolist(),
            x_path_all={n: (10 ** np.asarray(prof.x_path)[j, :]).tolist() for j, n in enumerate(names)},
            ci95_log10=[float(ci_lo), float(ci_hi)],
            ci95_value=[float(10 ** ci_lo) if np.isfinite(ci_lo) else None,
                        float(10 ** ci_hi) if np.isfinite(ci_hi) else None],
            runtime_h=(time.time() - t0) / 3600,
        )
        with open(file_name, "w") as f:
            json.dump(out, f, indent=2)
        # checking in case we find lower optimum during profiles to update parameters for next profiles and update optimum.json
        fpath = np.asarray(prof.fval_path)
        i_min = int(np.argmin(fpath))
        if fpath[i_min] < f_opt - 0.1:
            x_new = np.asarray(prof.x_path)[:, i_min]
            print(f"[{pname}] lower optimum found: fval {fpath[i_min]:.4f} < {f_opt:.4f}, "
                  f"updating reference", flush=True)
            f_opt, x_opt = float(fpath[i_min]), x_new
            r0 = result.optimize_result.list[0]
            r0["x"], r0["fval"] = x_new, f_opt
            with open(os.path.join(args.out, "optimum.json"), "w") as f:
                json.dump(dict(params={n: float(10 ** v) for n, v in zip(names, x_new)},
                               fixed=F.FIXED, cost=f_opt * s2, fval_scaled=f_opt,
                               source=f"minimum of profile {pname}"), f, indent=2)
        print(f"[{pname}] done: {len(xs)} points, CI95 = {out['ci95_value']}, "
              f"{out['runtime_h']:.2f} h", flush=True)
finally:
    executor.shutdown(cancel_futures=True)