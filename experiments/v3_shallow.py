"""Section 5 fits, direct ADMM comparisons and Fig. 3 ablations on fresh draws."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from ssmtl import Problem, fit_cascade
from .shallow import split, standardize, load_pool, score
from .v2_shallow import design, parameters, CONFIG, MODES, structural

SEEDS = tuple(range(4101, 4111))


def run_one(name, seed, raw, ablate=False):
    # Freeze V2 strengths across input designs and variants to isolate the changes.
    for representation in (("raw",) if ablate else ("raw", "mapped")):
        train, val, test = standardize(raw) if representation == "raw" else design(name, raw)
        problem = Problem(*train)
        variants = MODES[1:] if ablate else ("full",)
        for variant in variants:
            kw = parameters(name, variant)
            settings = {k: kw[k] for k in ("gamma1", "gamma2", "phi", "h", "mode")}
            solvers = ["cascade"] if representation == "raw" else ["cascade", "admm", "absolute"]
            for solver in solvers:
                start = perf_counter()
                diff = "absolute" if solver == "absolute" else "squared"
                if solver == "cascade":
                    fit, log = fit_cascade(problem, **settings, mu=1.e-4,
                                           tol=1.e-4, max_iter=2000)
                    details = [log.smoothing, log.group_count, log.objective[-1],
                               log.gradient_inf, " ".join(map(str, log.steps))]
                else:
                    fit = problem.fit(**kw, difference=diff)
                    details = [""]*5
                secs = perf_counter()-start
                row = dict(dataset=name, seed=seed, representation=representation,
                           solver=solver, difference=diff, variant=variant, **settings,
                           **structural(fit, problem.p), seconds=secs, updates=fit.n_iter_,
                           converged=int(fit.converged_), residual=fit.residual_,
                           val_nmse=score(fit, val)["nmse"], **score(fit, test))
                row.update(zip(("mu", "groups", "objective", "gradient_inf", "steps"), details))
                yield row


def run(args, name):
    pool = load_pool(args.data_dir, name)
    prefix = "v3_ablation" if args.ablate else "v3_shallow"
    with (args.out / f"{prefix}_{name}.csv").open("w", newline="") as f:
        writer = None
        for seed in args.seeds:
            for row in run_one(name, seed, split(pool, name, seed), args.ablate):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(name, seed, row["representation"], row["variant"], row["solver"],
                      row["updates"], "%.2fs" % row["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=CONFIG)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/v3"))
    parser.add_argument("--ablate", action="store_true")
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for dataset in options.dataset or (("rf1", "isolet") if options.ablate else CONFIG):
            run(options, dataset)
