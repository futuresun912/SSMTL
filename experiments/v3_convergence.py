"""Rerun the capped Isolet controls with a larger limit, keeping initial conditions."""
import argparse
import csv
from pathlib import Path
from threadpoolctl import threadpool_limits
from ssmtl import Problem, fit_cascade
from .shallow import load_pool, standardize, split, score
from .v2_summary import read, check
from .v2_shallow import parameters
from .v3_shallow import SEEDS


def repeat(data_dir, out, variant):
    pool = load_pool(data_dir, "isolet")
    paired = check([r for r in read(out/"v3_shallow_isolet.csv")
                    if r["representation"] == "raw"], SEEDS)
    controls = check([r for r in read(out/"v3_ablation_isolet.csv") if r["variant"] == variant], SEEDS)
    kw = parameters("isolet", variant)
    settings = {k: kw[k] for k in ("gamma1", "gamma2", "phi", "h", "mode")}
    for ref, old in zip(paired, controls):
        seed = int(ref["seed"])
        tr, _, te = standardize(split(pool, "isolet", seed))
        fit, log = fit_cascade(Problem(*tr), **settings, mu=1.e-4, tol=1.e-4, max_iter=20000)
        prev_iter = int(old["updates"])
        if abs(log.objective[prev_iter-1] - float(old["objective"])) > 1.e-8:
            raise ValueError("Trajectory does not match the original cap")
        yield dict(variant=variant, seed=seed, full_nmse=ref["nmse"], capped_nmse=old["nmse"],
                   updates=fit.n_iter_, converged=int(fit.converged_), relative_change=fit.residual_,
                   gradient_inf=log.gradient_inf, **score(fit, te))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/v3"))
    p.add_argument("--variants", nargs="+", choices=("element", "task"), default=["element","task"])
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for var in args.variants:
            with (args.out/f"v3_convergence_{var}.csv").open("w", newline="") as f:
                writer = None
                for row in repeat(args.data_dir, args.out, var):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
