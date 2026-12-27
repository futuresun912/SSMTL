"""Separate preprocessing experiments using the same four SSMTLm terms."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .shallow import Problem, load_pool, score, split
from .transforms import rbf_isolet, voice_map


def grids(name, parts):
    if name == "isolet":
        for width in (.6, 1.):
            yield f"rbf_{width}", rbf_isolet(parts, width), (
                (1., .001), (.1, .001), (.1, .0001), (.01, .001))
    else:
        for kind in ("log", "rank", "pitch"):
            yield kind, voice_map(parts, kind), (
                (.0002, .05), (.0002, .1), (.001, .01), (.001, .05), (.003, .01))


def run(name, args):
    pool = load_pool(args.data_dir, name)
    with (args.out / f"extended_{name}.csv").open("w", newline="") as f:
        for seed in range(args.seed, args.seed + args.repeats):
            parts = split(pool, name, seed)
            t0, best = perf_counter(), np.inf
            for kind, (train, val, test), grid in grids(name, parts):
                prob = Problem(*train)
                for a, b in grid:
                    model = prob.fit(gamma1=a, gamma2=b, phi=2, h=2, rho=.5, tol=1e-5)
                    loss = score(model, val)["nmse"]
                    if loss < best:
                        best = loss
                        winner = model, test, kind, a, b
            model, test, kind, a, b = winner
            row = dict(dataset=name, seed=seed, transform=kind, gamma1=a, gamma2=b,
                       phi=2, h=2, iterations=model.n_iter_, residual=model.residual_,
                       converged=model.converged_, val_nmse=best,
                       search_seconds=perf_counter()-t0, **score(model, test))
            if seed == args.seed:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(name, seed, kind, best, row["search_seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--dataset", choices=["isolet", "parkinsons"], nargs="+",
                        default=["isolet", "parkinsons"])
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for dataset in options.dataset:
            run(dataset, options)
