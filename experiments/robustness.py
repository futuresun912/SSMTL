"""Exploratory RF1 input-clipping check at the original validation selections."""
import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .shallow import Problem, load_pool, split, standardize, score


def clip_inputs(parts):
    """Train-only bounds on predictors. Keep every row and unmodified outcome."""
    ref = parts[0][0][0]  # the same observations and covariates for all eight sites
    q1, q3 = np.percentile(ref, [25, 75], axis=0)
    margin = 5. * (q3 - q1)
    return [([np.clip(x, q1-margin, q3+margin) for x in xs], ys) for xs, ys in parts]


def run(data_dir, out):
    pool = load_pool(data_dir, "rf1")
    with (out / "shallow_rf1.csv").open() as f:
        choices = list(csv.DictReader(f))
    with (out / "robustness_rf1.csv").open("w", newline="") as f:
        writer, previous = None, None
        for config in choices:
            seed = int(config["seed"])
            if seed != previous:
                raw = split(pool, "rf1", seed)
                train, val, test = standardize(clip_inputs(raw))
                problem = Problem(*train)
                previous = seed
            params = {k: float(config[k]) for k in ["gamma1", "gamma2", "phi"]}
            model = problem.fit(**params, h=int(config["h"]), mode=config["mode"])
            row = dict(seed=seed, variant=config["variant"], converged=model.converged_,
                       iterations=model.n_iter_, val_nmse=score(model, val)["nmse"],
                       **score(model, test))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.data_dir, args.out)
