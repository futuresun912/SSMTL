"""Matched search effort on new RF1 and Isolet draws, separate from the primary table."""
import argparse
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from .v2_shallow import MODES, parameters, design, select, restrict, structural, score, split, load_pool


def compare(train, val, variant, name):
    """Three strength choices per variant, with the same row policy in each case."""
    opts = []
    for factor in (.25, 1., 4.):
        kw = parameters(name, variant)
        kw["gamma1"] *= factor
        kw["gamma2"] *= factor
        kw["max_iter"] = max(kw["max_iter"], 7500)
        _, candidate = select(train, val, kw, refit=False)
        opts.append((candidate[-1]["nmse"], factor, candidate))
    return min(opts, key=lambda item: item[0])


def evaluate(raw, name, seed):
    tr, va, te = design(name, split(raw, name, seed))
    for variant in MODES:
        loss, factor, (fit, mask, q, op, _) = compare(tr, va, variant, name)
        yield dict(dataset=name, seed=seed, variant=variant, scale=factor, operation=op,
                   energy=q, validation_nmse=loss, converged=fit.converged_, iterations=fit.n_iter_,
                   **structural(fit, len(mask)), **score(fit, restrict(te, mask)))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    for variant in MODES:
        group = [r for r in rows if r["variant"] == variant]
        scores = np.array([r["nmse"] for r in group])
        delta = scores - np.array([r["nmse"] for r in rows if r["variant"] == "full"])
        yield dict(dataset=group[0]["dataset"], variant=variant, n=len(group),
                   converged=sum(r["converged"] for r in group),
                   **{key: np.mean([r[key] for r in group]) for key in
                      ("nmse", "mae", "ev", "row_zero", "entry_zero")},
                   nmse_minus_full=delta.mean(), full_wins=(delta > 1.e-5).sum(),
                   ties=(abs(delta) <= 1.e-5).sum(), full_losses=(delta < -1.e-5).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/v2"))
    parser.add_argument("--dataset", nargs="+", choices=["isolet", "rf1"], default=["isolet", "rf1"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for dataset in args.dataset:
            pool = load_pool(args.data_dir, dataset)
            observations = []
            for s in range(3101, 3111):
                observations.extend(evaluate(pool, dataset, s))
                print(dataset, s, flush=True)
            write(args.out / f"v2_ablation_{dataset}.csv", observations)
            write(args.out / f"v2_ablation_{dataset}_summary.csv", list(summary(observations)))
