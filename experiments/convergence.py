"""Re-solve capped primary shallow fits with more iterations, no model selection."""
import argparse
import csv
from pathlib import Path
from threadpoolctl import threadpool_limits
from .shallow import NAMES, Problem, load_pool, split, standardize, score


def audit(name, data_dir, out, start=2023, end=2032):
    pool = load_pool(data_dir, name)
    with (out / f"shallow_{name}.csv").open() as f:
        rows = [r for r in csv.DictReader(f)
                if r['variant'] == 'full' and start <= int(r['seed']) <= end]
    if not rows:
        raise ValueError("Missing full-model fits")
    for row in rows:
        seed = int(row["seed"])
        metrics = {key: float(row[key]) for key in ("nmse", "mae", "ev")}
        if row["converged"] == "False":
            train, _, test = standardize(split(pool, name, seed))
            model = Problem(*train).fit(gamma1=float(row["gamma1"]), gamma2=float(row["gamma2"]),
                                        phi=float(row["phi"]), h=int(row["h"]),
                                        tol=1e-5, max_iter=20000)
            status = (model.n_iter_, model.residual_, model.converged_)
            result = score(model, test)
        else:
            result = metrics
            status = (int(row["iterations"]), float(row["residual"]), True)
        yield dict(dataset=name, seed=seed, capped=row["converged"] == "False",
                   iterations=status[0], residual=status[1], converged=status[2],
                   **result, delta_nmse=result["nmse"]-metrics["nmse"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    args = p.parse_args()
    with (args.out / "convergence.csv").open("w", newline="") as f:
        writer = None
        for name in NAMES:
            for row in audit(name, args.data_dir, args.out):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
