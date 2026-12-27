"""Section 4.3 demonstration with task-last coefficient tensors and fresh inputs.

This is a new illustration, separate from the three paper generators.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from ssmtl import GenGL, Term, fit_multilinear, ssmtl_terms
from .shallow import metrics


def generate(seed):
    rng = np.random.default_rng(seed)
    # Six tasks in two families. Each family has two active columns of
    # coefficients, of which one column index is common to the families.
    w = np.zeros((5, 10, 6))
    patterns = rng.normal(size=(2, 5, 2))
    for t in range(6):
        w[..., t][:, [0, 1+t//3]] = patterns[t//3]
    data = []
    for n in (35, 20, 200):
        x = rng.normal(size=(6, n, 5, 10))
        y = np.einsum("tnij,ijt->tn", x, w)+rng.normal(scale=.1, size=(6, n))
        data.append((x, y))
    return w, data


def fit(tr, va, family):
    """No group IDs, true coefficients or test data enter selection."""
    shape = (*tr[0].shape[2:], len(tr[0]))
    options = []
    for strength in (.002, .01, .05):
        if family == "lasso":
            terms = [Term(("F","F","F"), strength)]
        elif family == "column":
            terms = [Term(("C","F","F"), strength)]
        elif family == "tensor":
            terms = ssmtl_terms(3, strength/4, strength, phi=2., level=1)
        else:
            raise ValueError(family)
        model, history = fit_multilinear(*tr, [GenGL(shape, terms)], intercept=False,
                                        mu=5.e-4, max_iter=1200, tol=1.e-6)
        loss = metrics(va[1], model.predict(va[0]))["nmse"]
        options.append((loss, strength, model, history))
    return min(options, key=lambda item: item[0])


def run(seed):
    truth, (tr, va, te) = generate(seed)
    for family in ("lasso", "column", "tensor"):
        val, scale, model, log = fit(tr, va, family)
        yield dict(seed=seed, model=family, strength=scale, val_nmse=val,
                   **metrics(te[1], model.predict(te[0])),
                   relative_error=np.linalg.norm(model.coef_-truth)/np.linalg.norm(truth),
                   groups=log.group_count, iterations=model.linear.n_iter_,
                   converged=int(model.linear.converged_))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/v3"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), (args.out/"v3_multilinear.csv").open("w", newline="") as f:
        writer = None
        for seed in range(4101, 4111):
            for row in run(seed):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
