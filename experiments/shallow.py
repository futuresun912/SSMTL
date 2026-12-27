"""Tables 2, 3 and Fig. 3. Train-only scaling, validation-only search, held-out scores."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from ssmtl.shallow import Problem

NAMES = ["rf1", "sarcos", "parkinsons", "isolet"]
VARIANTS = ["full", "feature", "task", "element", "vector", "h1", "h3", "lasso", "gl"]


def load_pool(directory, name):
    with np.load(Path(directory) / f"{name}.npz", allow_pickle=False) as f:
        x, y = f["X"].astype(float), f["y"].astype(float)
        if name in ("parkinsons", "isolet"):
            task = f["task"]
            return [(x[task == t], y[task == t]) for t in np.unique(task)]
        keep = np.isfinite(x).all(1)
        x, y = x[keep], y[keep]
        # Retain the first occurrence of a design point (GPML train before test).
        idx = np.sort(np.unique(x, axis=0, return_index=True)[1])
        return [(x[idx], y[idx])]


def split(pool, name, seed, per_task=False):
    """For multiple outputs of the same observation, use identical row IDs."""
    rng = np.random.default_rng(seed)
    parts = [([], []) for _ in range(3)]
    for x, y in pool:
        n = len(x) if name == "parkinsons" else 1000
        if name == "isolet" and not per_task:
            n //= len(pool)
        indices = rng.choice(len(x), n, replace=False)
        for (xx, yy), ix in zip(parts, np.split(indices, [3*n//5, 4*n//5])):
            a, b = x[ix], y[ix].reshape(len(ix), -1)
            for target in b.T:
                xx.append(a)
                yy.append(target)
    return parts


def standardize(parts):
    """Compute per-task train statistics. MAE is in training SD units."""
    xs, ys = parts[0]
    mx, my = [x.mean(0) for x in xs], [y.mean() for y in ys]
    sx = [x.std(0) for x in xs]
    sx = [np.where(s > 1e-10, s, 1.) for s in sx]
    sy = [max(1e-10, y.std()) for y in ys]
    return [([(x-m)/s for x, m, s in zip(xx, mx, sx)],
             [(y-m)/s for y, m, s in zip(yy, my, sy)]) for xx, yy in parts]


def metrics(ys, preds):
    if len(ys) != len(preds) or not len(ys):
        raise ValueError("Expected matching nonempty task lists")
    out = []
    for y, pred in zip(ys, preds):
        y, pred = np.asarray(y).ravel(), np.asarray(pred).ravel()
        if y.shape != pred.shape or y.var() <= 0:
            raise ValueError("Nonconstant targets and matching predictions required")
        err = y - pred
        out.append((np.mean(err**2) / y.var(), np.mean(np.abs(err)), 1-err.var()/y.var()))
    return dict(zip(("nmse", "mae", "ev"), map(float, np.mean(out, axis=0))))


def candidates(variant, n):
    """Use loss normalized by n_t. Scale the grid by the mean train size."""
    h = {"h1": 1, "h3": 3, "lasso": 1, "gl": 1}.get(variant, 2)
    mode = "full" if variant in ("h1", "h3") else variant
    if mode in ("lasso", "gl"):
        grid = [(0., b, 2) for b in (0.01, 0.1, 1, 10, 100)]
    elif mode == "feature":
        grid = [(0., b, p) for b in (0.01, 0.1, 1, 10, 100) for p in (2, 5)]
    elif mode == "task":
        grid = [(a, 0., p) for a in (0.001, 0.01, 0.1, 1, 10, 100) for p in (2, 5)]
    else:
        grid = [(a, b, p) for a, b in (
            (.001, .1), (.001, 1), (.01, .01), (.01, 1), (.01, 10), (.1, .1),
            (.1, 1), (.1, 10), (1, .01), (1, 1), (1, 10), (10, .1), (10, 10),
            (100, 1)) for p in (2, 5)]
    for a, b, phi in grid:
        yield dict(gamma1=a/n, gamma2=b/n, phi=phi, mode=mode, h=h)


def score(model, part):
    return metrics(part[1], model.predict(part[0]))


def tune(prob, val, variant):
    """Shortlist via a bounded search, refine finalists on the same train split."""
    start = perf_counter()
    n = np.mean([len(y) for _, y in prob.data])
    trials = []
    for params in candidates(variant, n):
        fit = prob.fit(**params, tol=1.e-4, max_iter=80)
        trials.append((score(fit, val)["nmse"], params))
    best = np.inf
    for _, params in sorted(trials, key=lambda item: item[0])[:3]:
        t0 = perf_counter()
        model = prob.fit(**params, tol=1.e-5, max_iter=2000)
        elapsed = perf_counter()-t0
        result = score(model, val)
        if result["nmse"] < best:
            best = result["nmse"]
            winner = (model, dict(**params, val_nmse=best, val_mae=result["mae"],
                                  val_ev=result["ev"], iterations=model.n_iter_,
                                  converged=model.converged_, residual=model.residual_,
                                  fit_seconds=elapsed))
    model, record = winner
    record["search_seconds"] = perf_counter()-start
    return model, record


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.dataset:
        pool = load_pool(args.data_dir, name)
        label = name + ("_per_task" if name == "isolet" and args.per_task else "")
        variants = args.variants or (VARIANTS if name in ("rf1", "isolet")
                                     else ["full", "gl", "lasso"])
        writer = None
        with (args.out / f"shallow_{label}.csv").open("w", newline="") as f:
            for seed in range(args.seed, args.seed + args.repeats):
                train, val, test = standardize(split(pool, name, seed, args.per_task))
                prob = Problem(*train)
                for variant in variants:
                    model, record = tune(prob, val, variant)
                    row = dict(dataset=label, seed=seed, variant=variant, **record,
                               zero_fraction=float(np.mean(model.coef_ == 0)))
                    if not args.validation_only:
                        row.update(score(model, test))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(label, seed, variant, round(row["val_nmse"], 4),
                          round(row["search_seconds"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--dataset", choices=NAMES, nargs="+", default=NAMES)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+")
    parser.add_argument("--per-task", action="store_true", help="Isolet alternate n=1000/group")
    parser.add_argument("--validation-only", action="store_true")
    with threadpool_limits(limits=1):
        run(parser.parse_args())
