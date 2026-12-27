"""Section 6.1. Run from the repository root: python -m experiments.synthetic."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


SIZES = {"GL": (80, 10), "MeTaG": (100, 32), "rMTFL": (200, 30)}
MATCHED = {"GL": "GL", "MeTaG": "Pair-L2", "rMTFL": "rMTFL"}
# Values for loss = sum_t ||X_t @ w_t - y_t||² / (2 * n_t).
TASK_GRID = (1e-5, 1e-3, 1e-2)
FEATURE_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
METRICS = (
    "row_ap", "task_ap", "row_recall_at_k", "task_recall_at_k",
    "relative_coef_error", "fresh_nmse", "inlier_nmse", "outlier_nmse",
)


def generate(scenario, seed):
    """W has shape (features, tasks). X is task-major (tasks, 50, features)."""
    p, m = SIZES[scenario]
    rng = np.random.default_rng(seed)
    W = np.zeros((p, m))
    active = rng.choice(p, 20 if scenario == "rMTFL" else 10, replace=False)
    if scenario == "MeTaG":
        W[active] = 3
        for group in [slice(16, 24), slice(24, 32)]:
            rows = rng.choice(p, 20, replace=False)
            W[rows, group] += 1
        active = np.flatnonzero(np.any(W != 0, axis=1))
    else:
        W[active] = rng.normal(0, np.sqrt(3), (len(active), m))
        if scenario == "rMTFL":
            W[:, -10:] += rng.standard_normal((p, 10))
    X = rng.standard_normal((m, 50, p))
    y = (X @ W.T[..., None])[..., 0] + rng.normal(0, 0.1, (m, 50))
    return X, y, W, active


def shrink(A, threshold, axis):
    norms = np.linalg.norm(A, axis=axis, keepdims=True)
    return A * np.maximum(0, 1 - threshold / np.maximum(norms, 1e-30))


def grouped_baseline(X, y, strength, ratio, iterations):
    """FISTA for GL or row + column decomposition (Table A1, rMTFL)."""
    m, n, p = X.shape
    layers = 2 if ratio else 1
    L = layers * np.linalg.norm(X, 2, axis=(1, 2)).max() ** 2 / n
    U = V = np.zeros((layers, m, p))
    for i in range(1, iterations + 1):
        err = X @ V.sum(axis=0)[..., None] - y[..., None]
        grad = (X.transpose(0, 2, 1) @ err)[..., 0] / n
        nxt = V - grad / L
        nxt[0] = shrink(nxt[0], strength / L, axis=0)
        if ratio:
            nxt[1] = shrink(nxt[1], strength * ratio / L, axis=1)
        if np.linalg.norm(nxt - U) < 1e-6 * max(1, np.linalg.norm(U)):
            U = nxt
            break
        V = nxt + ((i - 1) / (i + 2)) * (nxt - U)
        U = nxt
    return U.sum(axis=0).T, i


def pair_baseline(X, y, strength, iterations):
    """ADMM for all-pairs column L2 fusion (unconstrained Table A1)."""
    m, n, p = X.shape
    a, b = np.triu_indices(m, 1)
    D = np.eye(m)[a] - np.eye(m)[b]
    rho = 0.5 / m
    Xt = X.transpose(0, 2, 1)
    xty = (Xt @ y[..., None])[..., 0] / n
    # D.T @ D = mI - 11'. Eliminate the rank-one coupling across tasks.
    inverse = np.linalg.inv(Xt @ X / n + rho * m * np.eye(p))
    correction = np.linalg.inv(np.eye(p) - rho * inverse.sum(axis=0))
    Z = U = np.zeros((len(a), p))
    for i in range(1, iterations + 1):
        rhs = xty + rho * D.T @ (Z - U)
        base = (inverse @ rhs[..., None])[..., 0]
        W = base + rho * (inverse @ (correction @ base.sum(axis=0)))
        diff = D @ W
        old = Z
        Z = shrink(diff + U, strength / rho, axis=1)
        U = U + diff - Z
        if max(np.linalg.norm(diff - Z), np.linalg.norm(Z - old)) < (
            1e-6 * max(1, np.linalg.norm(diff))
        ):
            break
    return W.T, i


def grid(method, p, m):
    if method == "SSMTLm":
        return [dict(gamma1=a, gamma2=b, phi=2.0, h=2)
                for a in TASK_GRID for b in FEATURE_GRID]
    if method == "Pair-L2":
        return [dict(strength=a) for a in (0.001, 0.01, 0.1, 1.0, 10.0)]
    if method == "GL":
        return [dict(strength=a, ratio=0) for a in (0.01, 0.03, 0.1, 0.3, 1)]
    if method == "rMTFL":
        return [dict(strength=a, ratio=b * np.sqrt(p / m))
                for a in (0.01, 0.1, 1) for b in (0.5, 1, 2)]
    raise ValueError(method)


def make_solver(X, y, method, iterations):
    if method == "SSMTLm":
        from ssmtl.shallow import Problem
        problem = Problem(list(X), list(y), intercept=False)

        def fit(**params):
            model = problem.fit(**params, mode="full", max_iter=iterations, tol=1e-5)
            return model.coef_, model.n_iter_

        return fit
    baseline = pair_baseline if method == "Pair-L2" else grouped_baseline
    return lambda **params: baseline(X, y, iterations=iterations, **params)


def choose_and_fit(X, y, method, iterations):
    """This function cannot access the true weights, groups or fresh observations."""
    if method == "MinNorm":
        return np.stack([np.linalg.lstsq(A, b, rcond=None)[0]
                         for A, b in zip(X, y)], axis=1), 1, {}, np.nan
    m, _, p = X.shape
    train = make_solver(X[:, :40], y[:, :40], method, min(iterations, 200))
    denom = np.sum(y[:, 40:] ** 2, axis=1)
    candidates = grid(method, p, m)
    losses = []
    for params in candidates:
        W, _ = train(**params)
        errors = (X[:, 40:] @ W.T[..., None])[..., 0] - y[:, 40:]
        losses.append(np.mean(np.sum(errors ** 2, axis=1) / denom))
    if not np.isfinite(losses).all():
        raise FloatingPointError(f"Validation failure for {method}")
    best = int(np.argmin(losses))
    params = candidates[best]
    W, steps = make_solver(X, y, method, iterations)(**params)
    return W, steps, params, losses[best]


def ranking(labels, scores):
    """Average precision and recall at true cardinality (fractional ties)."""
    k = int(np.sum(labels))
    cut = np.partition(scores, -k)[-k]
    tied = scores == cut
    above = scores > cut
    fraction = (k - np.sum(above)) / np.sum(tied)
    recall = (np.sum(labels[above]) + fraction * np.sum(labels[tied])) / k
    return float(np.clip(average_precision_score(labels, scores), 0, 1)), recall


def evaluate(scenario, W, truth, active, seed):
    p, m = W.shape
    rows = np.isin(np.arange(p), active)
    # No outlier identities enter these scores, including the row score.
    if scenario == "rMTFL":
        row_score = np.median(np.abs(W), axis=1)
        task_ap, task_recall = ranking(np.arange(m) >= m - 10, np.median(np.abs(W), axis=0))
    else:
        row_score = np.linalg.norm(W, axis=1)
        task_ap = task_recall = np.nan
        if scenario == "MeTaG":
            groups = np.repeat([0, 1, 2], [16, 8, 8])
            a, b = np.triu_indices(m, 1)
            similarity = -np.linalg.norm(W[:, a] - W[:, b], axis=0)
            task_ap, task_recall = ranking(groups[a] == groups[b], similarity)
    row_ap, row_recall = ranking(rows, row_score)

    # Fresh prediction diagnostic; split RNG and avoid large test tensors.
    rng = np.random.default_rng([seed, 2023])
    nmse = []
    for column, actual in zip(W.T, truth.T):
        X = rng.standard_normal((256, p))
        y = X @ actual + rng.normal(0, 0.1, 256)
        nmse.append(np.mean((y - X @ column) ** 2) / np.var(y))
    return dict(
        row_ap=row_ap, task_ap=task_ap, row_recall_at_k=row_recall,
        task_recall_at_k=task_recall,
        relative_coef_error=np.linalg.norm(W - truth) / np.linalg.norm(truth),
        fresh_nmse=np.mean(nmse),
        inlier_nmse=np.mean(nmse[:20]) if scenario == "rMTFL" else np.nan,
        outlier_nmse=np.mean(nmse[20:]) if scenario == "rMTFL" else np.nan,
    )


def write_csv(path, records):
    with open(path, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: "" if isinstance(v, float) and np.isnan(v) else v
                             for k, v in row.items()})


def summarize(records):
    summary = []
    for scenario, method in dict.fromkeys((r["scenario"], r["method"]) for r in records):
        group = [r for r in records if r["scenario"] == scenario and r["method"] == method]
        row = dict(scenario=scenario, method=method, seeds=len(group))
        for metric in METRICS:
            values = [r[metric] for r in group]
            row[metric + "_mean"] = np.mean(values)
            row[metric + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else np.nan
        summary.append(row)
    return summary


def plot_recovery(matrices, seed, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(matrices), 4, squeeze=False, figsize=(11, 3.7 * len(matrices)),
                             layout="constrained")
    for axrow, (name, panels) in zip(axes, matrices.items()):
        for ax, (label, values) in zip(axrow, panels.items()):
            image = ax.imshow(np.abs(values), cmap="Greys", vmin=0, vmax=3,
                              interpolation="nearest", aspect="auto")
            ax.set_title(label)
            ax.set_xlabel("Task index")
            ax.locator_params(axis="x", integer=True, nbins=5)
        axrow[0].set_ylabel(f"{name}\nFeature index")
    fig.suptitle(f"Structured weight recovery   /   seed {seed}")
    fig.colorbar(image, ax=axes, label="Absolute coefficient (clipped at 3)", shrink=0.6)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run(args):
    output = Path(args.output)
    output.mkdir(exist_ok=True, parents=True)
    records, matrices = [], {}
    for scenario in args.scenarios:
        matrices[scenario] = {}
        for seed in range(args.start, args.start + args.repeats):
            X, y, truth, active = generate(scenario, seed)
            if seed == args.start:
                matrices[scenario]["Ground truth"] = truth
            for method in ("MinNorm", MATCHED[scenario], "SSMTLm"):
                begin = time.perf_counter()
                W, steps, params, val = choose_and_fit(X, y, method, args.iterations)
                elapsed = time.perf_counter() - begin
                if seed == args.start:
                    matrices[scenario][method] = W
                metrics = evaluate(scenario, W, truth, active, seed)
                records.append(dict(
                    scenario=scenario, seed=seed, method=method, validation_loss=val,
                    **{k: params.get(k, "") for k in
                       ("gamma1", "gamma2", "phi", "h", "strength", "ratio")},
                    iterations=steps, selection_and_fit_s=elapsed, **metrics,
                ))
                print(f"{scenario:7s} {seed} {method:8s}  AP {metrics['row_ap']:.4f} / "
                      f"{metrics['task_ap']:.4f}  nMSE {metrics['fresh_nmse']:.4f}  "
                      f"{elapsed:.2f}s", flush=True)
    write_csv(output / "synthetic.csv", records)
    write_csv(output / "synthetic_summary.csv", summarize(records))
    if args.plot:
        plot_recovery(matrices, args.start, args.plot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", choices=tuple(SIZES), nargs="+", default=list(SIZES))
    parser.add_argument("--start", type=int, default=2023)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=1000,
                        help="Refit cap. Grid screening is capped at 200 steps.")
    parser.add_argument("--output", default="results")
    parser.add_argument("--plot", help="Optional PNG or PDF path for the first seed")
    args = parser.parse_args()
    if min(args.repeats, args.iterations) < 1 or args.start < 0:
        parser.error("Specify positive repeats and iterations and a nonnegative start.")
    with threadpool_limits(limits=1):
        run(args)
