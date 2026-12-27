"""Paired feature maps, row-restricted refits and ablations for SSMTLm."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from ssmtl.shallow import Problem, Model
from .v2_voice import voice
from .shallow import load_pool, split, standardize, score
from .robustness import clip_inputs
from .transforms import rbf_isolet

SEEDS = (*range(2023, 2033), *range(3101, 3111))
# gamma1, gamma2, ADMM rho. Chosen on development splits, fixed across variants.
CONFIG = {"sarcos": (.00018, .0016, .10), "rf1": (.00006, .0012, .07),
          "isolet": (.075, .0016, .5), "parkinsons": (.0001, .0007, .018)}
MODES = ("full", "feature", "task", "vector", "element", "h1", "h3")


def dynamics(x):
    """Positions, velocities, accelerations plus smooth friction and interaction terms."""
    q, v, a = np.split(x, 3, axis=1)
    i, j = np.triu_indices(q.shape[1])
    return np.hstack([x, np.tanh(12*v), v[:, i]*v[:, j],
                      (q[:, :, None]*a[:, None, :]).reshape(len(q), -1), q[:, i]*q[:, j]])


def design(name, parts):
    if name == "rf1":
        return standardize(clip_inputs(parts))
    if name == "sarcos":
        return standardize([([dynamics(xs[0])]*len(ys), ys) for xs, ys in parts])
    if name == "isolet":
        return rbf_isolet(parts, width=.6)
    if name == "parkinsons":
        return voice(parts, rank=128)
    raise ValueError(name)


def restrict(part, keep):
    return [x[:, keep] for x in part[0]], part[1]


def row_path(model, xs, amounts=(.90, .98)):
    """Training contribution energy only. Include ties, no oracle cardinality."""
    scales = np.column_stack([x.std(0) for x in xs])
    mass = ((scales*model.coef_)**2).sum(1)
    order = np.argsort(-mass, kind="stable")
    cumulative = np.cumsum(mass[order])
    if cumulative[-1] <= 0:
        return
    prev = -1
    for q in amounts:
        cutoff = mass[order[np.searchsorted(cumulative, q*cumulative[-1])]]
        mask = mass >= cutoff
        if prev != mask.sum() and not mask.all():
            yield q, mask
            prev = mask.sum()


def structural(model, p):
    w = model.coef_
    c = np.linalg.norm(model.components_, axis=(1, 2))
    return dict(features=p, active_rows=int(np.any(w != 0, axis=1).sum()),
                row_zero=float(1-np.any(w != 0, axis=1).sum()/p),
                entry_zero=float(1-np.count_nonzero(w)/(p*w.shape[1])),
                relative_component_norms=" ".join(f"{z/max(c.sum(),1e-15):.7g}" for z in c))


def project(full, train, mask):
    """Restrict all components to the same rows and refit only the intercept."""
    components = full.components_[:, mask, :]
    bias = np.array([y.mean() - x[:, mask].mean(0) @ w for x, y, w in
                     zip(*train, components.sum(axis=0).T)])
    # Solver diagnostics describe the source fit, before this projection.
    return Model(components, bias, full.n_iter_, full.residual_, full.converged_)


def select(train, val, params, *, refit=True, slack=.01):
    """Prefer fewer active rows among fits within a 1% relative validation margin."""
    p = train[0][0].shape[1]
    full = Problem(*train).fit(**params)
    base = (full, np.ones(p, bool), 1., "original", score(full, val))
    fits = [base]
    path = (.80, .90, .95, .98, .99, .995, .999)
    for q, mask in row_path(full, train[0], path):
        subset = restrict(val, mask)
        masked = project(full, train, mask)
        fits.append((masked, mask, q, "projection", score(masked, subset)))
        if refit and q in (.90, .98):
            fit = Problem(*restrict(train, mask)).fit(**params)
            fits.append((fit, mask, q, "refit", score(fit, subset)))
    upper = (1+slack) * min(f[-1]["nmse"] for f in fits)
    accepted = [f for f in fits if f[-1]["nmse"] <= upper]
    choice = min(accepted, key=lambda f: (np.any(f[0].coef_ != 0, axis=1).sum(),
                                          np.count_nonzero(f[0].coef_), f[-1]["nmse"]))
    return base, choice


def parameters(name, variant):
    a, b, rho = CONFIG[name]
    params = dict(gamma1=a, gamma2=b, phi=2., rho=rho, tol=2e-5, max_iter=3000,
                  h={"h1":1, "h3":3}.get(variant,2),
                  mode="full" if variant in ("h1", "h3") else variant)
    if variant == "task" and name == "rf1":
        params.update(rho=.006, max_iter=15000)
    if name == "parkinsons":
        params.update(tol=5.e-5)
    return params


def evaluate(name, seed, parts, variant):
    tr, va, te = parts
    params = parameters(name, variant)
    start = perf_counter()
    base, choice = select(tr, va, params, refit=name != "parkinsons")
    elapsed = perf_counter()-start
    for label, (model, mask, cutoff, operation, val) in zip(("initial","selected"), (base,choice)):
        yield dict(dataset=name, seed=seed, variant=variant, stage=label, **params,
                   **structural(model,len(mask)), operation=operation, train_energy=cutoff, val_nmse=val["nmse"],
                   val_mae=val["mae"], iterations=model.n_iter_, converged=model.converged_,
                   residual=model.residual_, path_seconds=elapsed,
                   **score(model, restrict(te, mask)))


def run(name, args):
    pool = load_pool(args.data_dir, name)
    with (args.out / f"v2_{name}.csv").open("w", newline="") as f:
        writer = None
        for seed in args.seeds:
            parts = design(name, split(pool, name, seed))
            variants = MODES if name in ("isolet","rf1") and seed < 3101 else ("full",)
            for variant in variants:
                for row in evaluate(name, seed, parts, variant):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
                print(name, seed, variant, round(row["val_nmse"], 4), row["active_rows"],
                      round(row["path_seconds"], 2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/v2"))
    p.add_argument("--dataset", nargs="+", choices=tuple(CONFIG), default=list(CONFIG))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for dataset in args.dataset:
            run(dataset, args)
