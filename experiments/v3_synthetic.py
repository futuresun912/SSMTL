"""Direct Table 1 synthetic audit. Fit directly on unmodified training inputs."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from .synthetic import generate, write_csv, evaluate, SIZES
from .synthetic_audit import support_stats
from ssmtl.shallow import Problem

SEEDS = dict(paired=range(2023, 2033), fresh=range(4101, 4111))
VARIANTS = ("full", "feature", "task", "vector", "element", "single", "triple",
            "interaction1", "interaction2", "interaction3")


INTERACTION_ABLATIONS = tuple("interaction_"+mode for mode in ("feature", "task", "vector", "element"))


def setting(shape, variant, sigma=.1):
    """Use one noise reference across all designs. No signal labels are inputs."""
    m, n, p = shape
    if variant in INTERACTION_ABLATIONS:
        return dict(setting(shape, "interaction2"), mode=variant.split("_")[1])
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant.startswith("interaction"):
        return dict(gamma1=.001, gamma2=.01, phi=2., mode="full",
                    h=int(variant[-1]), rho=.1)
    phi = 5.
    row = 2*sigma*(np.sqrt(m)+np.sqrt(2*np.log(p)))/np.sqrt(n)
    mode = variant if variant in ("feature", "task", "vector", "element") else "full"
    return dict(gamma1=1.e-5, gamma2=row/phi, phi=phi, mode=mode,
                h={"single": 1, "triple": 3}.get(variant, 2),
                rho={"task": .001, "element": .025}.get(mode, .2))


def train(x, y, variant, *, difference="squared"):
    """No validation, coefficient pruning, support restriction, or second fit."""
    params = setting(x.shape, variant)
    start = perf_counter()
    fit = Problem(x, y, intercept=False).fit(
        **params, tol=1.e-5, max_iter=2000, difference=difference)
    elapsed = perf_counter()-start
    norms = np.linalg.norm(fit.components_, axis=(1, 2))
    info = dict(**params, steps=fit.n_iter_, converged=int(fit.converged_),
                residual=fit.residual_, elapsed_s=elapsed,
                active_components=np.count_nonzero(norms),
                later_norm_share=norms[1:].sum()/max(1.e-30, norms.sum()))
    return fit.coef_, info


def upper_cluster(values):
    """Exact one-dimensional two-means split with ties kept together."""
    values = np.asarray(values)
    ordered = np.sort(values.ravel())
    places = np.flatnonzero(np.diff(ordered) > 0) + 1
    if not len(places):
        return np.zeros_like(values, dtype=bool)
    total = np.cumsum(ordered)
    left, right = total[places-1], total[-1]-total[places-1]
    gain = left**2/places + right**2/(len(ordered)-places)
    return values >= ordered[places[np.argmax(gain)]]


def f1(pred, true):
    return 2*np.count_nonzero(pred & true)/max(1, pred.sum()+true.sum())


def correlation(x, y):
    a, b = x.ravel()-x.mean(), y.ravel()-y.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return a @ b/denom if denom > 0 else np.nan


def score(name, seed, coef, truth, active):
    base = evaluate(name, coef, truth, active, seed)
    # Dense columns make the union of all rows active in rMTFL. Exclude
    # them solely from ordinary-support scoring, never from training.
    end = 20 if name == "rMTFL" else coef.shape[1]
    w, target = coef[:, :end], truth[:, :end]
    stats = support_stats(w, target, active)
    rows = np.array_equal(np.any(w != 0, axis=1), np.any(target != 0, axis=1))
    entries = np.array_equal(coef != 0, truth != 0)
    exact, inferred, dense = np.nan, np.nan, np.nan
    distance, reference = pdist(coef.T), pdist(truth.T)
    if name == "MeTaG":
        exact = f1(distance == 0, reference == 0)
        inferred = f1(~upper_cluster(distance), reference == 0)
    if name == "rMTFL":
        dense = f1(upper_cluster(np.median(abs(coef), axis=0)), np.arange(coef.shape[1]) >= end)
    return dict(**base, **stats, exact_rows=int(rows), exact_entries=int(entries),
                full_zero_fraction=np.mean(coef == 0),
                coef_corr=correlation(coef, truth), distance_corr=correlation(distance, reference),
                pair_exact_f1=exact, pair_distance_f1=inferred, dense_f1=dense)


def run(out, series, scenarios, variants, repeats):
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for name in scenarios:
        for seed in SEEDS[series][:repeats]:
            x, y, truth, active = generate(name, seed)
            for variant in variants:
                w, log = train(x, y, variant)
                results = score(name, seed, w, truth, active)
                records.append(dict(series=series, scenario=name, seed=seed,
                                    variant=variant, **log, **results))
                print(name, seed, variant, log["steps"], log["converged"],
                      round(log["elapsed_s"], 2), flush=True)
            write_csv(out/f"v3_synthetic_{series}.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--series", choices=tuple(SEEDS), required=True)
    p.add_argument("--scenarios", nargs="+", choices=tuple(SIZES), default=list(SIZES))
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--repeats", type=int, choices=range(1, 11), default=10)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
