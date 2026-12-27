"""Check the absolute-contrast interpretation and an adaptive design control."""
import argparse
from time import perf_counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from threadpoolctl import threadpool_limits

from .synthetic import generate, write_csv, SIZES
from .v3_synthetic import INTERACTION_ABLATIONS, SEEDS, train, score, f1, upper_cluster


def clusters(w):
    """Unsupervised diagnostic on the fitted coefficient columns."""
    unit = w / np.maximum(np.linalg.norm(w, axis=0), 1.e-12)
    tree = linkage(unit.T, method="ward")
    return fcluster(tree, 1., criterion="distance")


def ward_f1(w, truth):
    groups = clusters(w)
    i, j = np.triu_indices(w.shape[1], 1)
    return f1(groups[i] == groups[j], np.all(truth[:, i] == truth[:, j], axis=0))


def run_absolute(x, y):
    results = []
    for name, model in (("absolute", "full"), ("absolute2", "interaction2")):
        w, info = train(x, y, model, difference="absolute")
        results.append((name, w, info))
    return results


def design_scale(w):
    """Strictly positive training-derived scales for an adaptive control.

    Similar tasks share signed pilot evidence. Otherwise use median absolute
    evidence, with a larger background scale for unusually diffuse tasks.
    """
    p, m = w.shape
    u = w / np.maximum(np.linalg.norm(w, axis=0), 1.e-12)
    groups = fcluster(linkage(u.T, method="ward"), .65, criterion="distance")
    levels, counts = np.unique(groups, return_counts=True)
    magnitude = np.median(np.abs(w), axis=0)
    dense = upper_cluster(magnitude)
    if (dense.sum() >= m/2 or not dense.any() or
            np.median(magnitude[dense]) < 3*np.median(magnitude[~dense])):
        dense[:] = False
    evidence = np.tile(np.median(np.abs(u[:, ~dense]), axis=1)[:, None], (1, m))
    for group in levels[counts >= max(4, np.ceil(np.sqrt(m)))]:
        member = groups == group
        evidence[:, member] = np.abs(u[:, member].mean(axis=1, keepdims=True))
    signal = (np.sqrt(p)*evidence/.75)**3
    return np.clip(signal + .4*dense, .002, 1.5)


def run_adaptive(x, y):
    start = perf_counter()
    pilot, pilot_info = train(x, y, "full")
    scale = design_scale(pilot)
    fitted, info = train(x*scale.T[:, None, :], y, "full")
    info["elapsed_s"] = perf_counter()-start
    return [("replay", pilot, pilot_info), ("adaptive", fitted*scale, info)]


def run_ablation(x, y):
    return [(name, *train(x, y, name)) for name in INTERACTION_ABLATIONS]


def run(out, kind):
    out.mkdir(parents=True, exist_ok=True)
    records = []
    runner = {"absolute": run_absolute, "adaptive": run_adaptive, "ablation": run_ablation}[kind]
    for scenario in SIZES:
        for series, seeds in SEEDS.items():
            for seed in seeds:
                x, y, truth, active = generate(scenario, seed)
                fitted = runner(x, y)
                for name, w, info in fitted:
                    metrics = score(scenario, seed, w, truth, active)
                    pair = ward_f1(w, truth) if scenario == "MeTaG" else np.nan
                    row = dict(series=series, scenario=scenario, seed=seed, variant=name,
                               **info, **metrics, pair_ward_f1=pair)
                    records.append(row)
                    print(scenario, seed, name, info['steps'], info['converged'],
                          round(info['elapsed_s'], 2), flush=True)
                write_csv(out/f"v3_synthetic_{kind}.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--kind", choices=("absolute", "adaptive", "ablation"), required=True)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
