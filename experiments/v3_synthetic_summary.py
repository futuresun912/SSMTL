"""Reject partial or mismatched blocks before computing paired statistics."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .synthetic import SIZES, write_csv
from .v3_synthetic import INTERACTION_ABLATIONS, SEEDS, VARIANTS

METRICS = ("row_precision", "row_recall", "entry_precision", "entry_recall",
           "row_ap", "task_ap", "row_recall_at_k", "task_recall_at_k", "exact_rows",
           "exact_entries", "full_zero_fraction", "exact_zero_fraction", "energy_off_support",
           "pair_exact_f1", "pair_distance_f1", "pair_ward_f1", "dense_f1",
           "coef_corr", "distance_corr", "relative_coef_error", "fresh_nmse", "inlier_nmse",
           "outlier_nmse", "converged", "steps", "residual", "elapsed_s",
           "active_components", "later_norm_share")

CONTROLS = {
    "full": ("feature", "task", "vector", "element", "single", "triple",
             "interaction2", "absolute", "adaptive"),
    "interaction2": ("interaction1", "interaction3", "absolute2", *INTERACTION_ABLATIONS)
}


def load(out):
    records = {}
    for suffix in (*SEEDS, "absolute", "adaptive", "ablation"):
        with (out/f"v3_synthetic_{suffix}.csv").open(encoding="utf-8") as src:
            for r in csv.DictReader(src):
                key = r["scenario"], r["series"], int(r["seed"]), r["variant"]
                if key in records:
                    raise ValueError(f"Duplicate record {key}")
                records[key] = r
    variants = (*VARIANTS, *INTERACTION_ABLATIONS, "replay", "adaptive", "absolute", "absolute2")
    expected = {(sc, series, seed, variant) for sc in SIZES
                for series, seeds in SEEDS.items() for seed in seeds for variant in variants}
    if set(records) != expected:
        raise ValueError(f"Unexpected or missing rows: {len(expected ^ set(records))}")
    for (sc, series, seed, variant), r in records.items():
        if variant == "replay":
            original = records[sc, series, seed, "full"]
            for metric in ("fresh_nmse", "relative_coef_error", "full_zero_fraction"):
                if not np.isclose(float(r[metric]), float(original[metric]), atol=1.e-10, rtol=1.e-8):
                    raise ValueError(f"Pilot replay failed at {sc}/{seed}")
            original["pair_ward_f1"] = r["pair_ward_f1"]
    return records


def values(rows, metric):
    return np.array([float(r.get(metric) or "nan") for r in rows])


def comparison(a, b):
    if [(r["scenario"], r["series"], r["seed"]) for r in a] != [
            (r["scenario"], r["series"], r["seed"]) for r in b]:
        raise ValueError("Pair only identical problems")
    target, control = values(a, "fresh_nmse"), values(b, "fresh_nmse")
    if not np.isfinite(np.r_[target, control]).all():
        raise ValueError("Nonfinite nMSE")
    delta = control-target
    ties = np.isclose(target, control, rtol=1.e-6, atol=1.e-8)
    return dict(target_nmse=target.mean(), control_nmse=control.mean(),
                control_minus_target=delta.mean(), paired_sd=delta.std(ddof=1),
                wins=np.count_nonzero((delta > 0) & ~ties), ties=ties.sum(),
                losses=np.count_nonzero((delta < 0) & ~ties),
                target_minus_control_row_precision=np.mean(values(a, "row_precision")-values(b, "row_precision")),
                target_minus_control_entry_recall=np.mean(values(a, "entry_recall")-values(b, "entry_recall")))


def summarize(out):
    records = load(out)
    summary, paired = [], []
    for scenario in SIZES:
        for series in (*SEEDS, "all"):
            index = [(s, seed) for s, seeds in SEEDS.items() if series in (s, "all")
                     for seed in seeds]
            groups = {}
            for variant in (*VARIANTS, *INTERACTION_ABLATIONS, "absolute", "absolute2", "adaptive"):
                runs = [records[scenario, s, seed, variant] for s, seed in index]
                groups[variant] = runs
                row = dict(scenario=scenario, series=series, variant=variant, runs=len(runs))
                for metric in METRICS:
                    x = values(runs, metric)
                    if not (np.isnan(x).all() or np.isfinite(x).all()):
                        raise ValueError(f"Partially missing metric {metric}")
                    row[metric] = np.mean(x)
                    row[metric+"_sd"] = np.std(x, ddof=1)
                summary.append(row)
            for main, controls in CONTROLS.items():
                for method in controls:
                    paired.append(dict(scenario=scenario, series=series, target=main,
                                       control=method, runs=len(index),
                                       **comparison(groups[main], groups[method])))
    write_csv(out/"v3_synthetic_summary.csv", summary)
    write_csv(out/"v3_synthetic_compare.csv", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    summarize(p.parse_args().out)
