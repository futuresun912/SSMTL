"""Paired differences for the same generators, seeds and diagnostic observations."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .synthetic import MATCHED, write_csv
from .v2_synthetic import SERIES


def read(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def paired(rows, scenario, method, seeds):
    group = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
    by_seed = {int(r["seed"]): r for r in group}
    if len(group) != len(seeds) or set(by_seed) != set(seeds):
        raise ValueError(f"Missing or duplicated seed in {scenario} / {method}")
    return [by_seed[seed] for seed in seeds]


def compare(out, paired_ref, fresh_ref):
    records = read(out/"v2_synthetic.csv")
    for mode in ("feature", "task"):
        records.extend(read(out/f"v2_synthetic_{mode}.csv"))
    table = []
    for series, seeds in SERIES.items():
        candidate = [r for r in records if r["series"] == series]
        reference = read(paired_ref if series == "paired" else fresh_ref)
        for scenario, specialist in MATCHED.items():
            target = paired(candidate, scenario, "SSMTLm+refit", seeds)
            t = np.array([float(r["fresh_nmse"]) for r in target])
            methods = ("SSMTLm", specialist, "MinNorm", "MinNorm+refit", "Normalized",
                       "Rows only", "feature+refit", "task+refit", "Restricted")
            for method in methods:
                is_original = method in ("SSMTLm", specialist, "MinNorm")
                control = paired(reference if is_original else candidate, scenario, method, seeds)
                c = np.array([float(r["fresh_nmse"]) for r in control])
                if not (np.isfinite(t).all() and np.isfinite(c).all()):
                    raise ValueError("Expected finite diagnostic errors")
                delta = c-t
                ties = np.isclose(t, c, atol=1.e-12, rtol=1.e-10)
                times = [r["selection_and_fit_s" if is_original else "elapsed_s"] for r in control]
                table.append(dict(
                    series=series, scenario=scenario, target="SSMTLm+refit", control=method,
                    runs=len(seeds), target_nmse=t.mean(), control_nmse=c.mean(),
                    control_minus_target=delta.mean(), paired_sd=delta.std(ddof=1),
                    wins=int(np.sum((delta > 0) & ~ties)), ties=int(ties.sum()),
                    losses=int(np.sum((delta < 0) & ~ties)),
                    target_seconds=np.mean([float(r["elapsed_s"]) for r in target]),
                    control_seconds=np.mean(list(map(float, times))) if all(times) else np.nan,
                ))
    write_csv(out/"v2_synthetic_comparison.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--paired-ref", type=Path, default=Path("results/synthetic.csv"))
    parser.add_argument("--fresh-ref", type=Path, default=Path("results/v2_synthetic_fresh_reference.csv"))
    args = parser.parse_args()
    compare(args.out, args.paired_ref, args.fresh_ref)
