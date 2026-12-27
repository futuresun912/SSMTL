"""Recompute tables with provenance and fail on incomplete paired experiments."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import wilcoxon

from .deep_summary import build
from .shallow import NAMES, VARIANTS

TARGETS = {
    "rf1": (.3115, .3681, .6885), "sarcos": (.1284, .2519, .8715),
    "parkinsons": (.8958, .7795, .0981), "isolet": (.4507, .5347, .5493),
    "mnist": (.9670, .9951), "cover": (.8904, .9566), "ssd": (.9450, .9802)
}
SD = {
    "rf1": (.0493, .0127, .0493), "sarcos": (.0113, .0066, .0113),
    "parkinsons": (.0081, .0103, .0052), "isolet": (.0147, .0103, .0146),
    "mnist": (.0041, .0032), "cover": (.0050, .0021), "ssd": (.0020, .0015)
}


def read(file):
    with file.open() as f:
        if file.suffix == ".csv":
            return list(csv.DictReader(f))
        return [json.loads(line) for line in f if line.strip()]


def write(file, rows):
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def values(rows, key):
    vals = [float(row[key]) for row in rows]
    if not np.isfinite(vals).all():
        raise ValueError(f"Invalid {key}")
    return vals


def check(rows, count=10):
    if sorted(int(row["seed"]) for row in rows) != list(range(2023, 2023+count)):
        raise ValueError("Expected exactly one result for each protocol seed")
    return sorted(rows, key=lambda r: int(r["seed"]))


def run(out):
    ablations, tests, scores = [], [], []
    for tag in ("full", "feature", "task"):
        check([r for r in read(out / "deep_structure.jsonl") if r["variant"] == tag], 5)
    build(out)
    for name, targets in TARGETS.items():
        if name in NAMES:
            rows = read(out / f"shallow_{name}.csv")
            keys = ("nmse", "mae", "ev")
            variants = VARIANTS if name in ("isolet", "rf1") else ["full", "gl", "lasso"]
            base = check([r for r in rows if r["variant"] == "full"])
            for variant in variants:
                group = check([r for r in rows if r["variant"] == variant])
                entry = dict(dataset=name, variant=variant, runs=len(group))
                for key in keys:
                    vs = values(group, key)
                    entry[key], entry[key+"_sd"] = mean(vs), stdev(vs)
                entry["converged"] = sum(r["converged"] == "True" for r in group)
                entry["mean_search_seconds"] = mean(values(group, "search_seconds"))
                ablations.append(entry)
                if variant != "full":
                    diff = np.array(values(group, "nmse")) - values(base, "nmse")
                    p = float(wilcoxon(diff).pvalue) if diff.any() else 1.
                    tests.append(dict(dataset=name, control=variant,
                                      mean_control_minus_full=diff.mean(),
                                      full_wins=int((diff > 0).sum()), p_two_sided=p))
            if name in ("isolet", "parkinsons"):
                extended = check(read(out / f"extended_{name}.csv"))
                label = "kernel PCA" if name == "isolet" else "voice features"
            else:
                extended, label = base, "standard"
        else:
            keys = ("acc", "auc")
            base = check(read(out / f"deep_{name}.jsonl"))
            extended = check([r for r in read(out / "deep_selected.jsonl") if r["dataset"] == name])
            label = "validation selection"
        for key, target, std in zip(keys, targets, SD[name]):
            low = key in ("nmse", "mae")
            a, b = values(base, key), values(extended, key)
            scores.append(dict(dataset=name, metric=key, direction="min" if low else "max",
                               n=len(a), paper=target, paper_sd=std,
                               standard=mean(a), standard_sd=stdev(a),
                               standard_pass=int(mean(a) <= target if low else mean(a) >= target),
                               enhanced_method=label, enhanced=mean(b), enhanced_sd=stdev(b),
                               enhanced_pass=int(mean(b) <= target if low else mean(b) >= target)))
    # All paired nMSE tests form one family. These resamples can overlap.
    prev = 0.
    for i, row in enumerate(sorted(tests, key=lambda r: r["p_two_sided"])):
        prev = max(prev, min(1., (len(tests)-i)*row["p_two_sided"]))
        row["p_holm"] = prev
    write(out / "comparison.csv", scores)
    write(out / "shallow_summary.csv", ablations)
    write(out / "paired_nmse.csv", tests)
    for k in ("standard_pass", "enhanced_pass"):
        print(k, sum(r[k] for r in scores), "/", len(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    run(parser.parse_args().out)
