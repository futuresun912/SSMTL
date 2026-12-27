"""Recompute all 18 targets for two COVER sampling designs with ordered support."""
import argparse
from pathlib import Path
import numpy as np
from .v2_summary import compare, save, read, values, check, BLOCKS
from .v2_confirm import SEEDS
from .v2_ordered import ordered, TOLERANCE


def audit(folder):
    source = read(folder / "v2_ordered.jsonl")
    locked = read(folder / "v2_confirmation.jsonl")
    reference = compare(folder)
    records = []
    for block, seeds in [*BLOCKS.items(), ("confirmation", SEEDS)]:
        data = source if block != "confirmation" else locked
        for mode in ("paired", "uniform"):
            cover = check([r for r in data if r.get("design") == mode and r["seed"] in seeds], seeds)
            for r in cover:
                if (r["n_train"], r["n_val"], r["n_test"]) != (1200, 400, 400):
                    raise ValueError("Unexpected COVER budget")
                if len(r["layers"]) != 3 or r["ordered"] != ordered(r["layers"]):
                    raise ValueError("Incorrect ordering diagnostics")
                if any(r["sparse_val_"+k] < r["val_"+k] - TOLERANCE for k in ("auc", "acc")):
                    raise ValueError("Validation guard violated")
                if len(r["task_auc"]) != 7 or abs(np.mean(r["task_auc"])-r["auc"]) > 1.e-10:
                    raise ValueError("Invalid task AUC")
            for target in reference:
                name, key = target["dataset"], target["metric"]
                if name == "cover" or block == "confirmation":
                    rows = cover if name == "cover" else check(
                        [r for r in locked if r["dataset"] == name], seeds)
                    a = values(rows, key)
                    mean, sd = a.mean(), a.std(ddof=1)
                else:
                    mean, sd = target[block], target[block+"_sd"]
                sign = 1 if target["direction"] == "max" else -1
                margin = sign * (mean - float(target["paper"]))
                records.append(dict(block=block, cover_sampling=mode, dataset=name, metric=key,
                                    n=len(seeds), paper=target["paper"], mean=mean, sd=sd,
                                    margin=margin, meets=int(margin >= 0),
                                    strict_order=sum(r["ordered"] for r in cover) if name == "cover" else ""))
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/v2"))
    out = p.parse_args().out
    table = audit(out)
    save(out / "v2_ordered_comparison.csv", table)
    for cohort in (*BLOCKS, "confirmation"):
        for policy in ("paired", "uniform"):
            part = [r for r in table if r["block"] == cohort and r["cover_sampling"] == policy]
            print(cohort, policy, sum(r["meets"] for r in part), "/", len(part))
