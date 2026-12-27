"""Run the locked, depth-constrained extension on a third ten-seed block."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .v2_deep import process
from .v2_ordered import run as ordered_run, ordered
from .v2_shallow import design, split, evaluate, load_pool
from .v2_summary import check, values, read, save, ROOT, REGRESSION

SEEDS = tuple(range(5101, 5111))
JOBS = (*REGRESSION, "mnist", "ssd", "paired", "uniform")


def run(job, data_dir, folder, seeds):
    if job in REGRESSION:
        pool = load_pool(data_dir, job)
    else:
        name = job if job in ("mnist", "ssd") else "cover"
        with np.load(data_dir / f"{name}.npz") as data:
            x, y = data["X"], data["y"]
    for seed in seeds:
        if job in REGRESSION:
            parts = design(job, split(pool, job, seed))
            _, row = evaluate(job, seed, parts, "full")
        elif job in ("mnist", "ssd"):
            row = process(job, x, y, seed)
        else:
            row = ordered_run(x, y, job, seed)
            row["series"] = "confirmation"
        with (folder / f"{job}_{seed}.json").open("w") as f:
            json.dump(row, f, allow_nan=False)
        print(job, seed, flush=True)


def aggregate(folder, out):
    with (out / "v2_confirmation.jsonl").open("w") as f:
        for job in JOBS:
            for seed in SEEDS:
                row = json.loads((folder / f"{job}_{seed}.json").read_text())
                print(json.dumps(row, allow_nan=False), file=f)
    return summarize(out)


def summarize(out):
    results = read(out / "v2_confirmation.jsonl")
    if len(results) != len(JOBS)*len(SEEDS):
        raise ValueError("Incomplete confirmation")
    table = []
    for target in read(ROOT / "results" / "comparison.csv"):
        name, key = target["dataset"], target["metric"]
        for mode in (("paired", "uniform") if name == "cover" else ("shared",)):
            rows = check([r for r in results if r["dataset"] == name and
                          r.get("design", "shared") == mode], SEEDS)
            if name == "cover":
                for r in rows:
                    if r["ordered"] != ordered(r["layers"]) or r["n_train"] != 1200:
                        raise ValueError("Invalid structure flag or training budget")
            a = values(rows, key)
            sign = 1 if target["direction"] == "max" else -1
            margin = sign*(a.mean() - float(target["paper"]))
            table.append(dict(dataset=name, sampling=mode, metric=key, n=len(a),
                              paper=target["paper"], mean=a.mean(), sd=a.std(ddof=1),
                              margin=margin, meets=int(margin >= 0),
                              ordered_runs=sum(r["ordered"] for r in rows) if name == "cover" else ""))
    save(out / "v2_confirmation.csv", table)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/v2"))
    p.add_argument("--jobs", choices=JOBS, nargs="+", default=JOBS)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--mode", choices=("run", "parts", "aggregate", "audit"), default="run")
    args = p.parse_args()
    work = args.out / "confirmation"
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        if args.mode in ("run", "parts"):
            work.mkdir(parents=True, exist_ok=True)
            for job in args.jobs:
                run(job, args.data_dir, work, args.seeds)
        if args.mode in ("run", "aggregate"):
            aggregate(work, args.out)
        if args.mode == "audit":
            summarize(args.out)
