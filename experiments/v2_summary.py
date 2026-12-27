"""Audit complete seed sets and compare both blocks with Tables 2 and 4."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

BLOCKS = {"paired": tuple(range(2023, 2033)), "fresh": tuple(range(3101, 3111))}
REGRESSION = ("rf1", "sarcos", "parkinsons", "isolet")
CLASSIFICATION = ("mnist", "cover", "ssd")
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding="utf8") as stream:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in stream]
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check(rows, expected):
    if sorted(int(r["seed"]) for r in rows) != sorted(expected):
        raise ValueError("Missing, unexpected or duplicate seed")
    return sorted(rows, key=lambda r: int(r["seed"]))


def values(rows, key):
    a = np.array([float(r[key]) for r in rows])
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Nonfinite metric {key}")
    return a


def samples(folder, name):
    if name in REGRESSION:
        rows = [r for r in read(folder / f"v2_{name}.csv")
                if r["variant"] == "full" and r["stage"] == "selected"]
        if any(r["converged"] != "True" for r in rows):
            raise ValueError(f"{name} has an unconverged source fit")
    else:
        tag = "cover_paired" if name == "cover" else "deep_"+name
        rows = read(folder / f"v2_{tag}.jsonl")
        for r in rows:
            if not np.isclose(np.mean(r["task_auc"]), r["auc"], atol=1.e-10, rtol=0):
                raise ValueError("Expected macro task AUC")
            if name == "cover" and (r["design"] != "paired" or r["n_train"] != 1200):
                raise ValueError("COVER primary budget or sampling mismatch")
    if any(r["dataset"] != name for r in rows):
        raise ValueError("Incorrect source dataset")
    return check(rows, sum(BLOCKS.values(), ()))


def compare(folder):
    paper = read(ROOT / "results" / "comparison.csv")
    source = {name: samples(folder, name) for name in REGRESSION + CLASSIFICATION}
    expected = {(n, k) for n in source for k in
                (("nmse", "mae", "ev") if n in REGRESSION else ("acc", "auc"))}
    if len(paper) != len(expected) or {(r["dataset"], r["metric"]) for r in paper} != expected:
        raise ValueError("Invalid paper target set")
    result = []
    for target in paper:
        name, key = target["dataset"], target["metric"]
        sign = -1 if key in ("nmse", "mae") else 1
        row = {k: target[k] for k in ("dataset", "metric", "direction", "paper", "paper_sd")}
        row["v1_enhanced"] = target["enhanced"]
        for tag, seeds in BLOCKS.items():
            v = values([r for r in source[name] if int(r["seed"]) in seeds], key)
            delta = sign * (v.mean() - float(target["paper"]))
            row.update({tag: v.mean(), tag+"_sd": v.std(ddof=1), tag+"_margin": delta,
                        tag+"_pass": int(delta >= 0), tag+"_splits_met": int(np.sum(
                            sign*(v-float(target["paper"])) >= 0))})
        result.append(row)
    return result


def ablations(folder):
    for name in REGRESSION:
        records = read(folder / f"v2_{name}.csv")
        for block, seeds in BLOCKS.items():
            for stage in ("initial", "selected"):
                def members(variant):
                    return check([r for r in records if r["variant"] == variant and
                                  r["stage"] == stage and int(r["seed"]) in seeds], seeds)
                full = members("full")
                variants = ["full"]
                if block == "paired" and name in ("rf1", "isolet"):
                    variants.extend(["feature", "task", "element", "vector", "h1", "h3"])
                for variant in variants:
                    m = members(variant)
                    delta = values(m, "nmse") - values(full, "nmse")
                    yield dict(dataset=name, block=block, stage=stage, variant=variant,
                               n=len(m), converged=sum(r["converged"] == "True" for r in m),
                               **{k: values(m, k).mean() for k in
                                  ("nmse", "mae", "ev", "row_zero", "entry_zero")},
                               nmse_minus_full=delta.mean(), full_wins=int((delta > 1.e-5).sum()),
                               ties=int((abs(delta) <= 1.e-5).sum()),
                               full_losses=int((delta < -1.e-5).sum()))


def sensitivity(folder):
    sampling = read(folder / "v2_sampling.csv")
    for dataset in ("uniform", "natural"):
        for model in ("SSMTLt", "ExtraTrees", "mixture"):
            rows = check([r for r in sampling if r["sampling"] == dataset and r["model"] == model],
                         sum(BLOCKS.values(), ()))
            for block, seeds in BLOCKS.items():
                sel = [r for r in rows if int(r["seed"]) in seeds]
                out = dict(sampling=dataset, model=model, block=block, n=len(sel))
                for k in ("acc", "auc", "top1"):
                    a = values(sel, k)
                    out[k], out[k+"_sd"] = a.mean(), a.std(ddof=1)
                yield out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/v2"))
    p.add_argument("--sampling", action="store_true")
    out = p.parse_args()
    results = compare(out.out)
    save(out.out / "v2_comparison.csv", results)
    save(out.out / "v2_shallow_summary.csv", list(ablations(out.out)))
    if out.sampling:
        save(out.out / "v2_sampling_summary.csv", list(sensitivity(out.out)))
    for tag in BLOCKS:
        missed = [(r["dataset"], r["metric"]) for r in results if not r[tag+"_pass"]]
        print(tag, len(results)-len(missed), "/", len(results), "missed", missed)
