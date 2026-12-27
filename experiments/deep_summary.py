"""Rebuild the paired Table 4 and layer-wise summaries from JSON Lines logs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def read_rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(keys, rows):
    results = {"runs": len(rows)}
    for name in keys:
        values = [r[name] for r in rows if r[name] is not None]
        results[name] = mean(values) if values else None
        results[name + "_sd"] = stdev(values) if len(values) > 1 else None
    return results


def save_csv(path, records):
    with path.open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(records[0]))
        table.writeheader()
        table.writerows(records)


def selected_rows(standard, extended):
    """Use only validation metrics, breaking ties in favor of the simpler option."""
    if len(standard) != len(extended) or not standard:
        raise ValueError("Expected matching, non-empty results")
    for a, b in zip(standard, extended):
        if (a["seed"], a["dataset"]) != (b["seed"], b["dataset"]):
            raise ValueError("Seeds / datasets do not match")
        take_b = b["val_acc"] + b["val_auc"] > a["val_acc"] + a["val_auc"]
        yield dict(b if take_b else a, selected="extended" if take_b else "standard",
                   train_seconds_both=a["seconds"] + b["seconds"])


def build(out):
    variants = []
    selected = []
    for name in ("mnist", "cover", "ssd"):
        standard = read_rows(out / f"deep_{name}.jsonl")
        extended = read_rows(out / f"deep_extended_{name}.jsonl")
        chosen = list(selected_rows(standard, extended))
        selected.extend(chosen)
        for tag, rows in (("standard", standard), ("extended", extended), ("selected", chosen)):
            summary = summarize(("acc", "auc", "top1", "val_acc", "val_auc"), rows)
            n_extended = sum(r.get("selected", tag) == "extended" for r in rows)
            seconds = mean(r.get("train_seconds_both", r["seconds"]) for r in rows)
            variants.append(dict(dataset=name, variant=tag, **summary, n_extended=n_extended,
                                 mean_train_seconds=seconds))
    with (out / "deep_selected.jsonl").open("w") as f:
        for row in selected:
            print(json.dumps(row), file=f)
    save_csv(out / "deep_summary.csv", variants)
    records = read_rows(out / "deep_structure.jsonl")
    layers = []
    for tag in ("full", "task", "feature"):
        subset = [r for r in records if r["variant"] == tag]
        for i in range(3):
            stats = [dict(row["layers"][i]) for row in subset]
            for x in stats:
                # Distinguish isolated zeros from those due to a whole removed group.
                w, n = x["weight_zero"], x["neuron_zero"]
                x["zero_within_active"] = (w - n) / (1 - n) if n < 1 else None
            summary = summarize(("neuron_zero", "weight_zero", "zero_within_active",
                                 "net_r", "unit_r", "unit_count"), stats)
            layers.append(dict(variant=tag, layer=i+1, **summary))
    save_csv(out / "deep_layers.csv", layers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    build(p.parse_args().out)
