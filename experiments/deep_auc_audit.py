"""Replay standard COVER runs and isolate the metric effect of aliasing task lists."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from .deep import fit, preprocess, SETTINGS, split_indices
from ssmtl.deep import Penalty, scores


def audit(data_dir, out):
    with np.load(data_dir / "cover.npz") as dataset:
        x, y = dataset["X"], dataset["y"]
    with (out / "deep_cover.jsonl").open() as f:
        rows = list(map(json.loads, f))
    report = []
    for row in rows:
        seed = row["seed"]
        idx = split_indices(y, SETTINGS["cover"][0], seed)
        tr, va, te = (y[i] for i in idx)
        train, val, test = preprocess("cover", x, idx)
        reg = Penalty(row["gamma1"], row["gamma2"], row["phi"])
        model, log = fit("cover", train, tr, val, va, seed, reg, epochs=row["epochs"])
        with torch.no_grad():
            z = model(torch.as_tensor(test))
            prob = z.sigmoid().numpy()
        correct = scores(te, z.numpy())
        # [[]] * T aliases one list, so every per-task AUC becomes a pooled AUC.
        onehot = te[:, None] == np.arange(z.size(1))
        pooled = roc_auc_score(onehot.ravel(), prob.ravel())
        macro_prob = roc_auc_score(onehot, prob, average="macro")
        if log["best_epoch"] != row["best_epoch"] or any(
                abs(correct[k]-row[k]) > 1e-10 for k in ("acc", "auc", "top1")):
            raise ValueError(f"Cannot reproduce seed {seed}, check platform or versions")
        report.append(dict(seed=seed, epoch=log["best_epoch"], macro_auc_logits=correct["auc"],
                           macro_auc_probabilities=macro_prob, pooled_auc_probabilities=pooled))
    with (out / "deep_auc_audit.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(report[0]))
        table.writeheader()
        table.writerows(report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    audit(args.data_dir, args.out)
