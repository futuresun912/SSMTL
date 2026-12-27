"""COVER sampling and model sensitivity. Never used for primary model selection."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from .v2_cover import SEEDS, split_indices, transform, fit, choose_support, calibrate, scores, layer_stats


def uniform_indices(y, seed):
    """2,000 random examples stratified to nearly equal class counts in the whole draw."""
    rng = np.random.default_rng(seed)
    rows = np.concatenate([rng.choice(np.flatnonzero(y == i), count, replace=False)
                           for i, count in enumerate([286]*5 + [285]*2)])
    tr, hold = train_test_split(rows, train_size=1200, random_state=seed+1, stratify=y[rows])
    va, te = train_test_split(hold, train_size=400, random_state=seed+2, stratify=y[hold])
    return tr, va, te


def evaluate(x, y, seed, sampling):
    tr, va, te = (uniform_indices(y, seed) if sampling == "uniform"
                  else split_indices(y, 2000, seed))
    train, val, test = transform([x[i] for i in (tr, va, te)], y[tr])
    model, w, p, _ = fit(train, val, y[tr], y[va], seed)
    chosen, _ = choose_support(model, w, p, val, y[va])
    trees = ExtraTreesClassifier(n_estimators=200, max_features=.45, random_state=seed,
                                 n_jobs=1).fit(x[tr], y[tr])
    with torch.no_grad():
        z = calibrate(chosen(torch.as_tensor(test)), w, p).numpy()
    forest = trees.predict_proba(x[te])
    stats = {}
    for i, layer in enumerate(layer_stats(chosen), start=1):
        for what in ("weight_zero", "neuron_zero"):
            stats[f"{what}_{i}"] = layer[what]
    # scores uses a zero threshold. Log(2*p) has the same boundary as p=0.5.
    for name, logits in [("SSMTLt", z), ("ExtraTrees", forest-.5),
                         ("mixture", .5*forest+.25*np.exp(z)-.5)]:
        test_scores = scores(y[te], logits)
        yield dict(sampling=sampling, seed=seed, model=name,
                   **{metric: test_scores[metric] for metric in ("acc", "auc", "top1")},
                   **{k: value if name == "SSMTLt" else "" for k, value in stats.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/v2"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.data_dir / "cover.npz") as data:
        x, y = data['X'], data['y']
    torch.set_num_threads(1)
    with (args.out / "v2_sampling.csv").open("w", newline="") as f:
        writer = None
        for sampling in ("uniform", "natural"):
            for seed in SEEDS:
                for row in evaluate(x, y, seed, sampling):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    main()
