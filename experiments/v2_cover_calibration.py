"""Replay paired COVER fits and isolate cross-class normalization effects."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ssmtl.deep import scores
from .v2_cover import SEEDS, indices, transform, fit, choose_support, calibrate


def replay(x, y, original):
    seed = original['seed']
    tr, va, te = indices(y, seed, 'paired')
    train, val, test = transform([x[i] for i in (tr, va, te)], y[tr])
    model, weight, prior, log = fit(train, val, y[tr], y[va], seed)
    winner, support = choose_support(model, weight, prior, val, y[va])
    with torch.no_grad():
        logits = winner(torch.as_tensor(test))
        alternatives = dict(
            selected=calibrate(logits, weight, prior),
            logits_softmax=logits.log_softmax(1)+np.log(2.),
            corrected_logits_softmax=(logits-weight.log()).log_softmax(1)+np.log(2.),
        )
    row = dict(seed=seed, series=original['series'])
    for name, value in alternatives.items():
        metrics = scores(y[te], value.numpy())
        for key in ('acc', 'auc', 'top1'):
            row[f'{name}_{key}'] = metrics[key]
            if name == 'selected' and abs(metrics[key]-original[key]) > 1.e-9:
                raise ValueError(f"Failed to reproduce seed {seed}. Check versions and platform.")
    if log['epoch'] != original['epoch'] or original['strength'] != support['strength']:
        raise ValueError(f"Checkpoint or support mismatch for seed {seed}")
    return row


def run(data_dir, out):
    torch.set_num_threads(1)
    with np.load(data_dir / 'cover.npz') as data:
        x, y = data['X'], data['y']
    with (out / 'v2_cover_paired.jsonl').open() as f:
        paired = {r['seed']: r for r in map(json.loads, f)}
    with (out / 'v2_cover_calibration.csv').open('w', newline='') as f:
        writer = None
        for seed in SEEDS:
            row = replay(x, y, paired[seed])
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    args = p.parse_args()
    run(args.data_dir, args.out)
