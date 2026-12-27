"""Test the paired terrain features alone without fitting a neural model."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from ssmtl.deep import scores
from .v2_cover import SCALES, SEEDS, indices, nearest, terrain


def prototype_probabilities(train, y, query):
    """Average the two fixed class probability vectors entering the feature map."""
    probs = []
    for scale in SCALES:
        views = [terrain(np.asarray(a, dtype=float), scale) for a in (train, query)]
        _, d = nearest(views, y)
        probs.append(softmax(-4*np.log1p(d), axis=1))
    return np.mean(probs, axis=0)


def run(data_dir, out):
    with np.load(data_dir / 'cover.npz') as data:
        x, y = data['X'], data['y']
    with (out / 'v2_cover_paired.jsonl').open() as f:
        paired = {r['seed']: r for r in map(json.loads, f)}
    with (out / 'v2_cover_control.csv').open('w', newline='') as f:
        writer = None
        for seed in SEEDS:
            tr, _, te = indices(y, seed, 'paired')
            prob = prototype_probabilities(x[tr], y[tr], x[te])
            direct = scores(y[te], prob-.5)
            row = dict(seed=seed, series=paired[seed]['series'])
            for k in ('acc', 'auc', 'top1'):
                row['prototype_'+k] = direct[k]
                row['ssmtlt_'+k] = paired[seed][k]
                row['difference_'+k] = paired[seed][k] - direct[k]
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    args = p.parse_args()
    run(args.data_dir, args.out)
