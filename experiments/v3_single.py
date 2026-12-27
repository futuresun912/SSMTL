"""Remove one Table 1 term at a time from the primary COVER structure fit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .v3_structure import (ARMS, SEEDS, SETTINGS, evaluate, fit_structure,
                           preprocess, split_indices)


TARGETS = dict(net_diff='net_difference_sum', neuron_diff='neuron_difference_sum',
               neuron='neuron_norm_sum', weight='weight_norm_sum')


def contrasts(data_dir, out):
    with np.load(data_dir / 'cover.npz') as source:
        x, y = source['X'], source['y']
    with (out / 'v3_structure.jsonl').open() as f:
        base = [r for r in map(json.loads, f) if r['variant'] == 'full'
                and not r['shared'] and r['origin'] == 1]
    if sorted(r['seed'] for r in base) != list(SEEDS):
        raise ValueError('Run the complete V3 structure experiment first')
    for control in sorted(base, key=lambda r: r['seed']):
        seed = control['seed']
        if (control['dataset'] != 'cover' or control['epochs'] != 200 or
                any(control[k] != v for k, v in vars(ARMS['full']).items())):
            raise ValueError('Unexpected settings in full model')
        ix = split_indices(y, SETTINGS['cover'][0], seed)
        train, val, test = preprocess('cover', x, ix)
        for drop, key in TARGETS.items():
            model = fit_structure(train, y[ix[0]], ARMS['full'], seed, drop=drop)
            run = evaluate(model, val, y[ix[1]], test, y[ix[2]])
            for i, (a, b) in enumerate(zip(control['layers'], run['layers'], strict=True), 1):
                row = dict(seed=seed, drop=drop, layer=i, full_sum=a[key], omitted_sum=b[key],
                           ratio=a[key]/b[key], full_lower=int(a[key] < b[key]))
                for metric in ('weight_zero', 'neuron_zero', 'net_r', 'unit_r'):
                    row['full_'+metric], row['omitted_'+metric] = a[metric], b[metric]
                for metric in ('acc', 'auc', 'top1'):
                    row['full_'+metric], row['omitted_'+metric] = control[metric], run[metric]
                yield row
            print(seed, drop, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with (args.out/'v3_single.csv').open('w', newline='') as f:
        writer = None
        for record in contrasts(args.data_dir, args.out):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=record, lineterminator='\n')
                writer.writeheader()
            writer.writerow(record)
            f.flush()
