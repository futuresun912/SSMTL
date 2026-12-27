"""Summarize every paired COVER structure fit and preserve negative comparisons."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .v4_structure import ARMS, SEEDS

DIRECTIONS = dict(neuron_zero=1, weight_zero=-1, net_r=1, unit_r=-1)


def aggregate(rows):
    keys = {(r['seed'], r['variant']) for r in rows}
    if len(keys) != len(rows) or keys != {(s, k) for k in ARMS for s in SEEDS}:
        raise ValueError('Require all matched structure fits with unique seeds')
    summary = []
    for name, reg in ARMS.items():
        block = sorted((r for r in rows if r['variant'] == name), key=lambda r: r['seed'])
        item = dict(variant=name, runs=len(block))
        for r in block:
            if (r['origin'] != int(name != 'demo_origin') or r['init'] != 'shared'
                    or r['epochs'] != 200 or r['lr'] != .001 or r['hidden_bias'] is not None
                    or any(r[k] != v for k, v in vars(reg).items())
                    or not np.isclose(np.mean(r['task_auc']), r['auc'])
                    or len(r['layers']) != 3 or len(r['task_auc']) != 7):
                raise ValueError('Mismatched settings or predictions')
            for a in r['layers']:
                if not np.isclose(a['net_r'], a['net_within'] + a['net_between']):
                    raise ValueError('Inconsistent correlation decomposition')
                nz = a['neuron_zero']
                if not np.isclose(nz + (1-nz)*a['active_weight_zero'], a['weight_zero']):
                    raise ValueError('Inconsistent sparsity rates')
        strict = np.ones(len(block), dtype=bool)
        for key in ('acc', 'auc', 'top1', 'seconds'):
            x = [r[key] for r in block]
            item[key] = np.mean(x)
            item[key+'_sd'] = np.std(x, ddof=1)
        for key in (*DIRECTIONS, 'active_weight_zero', 'net_between', 'net_within',
                    'relative_net_difference', 'relative_neuron_difference',
                    'neuron_norm_sum', 'weight_norm_sum'):
            x = np.array([[layer[key] for layer in r['layers']] for r in block])
            if not np.isfinite(x).all():
                raise ValueError('An undefined measurement needs explicit handling')
            for j, vals in enumerate(x.T, 1):
                item[f'{key}_{j}'] = np.mean(vals)
                item[f'{key}_{j}_sd'] = np.std(vals, ddof=1)
            if key in DIRECTIONS:
                followed = np.all(DIRECTIONS[key]*np.diff(x, axis=1) > 0., axis=1)
                strict &= followed
                item[key+'_strict'] = int(followed.sum())
        ref = sorted((r for r in rows if r['variant'] == 'full'), key=lambda r: r['seed'])
        for key in ('relative_net_difference', 'relative_neuron_difference',
                    'neuron_norm_sum', 'weight_norm_sum'):
            item['full_lower_'+key] = sum(x[key] < y[key] for a, b in zip(ref, block)
                                          for x, y in zip(a['layers'], b['layers']))
        item['all_strict'] = int(strict.sum())
        both = [np.diff([[layer[key] for layer in r['layers']] for r in block], axis=1)
                for key in ('neuron_zero', 'weight_zero')]
        item['both_sparsities_strict'] = int(np.all((both[0] > 0.) & (both[1] < 0.), axis=1).sum())
        summary.append(item)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    folder = p.parse_args().out
    with (folder/'v4_structure.jsonl').open() as f:
        rows = aggregate(list(map(json.loads, f)))
    with (folder/'v4_structure_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
