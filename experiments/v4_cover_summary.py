"""Validate complete, paired V4 COVER records and summarize by model."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .v4_cover import ARMS, SEEDS


def audit(rows):
    """Require the frozen seed set and match counts, coefficients and decisions."""
    variants = (*ARMS, 'density', 'v2')
    table = {(r['seed'], r['variant']): r for r in rows}
    if len(table) != len(rows) or set(table) != {(s, m) for s in SEEDS for m in variants}:
        raise ValueError('Expected one record for every model and seed')
    for r in rows:
        seed, variant = r['seed'], r['variant']
        if (r['dataset'] != 'cover' or [r[k] for k in ('n_train', 'n_val', 'n_test')] !=
                [1200, 400, 400] or r['counts'] != table[seed, 'full']['counts'] or
                len(r['counts']) != 7 or sum(r['counts']) != 1200):
            raise ValueError('Unmatched draw')
        if (len(r['task_auc']) != 7 or not np.isclose(np.mean(r['task_auc']), r['auc'], atol=1e-12,
                                                       rtol=0.) or
                not all(0. <= x <= 1. for x in (*r['task_auc'], r['acc'], r['top1']))):
            raise ValueError('Invalid test scores')
        if variant in ARMS:
            winner = max(r['history'], key=lambda h: h['auc'])
            if (any(r[k] != v for k, v in vars(ARMS[variant]).items()) or
                    winner['epoch'] != r['best_epoch'] or winner['auc'] != r['val_auc']):
                raise ValueError('Incorrect hyperparameters or validation checkpoint')
        if variant != 'density':
            if (len(r['layers']) != 3 or any(not 0 <= l[k] <= 1 for l in r['layers']
                                             for k in ('neuron_zero', 'weight_zero'))):
                raise ValueError('Invalid hidden sparsity')
    summary = []
    for m in variants:
        group = [table[s, m] for s in SEEDS]
        row = dict(variant=m, n=len(group))
        for k in ('acc', 'auc', 'top1'):
            vals = np.array([r[k] for r in group])
            delta = np.array([table[s, 'full'][k] for s in SEEDS])-vals
            row.update({k: vals.mean(), k+'_sd': vals.std(ddof=1), 'full_minus_'+k: delta.mean(),
                        'full_wins_'+k: int((delta > 1.e-12).sum())})
        row['auc_median'] = np.median([r['auc'] for r in group])
        row['paired_median_auc_delta'] = np.median(
            [table[s, 'full']['auc']-table[s, m]['auc'] for s in SEEDS])
        for i, k in enumerate(np.mean([r['task_auc'] for r in group], axis=0), 1):
            row[f'auc_task_{i}'] = k
        for k in ('raw_auc', 'raw_acc', 'feature_seconds', 'train_seconds',
                  'total_fit_seconds', 'best_epoch'):
            row[k] = np.mean([r[k] for r in group]) if k in group[0] else ''
        for k in ('neuron_zero', 'weight_zero', 'net_r', 'unit_r'):
            for layer in range(3):
                values = [r['layers'][layer][k] for r in group if 'layers' in r
                          and r['layers'][layer][k] is not None]
                row[f'{k}_{layer+1}'] = np.mean(values) if values else ''
            sign = 1 if k in ('net_r', 'neuron_zero') else -1
            series = [[l[k] for l in r['layers']] for r in group if 'layers' in r]
            valid = [a for a in series if None not in a]
            row[f'{k}_strict'] = sum(all(sign*np.diff(a) > 0) for a in valid) if valid else ''
            row[f'{k}_valid'] = len(valid)
            if k in ('neuron_zero', 'weight_zero'):
                sizes = (50, 50, 25) if k == 'neuron_zero' else (54*50, 50*50, 50*25)
                row[f'{k}_pooled'] = (np.average(np.mean(valid, axis=0), weights=sizes)
                                       if valid else '')
        summary.append(row)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    out = p.parse_args().out
    with (out/'v4_cover.jsonl').open() as src:
        summary = audit(list(map(json.loads, src)))
    with (out/'v4_cover_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary[0], lineterminator='\n')
        w.writeheader()
        w.writerows(summary)
