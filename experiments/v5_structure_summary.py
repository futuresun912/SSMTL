"""Reconstruct every V5 structural comparison and count strict trends."""
import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np

from .v2_summary import read, save
from .v4_structure_summary import DIRECTIONS
from .v5_structure import (ARMS, SEEDS, DEV, REPLICATION, SENSITIVITY, EPOCHS, BATCH,
                           GAIN_SD, RATES, HIDDEN_BIASES)

NORM_KEYS = ('relative_net_difference', 'relative_neuron_difference',
             'neuron_norm_sum', 'weight_norm_sum')


def validate(rows, suffix):
    development = suffix == '_dev'
    keys = [(r['variant'], r['seed']) for r in rows]
    arms = ('full',) if suffix else tuple(ARMS)
    seeds = {'': SEEDS, '_dev': DEV, '_replication': REPLICATION,
             '_sensitivity': SENSITIVITY}[suffix]
    if len(set(keys)) != len(keys) or set(keys) != {(v, s) for v in arms for s in seeds}:
        raise ValueError('Missing, repeated or unpaired structure fit')
    table = dict(zip(keys, rows))
    for r in rows:
        if (r['penalties'] != [asdict(p) for p in ARMS[r['variant']]]
                or r['epochs'] != EPOCHS or r['batch'] != BATCH
                or r['rates'] != list(RATES) or r['biases'] != list(HIDDEN_BIASES)
                or r['gain_sd'] != GAIN_SD or len(r['layers']) != 3
                or len(r['initial']) != 3
                or r['initial'] != table['full', r['seed']]['initial']):
            raise ValueError('Unmatched initialization, penalties or schedules')
        if development:
            if any(k in r for k in ('auc','acc','top1','task_auc','val_auc','val_acc')):
                raise ValueError('Development uses training data only')
        elif len(r['task_auc']) != 7 or not np.isclose(r['auc'], np.mean(r['task_auc']),
                                                      rtol=0, atol=1e-12):
            raise ValueError('Expected macro AUC')
        for layer in r['layers']:
            zero = layer['neuron_zero']
            if (layer['net_count'] != 21 or layer['unit_count'] == 0
                    or not np.isclose(layer['net_within'] + layer['net_between'], layer['net_r'])
                    or not np.isclose(zero + (1-zero)*layer['active_weight_zero'], layer['weight_zero'])):
                raise ValueError('Invalid correlation or sparsity record')
    return {v: [table[v, s] for s in seeds] for v in arms}


def matrix(block, key, phase='layers'):
    values = np.array([[l[key] for l in r[phase]] for r in block], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('An undefined statistic requires separate handling')
    return values


def aggregate(rows, suffix=''):
    development = suffix == '_dev'
    blocks = validate(rows, suffix)
    summary = []
    for name, block in blocks.items():
        out = dict(variant=name, runs=len(block))
        metrics = ('train_auc', 'seconds') if development else ('train_auc','seconds','acc','auc','top1')
        for key in metrics:
            x = np.array([r[key] for r in block])
            out[key], out[key + '_sd'] = x.mean(), x.std(ddof=1)
        tests = []
        for key in (*DIRECTIONS, 'active_weight_zero', 'net_within', 'net_between',
                    'unit_count', *NORM_KEYS):
            vals = matrix(block, key)
            for i, col in enumerate(vals.T, 1):
                out[f'{key}_{i}'] = col.mean()
                out[f'{key}_{i}_sd'] = col.std(ddof=1)
            if key in DIRECTIONS:
                passed = (np.diff(vals, axis=1)*DIRECTIONS[key] > 0.).all(axis=1)
                tests.append(passed)
                out[key + '_strict'] = int(passed.sum())
                for i, col in enumerate(matrix(block, key, 'initial').T, 1):
                    out[f'initial_{key}_{i}'] = col.mean()
            if key in NORM_KEYS:
                out['full_lower_' + key] = int((matrix(blocks['full'], key) < vals).sum())
        out['all_strict'] = int(np.all(tests, axis=0).sum())
        out['both_sparsities_strict'] = int(np.all(tests[:2], axis=0).sum())
        summary.append(out)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    folder = p.parse_args().out
    for suffix in ('', '_dev', '_replication', '_sensitivity'):
        name = 'v5_structure' + suffix
        records = aggregate(read(folder / (name + '.jsonl')), suffix=suffix)
        save(folder / (name + '_summary.csv'), records)
