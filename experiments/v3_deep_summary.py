"""Check the ten-seed Table A3 experiment and summarize its predictive and structural scores."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .v3_deep import CONFIG, SETTINGS

PAPER = dict(mnist=(.9670, .9951), cover=(.8904, .9566), ssd=(.9450, .9802))


def check(row, name):
    size, tasks, hidden, batch = SETTINGS[name]
    expected = dict(dataset=name, n_train=size*3//5, n_val=size//5, n_test=size//5,
                    tasks=tasks, hidden=list(hidden), batch_size=batch, epoch_cap=200,
                    input_dim=dict(mnist=154, cover=54, ssd=48)[name], **CONFIG)
    if any(row[key] != value for key, value in expected.items()):
        raise ValueError(f"Unexpected training configuration for {name}")
    if not 1 <= row['best_epoch'] <= row['epochs'] <= 200:
        raise ValueError("Invalid epoch")
    history = row['history']
    if row['epochs'] % 5 or [h['epoch'] for h in history] != list(range(5, row['epochs']+1, 5)):
        raise ValueError("Incomplete history")
    if any(not 0 <= h[k] <= 1 for h in history for k in ('acc', 'auc')):
        raise ValueError("Invalid validation scores")
    winner = history[0]
    for checkpoint in history:
        if checkpoint['acc']+checkpoint['auc'] > winner['acc']+winner['auc']:
            winner = checkpoint
        if checkpoint['epoch']-winner['epoch'] >= row['patience']:
            if checkpoint['epoch'] != row['epochs']:
                raise ValueError("Training exceeded the patience limit")
            break
    else:
        if row['epochs'] != row['epoch_cap']:
            raise ValueError("Training stopped before patience or epoch limit")
    if (winner['epoch'] != row['best_epoch'] or winner['acc'] != row['val_acc']
            or winner['auc'] != row['val_auc']):
        raise ValueError("Checkpoint fails validation selection rule")
    if (len(row['task_auc']) != tasks or
            not math.isclose(row['auc'], mean(row['task_auc']), abs_tol=1e-12)):
        raise ValueError("Macro AUC differs from the mean per-task AUC")
    if len(row['layers']) != len(hidden):
        raise ValueError("Missing hidden layer diagnostics")
    for layer in row['layers']:
        if not 0 <= layer['neuron_zero'] <= layer['weight_zero'] <= 1:
            raise ValueError("Invalid exact sparsity")
        for key in ('unit_r', 'net_r'):
            if layer[key] is not None and not -1.0000001 <= layer[key] <= 1.0000001:
                raise ValueError("Invalid layer correlation")
    for value in [row['auc'], row['acc'], row['top1'], *row['task_auc']]:
        if not 0 <= value <= 1:
            raise ValueError("Score outside [0,1]")


def read_rows(out, name, terrain=False):
    suffix = '_terrain' if terrain else ''
    with (out / f'v3_deep_{name}{suffix}.jsonl').open() as fp:
        rows = list(map(json.loads, fp))
    if sorted(row['seed'] for row in rows) != list(range(4101, 4111)):
        raise ValueError(f"Expected seeds 4101 through 4110 exactly once for {name}")
    for row in rows:
        check(row, name)
        if row.get('representation') != ('terrain' if terrain else None):
            raise ValueError(f"Unexpected feature representation for {name}")
    return sorted(rows, key=lambda row: row['seed'])


def write_csv(out, stem, rows):
    with (out / f'v3_deep_{stem}.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def compare_terrain(out):
    pairs = []
    for raw, terrain in zip(read_rows(out, 'cover'), read_rows(out, 'cover', terrain=True)):
        pair = dict(seed=raw['seed'])
        for key in ('acc', 'auc', 'top1', 'val_acc', 'val_auc'):
            pair['raw_'+key] = raw[key]
            pair['terrain_'+key] = terrain[key]
            pair['delta_'+key] = terrain[key]-raw[key]
        pairs.append(pair)
    write_csv(out, 'cover_pairs', pairs)


def summarize(out):
    metrics, layers = [], []
    for name, (acc, auc) in PAPER.items():
        rows = read_rows(out, name)
        record = dict(dataset=name, runs=len(rows), paper_acc=acc, paper_auc=auc)
        for key in ('acc', 'auc', 'top1', 'val_acc', 'val_auc', 'seconds', 'best_epoch', 'epochs'):
            values = [row[key] for row in rows]
            record[key], record[key+'_sd'] = mean(values), stdev(values)
        record['delta_acc'] = record['acc'] - acc
        record['delta_auc'] = record['auc'] - auc
        metrics.append(record)
        for index in range(3):
            layer = dict(dataset=name, runs=len(rows), layer=index+1)
            for key in ('weight_zero', 'neuron_zero', 'net_r', 'unit_r'):
                values = [row['layers'][index][key] for row in rows]
                valid = [v for v in values if v is not None]
                layer[key] = mean(valid) if valid else None
                layer[key+'_sd'] = stdev(valid) if len(valid) > 1 else None
            layers.append(layer)
    for stem, rows in [('summary', metrics), ('layers', layers)]:
        write_csv(out, stem, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path("results"))
    parser.add_argument('--terrain', action='store_true', help='Also compare the COVER feature control')
    args = parser.parse_args()
    summarize(args.out)
    if args.terrain:
        compare_terrain(args.out)
