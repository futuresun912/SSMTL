"""Aggregate sparse predictions, compact dimensions and all five structural pairs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def write(path, rows):
    with path.open('w', newline='') as f:
        table = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        table.writeheader()
        table.writerows(rows)


def summarize(rows, keys):
    result = dict(n=len(rows))
    for key in keys:
        values = [r[key] for r in rows if r[key] is not None]
        if len(values) != len(rows):
            raise ValueError(f'Undefined statistic {key}; inspect raw logs before averaging.')
        result[key] = mean(values)
        result[key+'_sd'] = stdev(values)
    return result


def check(rows, expected):
    if sorted(r['seed'] for r in rows) != list(expected):
        raise ValueError(f'Expected one result for each of {expected}')


def layer_rows(rows, **meta):
    for layer in range(3):
        vals = [dict(r['layers'][layer]) for r in rows]
        for v in vals:
            w, n = v['weight_zero'], v['neuron_zero']
            v['active_weight_zero'] = (w-n)/(1-n) if n < 1 else None
        yield dict(**meta, layer=layer+1, **summarize(
            vals, ('weight_zero', 'neuron_zero', 'active_weight_zero', 'net_r', 'unit_r')))


def prediction_summary(out):
    summary, layers = [], []
    for d in ('mnist', 'ssd'):
        records = read(out / f'v2_deep_{d}.jsonl')
        for seed in (2023, 3101):
            runs = range(seed, seed+10)
            rows = [r for r in records if r['seed'] in runs]
            check(rows, runs)
            stats = summarize(rows, ('acc', 'auc', 'top1', 'dense_acc', 'dense_auc', 'dense_top1',
                                     'weight_zero', 'neuron_zero', 'parameter_reduction'))
            summary.append(dict(dataset=d, first_seed=seed, **stats,
                                passed_guards=sum(r['guard_pass'] for r in rows),
                                max_compact_error=max(r['compact_max_logit_difference'] for r in rows),
                                mean_training_seconds=mean(r['fit']['seconds'] for r in rows),
                                mean_selection_seconds=mean(r['select_seconds'] for r in rows)))
            layers.extend(layer_rows(rows, dataset=d, first_seed=seed))
    write(out / 'v2_deep_summary.csv', summary)
    write(out / 'v2_deep_layers.csv', layers)


def trend_counts(rows):
    """Count splits where each pair of adjacent layers follows the stated direction."""
    counts = {}
    for key, sign in (('neuron_zero', 1), ('weight_zero', -1), ('net_r', 1), ('unit_r', -1)):
        trend = 'increases' if sign > 0 else 'decreases'
        count = 0
        for row in rows:
            vals = [layer[key] for layer in row['layers']]
            if len(vals) != 3 or None in vals:
                raise ValueError('Three valid layer statistics are required')
            count += all(sign * (b-a) > 0 for a, b in zip(vals, vals[1:]))
        counts[f'{key}_{trend}'] = count
    return counts


def structure_summary(out):
    layers, trends = [], []
    for origin in (1, 0):
        data = read(out / f'v2_deep_structure_{origin}.jsonl')
        for tag in ('full', 'task', 'feature'):
            rows = [r for r in data if r['variant'] == tag and r['origin'] == origin]
            check(rows, range(3101, 3106))
            trends.append(dict(origin=origin, variant=tag, n=len(rows), **trend_counts(rows)))
            layers.extend(layer_rows(rows, origin=origin, variant=tag,
                                     avg_acc=mean(r['acc'] for r in rows),
                                     avg_auc=mean(r['auc'] for r in rows)))
    write(out / 'v2_deep_structure_summary.csv', layers)
    write(out / 'v2_deep_structure_trends.csv', trends)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results'))
    args = p.parse_args()
    prediction_summary(args.out)
    structure_summary(args.out)
