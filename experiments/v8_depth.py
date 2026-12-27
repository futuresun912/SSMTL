"""COVER with varied starts, stratified gain draws and Figure 4–5 coefficients."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri
import torch

from ssmtl.deep import SoftSharingMLP
from .v2_summary import read, save, check
from .v5_audit import validate_scores
from .v5_cover import report, draw
from .v6_audit import summarize_scores
from .v7_cover import _fit
from .v7_geometric import figure_settings, RATES
from .v7_map import TerrainEvidence

DEV = tuple(range(11301, 11313))
SEEDS = tuple(range(13101, 13121))
CONTROLS = SEEDS[:10]
STARTS = tuple(range(15101, 15111))
ARMS = ('full', 'v7', 'feature', 'task', 'none', 'flat')
BIAS = (.1, .15, .015)
SCALE = (20., 7., .82, 1./(20.*7.*.82))


def config(seed, arm='full'):
    if arm not in ARMS:
        raise ValueError('Unknown depth experiment')
    if arm == 'v7':
        return figure_settings(seed, 'varied')
    cfg = figure_settings(seed, 'full' if arm == 'flat' else arm)
    cfg.update(init=seed, sd=[.68]*3 if arm == 'flat' else [1.8, .68, .35],
               exponent=[1.08, .73, 0., 0.], scale=list(SCALE),
               biases=list(BIAS), rates=[s*r for s, r in zip(SCALE, RATES)],
               initializer='orthogonal_quantiles')
    return cfg


@torch.no_grad()
def initialize(init, sd, exponent):
    """Vary both the shared orthogonal frame and assignment of row magnitudes."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(init)
        net = SoftSharingMLP(54, 7)
        gains = []
        for j, (w, b) in enumerate(zip(net.weights[:-1], net.biases[:-1])):
            tasks, width, _ = w.shape
            torch.nn.init.orthogonal_(w[0], gain=1./3**.5)
            w[1:].copy_(w[:1].clone().expand_as(w[1:]))
            b.fill_(BIAS[j])
            z = ndtri((np.arange(tasks)+.5)/tasks)
            levels = torch.tensor(np.exp(z*sd[j]).clip(.05, 5.), dtype=w.dtype)
            g = torch.stack([levels[torch.randperm(tasks)] for _ in range(width)]).T[..., None]
            g /= g.square().mean().sqrt()
            w.mul_(g)
            gains.append(g.pow(exponent[j]) if exponent[j] else None)
        # Keep the output magnitudes balanced across draws, permuting their positions.
        head = net.weights[-1]
        d = head.shape[-1]
        sign = torch.tensor([1. if i % 2 == 0 else -1. for i in range(d)])
        v = ((torch.arange(d)+.5)/d)*sign
        v = v[torch.randperm(d)]/v.norm()/3**.5
        head.copy_(v.expand_as(head))
        net.biases[-1].zero_()
        return net, gains+[None]


def fit(views, labels, teacher, seed, arm='full', *, start=None):
    """Train with shuffle seed and an optional independent initialization seed."""
    cfg = config(seed if start is None else start, arm)
    if arm == 'v7':
        return _fit(views, labels, teacher, seed, cfg)
    return _fit(views, labels, teacher, seed, cfg, initializer=initialize)


def seeds_for(arm):
    if arm == 'full':
        return DEV + SEEDS
    return SEEDS if arm == 'v7' else CONTROLS


def records(x, y, seed, independent=False):
    train, val, test = draw(y, seed, 'natural')
    ev = val if seed in DEV else test
    mapping, views, soft = TerrainEvidence.fit_transform(x[train], y[train])
    query, _ = mapping.transform(x[ev])
    # Independent starts hold the split, input map and minibatch order fixed.
    for start in STARTS if independent else (seed,):
        for arm in ('full', 'v7') if independent else ARMS:
            if seed not in seeds_for(arm):
                continue
            net, weight, initial = fit(views, y[train], soft, seed, arm, start=start)
            stats = report(net, query, y[ev], weight, torch.zeros(7))
            row = dict(seed=seed, design='natural', arm=arm, config=config(start, arm),
                       initial=initial, split='validation' if seed in DEV else 'test',
                       counts=np.bincount(y[train]).tolist(), eval_counts=np.bincount(y[ev]).tolist(),
                       prior=[0.]*7, **stats)
            if independent:
                row['start'] = start
            yield row


def run(data_dir, out, *, independent=False):
    with np.load(data_dir/'cover.npz') as data:
        x, y = data['X'], data['y']
    out.mkdir(exist_ok=True, parents=True)
    path = out/('v8_depth_starts.jsonl' if independent else 'v8_depth.jsonl')
    with path.open('w') as stream:
        for seed in SEEDS[:1] if independent else DEV + SEEDS:
            for row in records(x, y, seed, independent):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print('depth', seed, row.get('start', seed), row['arm'], flush=True)


def validate(row, *, separate_start=False):
    seed, arm = row['seed'], row['arm']
    if separate_start:
        if seed != SEEDS[0] or row['start'] not in STARTS or arm not in ('full', 'v7'):
            raise ValueError('Expected a fixed split and an independent start')
    elif 'start' in row:
        raise ValueError('Unexpected extra initialization seed')
    start = row.get('start', seed)
    if (arm not in ARMS or seed not in seeds_for(arm) or row['config'] != config(start, arm)
            or row['split'] != ('validation' if seed in DEV else 'test')
            or row['design'] != 'natural' or row['prior'] != [0.]*7
            or row['counts'] != [437, 585, 74, 5, 20, 36, 43]
            or row['eval_counts'] not in ([146, 195, 24, 2, 7, 12, 14], [146, 195, 25, 2, 6, 12, 14])):
        raise ValueError('Unexpected split or model preset')
    validate_scores(row, 7)
    validate_scores(dict(row['raw'], layers=row['layers']), 7)
    if not 0 <= row['pooled_auc'] <= 1:
        raise ValueError('Invalid pooled score')
    for stage in ('initial', 'layers'):
        if len(row[stage]) != 3:
            raise ValueError('Expected three hidden layers')
        for layer, width, inputs in zip(row[stage], (50, 50, 25), (54, 50, 50)):
            if (layer['net_count'] != 21 or not 0 < layer['unit_count'] <= width*21
                    or not 0 <= layer['neuron_zero'] <= layer['weight_zero'] <= 1
                    or any(not abs(layer[k]) <= 1.000000000001 for k in ('net_r', 'unit_r'))):
                raise ValueError('Invalid layer statistics')
            for key, size in [('neuron_zero', width*7), ('weight_zero', width*inputs*7)]:
                count = layer[key]*size
                if abs(count - round(count)) > 1.e-8:
                    raise ValueError('Sparsity is inconsistent with the layer size')


def summarize(rows, independent):
    for row in rows:
        validate(row)
    arms = {a: check([x for x in rows if x['arm'] == a], seeds_for(a)) for a in ARMS}
    full = {r['seed']: r for r in arms['full']}
    summary, effects = [], []
    for row in independent:
        validate(row, separate_start=True)
        if row['eval_counts'] != full[SEEDS[0]]['eval_counts']:
            raise ValueError('Independent starts have a mismatched holdout')
    for arm in ('full', 'v7'):
        starts = sorted([r for r in independent if r['arm'] == arm], key=lambda r: r['start'])
        if tuple(x['start'] for x in starts) != STARTS:
            raise ValueError('Missing or duplicate independent start')
        arms[arm].extend(starts)
    for arm, records in arms.items():
        for row in records:
            ref = full[row['seed']]
            if (row['eval_counts'] != ref['eval_counts'] or
                    (arm in ('task', 'feature', 'none') and ref['initial'] != row['initial'])):
                raise ValueError('Mismatched paired runs')
        panels = [('matched', CONTROLS)]
        if arm in ('full', 'v7'):
            panels.extend([('combined', SEEDS), ('independent_starts', STARTS)])
        if arm == 'full':
            panels.append(('development', DEV))
        for name, seeds in panels:
            if name == 'independent_starts':
                panel = [x for x in records if 'start' in x]
            else:
                panel = check([x for x in records if 'start' not in x and x['seed'] in seeds], seeds)
            entry = summarize_scores(panel, 'natural', arm, 'fixed14', name)
            for j in range(3):
                for key in ('net_r', 'unit_r'):
                    entry[f'initial_{key}_{j+1}'] = np.mean([x['initial'][j][key] for x in panel])
            summary.append(entry)
    # Fixed strength ablations. The first ten test draws share their start and minibatch order.
    for key in ('net_r', 'unit_r', 'neuron_zero', 'weight_zero'):
        control = 'feature' if key.endswith('_r') else 'task'
        partial = {r['seed']: r for r in arms[control]}
        for j in range(3):
            values = [np.array([group[s]['layers'][j][key] for s in CONTROLS])
                      for group in (full, partial)]
            delta = values[0]-values[1]
            effects.append(dict(metric=key, layer=j+1, control=control, full=values[0].mean(),
                                partial=values[1].mean(), delta=delta.mean(), sd=delta.std(ddof=1),
                                greater=int((delta>0).sum()), equal=int((delta==0).sum()),
                                runs=len(delta)))
    return summary, effects


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v8'))
    p.add_argument('--summary', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    if not args.summary:
        run(args.data_dir, args.out)
        run(args.data_dir, args.out, independent=True)
    table, contrasts = summarize(read(args.out/'v8_depth.jsonl'), read(args.out/'v8_depth_starts.jsonl'))
    save(args.out/'v8_depth_summary.csv', table)
    save(args.out/'v8_depth_effects.csv', contrasts)
    for item in table:
        print(item['arm'], item['cohort'], item['all_strict'], '/', item['runs'])
