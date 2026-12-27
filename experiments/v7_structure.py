"""Four-term COVER depth study on the original features. See V7_STRUCTURE.md."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from ssmtl.blocks import BlockAdam
from ssmtl.deep import SoftSharingMLP
from ssmtl.depth import LayerPenalty
from .deep import SETTINGS, split_indices
from .v2_summary import check, read, save
from .v4_structure import measure, prepare
from .v4_structure_summary import DIRECTIONS
from . import v5_structure
from .v6_raw import evaluate

DEV = tuple(range(11001, 11007))
SEEDS = tuple(range(11101, 11121))
CONTROLS = SEEDS[:5]
START = 42
EPOCHS, DECAY, BATCH = 24, 19, 256
RATES = (.0008, .0025, .007, .007)
GAIN_SD = (1.8, .56, .8)
MODES = ('shared', 'shared', 'diagonal', 'diagonal')
# Network, neuron, row and entry. Directional extensions are absent in every arm.
COEFFICIENTS = ((.5, 2, 2, 120), (.75, 15, 125, 20),
                (22, 32, 90, .5), (.0625, 16, 160, .625))
FULL = tuple(LayerPenalty(*(c * 1e-6 for c in row)) for row in COEFFICIENTS)
ARMS = dict(full=FULL, varied=FULL, diagonal=FULL, no_gain=FULL,
            table=tuple(v5_structure.ARMS['table']),
            feature=tuple(replace(p, network=0., neuron=0.) for p in FULL),
            task=tuple(replace(p, row=0., entry=0.) for p in FULL))


def cases(dev):
    return (DEV, ('full',)) if dev else (SEEDS, tuple(ARMS))


def included(seeds, arm):
    if arm in ('full', 'varied'):
        return tuple(seeds)
    return tuple(s for s in seeds if s in CONTROLS)


def config(arm, seed):
    return dict(start=seed if arm == 'varied' else START, epochs=EPOCHS, decay=DECAY,
                batch=BATCH, biases=list(v5_structure.HIDDEN_BIASES), gain_sd=list(GAIN_SD),
                modes=['diagonal'] * 4 if arm == 'diagonal' else list(MODES),
                scale_steps=arm not in ('diagonal', 'no_gain'), rates=list(RATES),
                penalties=[asdict(p) for p in ARMS[arm]])


@torch.no_grad()
def initialize():
    """Draw exchangeable positive gains. No parameters are tied during training."""
    _, tasks, hidden, _ = SETTINGS['cover']
    net = SoftSharingMLP(54, tasks, hidden)
    gains = []
    for i, (sd, bias) in enumerate(zip(GAIN_SD, v5_structure.HIDDEN_BIASES)):
        w = net.weights[i]
        w[1:].copy_(w[:1].clone().expand_as(w[1:]))
        net.biases[i].fill_(bias)
        g = (torch.randn(*w.shape[:2], 1) * sd).exp().clip(.05, 5.)
        g /= g.square().mean().sqrt()
        w.mul_(g)
        gains.append(g)
    return net, (gains[0], gains[1], None, None)


def fit(train, y, seed, arm):
    """Return the terminal model. Validation and test data stay outside training."""
    settings = config(arm, seed)
    x = torch.as_tensor(train, dtype=torch.float32)
    labels = F.one_hot(torch.as_tensor(y).long(), 7).float()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(settings['start'])
        net, gains = initialize()
        initial = measure(net)
        opt = BlockAdam(net, ARMS[arm], RATES, settings['modes'],
                        gains if settings['scale_steps'] else None)
        order = torch.Generator().manual_seed(seed)
        for epoch in range(1, EPOCHS + 1):
            if epoch == DECAY:
                for group in opt.param_groups:
                    group['lr'] *= .5
            for ix in torch.randperm(len(x), generator=order).split(BATCH):
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(net(x[ix]), labels[ix]).backward()
                opt.step()
        return net.eval(), initial


def run(data_dir, out, seeds, arms, dev):
    with np.load(data_dir / 'cover.npz') as f:
        x, y = f['X'], f['y']
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open('w') as stream:
        for seed in seeds:
            tr, va, te = split_indices(y, SETTINGS['cover'][0], seed)
            train, val, test = prepare(x, (tr, va, va if dev else te))
            for arm in arms if seed % 2 else arms[::-1]:
                if seed not in included(seeds, arm):
                    continue
                wall, cpu = perf_counter(), process_time()
                net, initial = fit(train, y[tr], seed, arm)
                elapsed, cpu_s = perf_counter() - wall, process_time() - cpu
                row = dict(seed=seed, variant=arm, settings=config(arm, seed),
                           seconds=elapsed, cpu_s=cpu_s, initial=initial, layers=measure(net),
                           validation=evaluate(net, val, y[va]))
                if not dev:
                    row.update(evaluate(net, test, y[te]))
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print(seed, arm, round(elapsed, 2), flush=True)


def validate(row, arm, dev):
    test_keys = {'auc', 'acc', 'top1', 'task_auc'}
    if (row['settings'] != config(arm, row['seed'])
            or (dev and test_keys.intersection(row))
            or (not dev and not test_keys.issubset(row))):
        raise ValueError('Unexpected schedule or evaluation block')
    for record in ([row['validation']] if dev else [row['validation'], row]):
        if (len(record['task_auc']) != 7
                or not all(0 <= x <= 1 for x in (
                    *record['task_auc'], record['acc'], record['top1']))
                or not np.isclose(record['auc'], np.mean(record['task_auc']),
                                  atol=1e-12, rtol=0)):
            raise ValueError('Expected macro one-vs-rest AUC')
    for phase in ('initial', 'layers'):
        if len(row[phase]) != 3:
            raise ValueError('Expected three hidden layers')
        for layer, width in zip(row[phase], SETTINGS['cover'][2]):
            if (layer['net_count'] != 21 or not 0 < layer['unit_count'] <= 21 * width
                    or not 0 <= layer['neuron_zero'] <= layer['weight_zero'] <= 1
                    or not 0 <= layer['active_weight_zero'] <= 1
                    or not all(abs(layer[k]) <= 1 + 1e-12 for k in ('net_r', 'unit_r'))
                    or not np.isclose(layer['net_within'] + layer['net_between'],
                                      layer['net_r'], atol=1e-10, rtol=0)
                    or not np.isclose(layer['weight_zero'], layer['neuron_zero'] +
                                      (1-layer['neuron_zero']) * layer['active_weight_zero'],
                                      atol=1e-10, rtol=0)):
                raise ValueError('Inconsistent layer diagnostics')


def summarize(rows, seeds=SEEDS, arms=tuple(ARMS), dev=False):
    if len(rows) != sum(len(included(seeds, arm)) for arm in arms):
        raise ValueError('Unexpected number of COVER records')
    fixed, results = None, []
    for arm in arms:
        block = check([r for r in rows if r['variant'] == arm], included(seeds, arm))
        for r in block:
            validate(r, arm, dev)
            if arm != 'varied':
                if fixed is None:
                    fixed = r['initial']
                if r['initial'] != fixed:
                    raise ValueError('Inconsistent common initialization')
        item = dict(variant=arm, runs=len(block))
        for key in ['val_auc', 'seconds', 'cpu_s'] + ([] if dev else ['acc', 'auc', 'top1']):
            a = np.array([r['validation']['auc'] if key == 'val_auc' else r[key] for r in block])
            if not np.isfinite(a).all() or a.min() < 0:
                raise ValueError('Invalid score or duration')
            item[key], item[key + '_sd'] = a.mean(), a.std(ddof=1)
        passed = np.ones(len(block), dtype=bool)
        for key, direction in DIRECTIONS.items():
            for phase in ('initial', 'layers'):
                a = np.array([[layer[key] for layer in r[phase]] for r in block])
                for i, col in enumerate(a.T, 1):
                    item[f'{phase}_{key}_{i}'] = col.mean()
                    item[f'{phase}_{key}_{i}_sd'] = col.std(ddof=1)
            ok = (np.diff(a, axis=1) * direction > 0.).all(axis=1)
            item[key + '_strict'] = int(ok.sum())
            passed &= ok
        item['all_strict'] = int(passed.sum())
        results.append(item)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/v7'))
    parser.add_argument('--dev', action='store_true')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    name = 'v7_structure_dev' if args.dev else 'v7_structure'
    file = args.out / (name + '.jsonl')
    cohort = cases(args.dev)
    if not args.summary:
        run(args.data_dir, file, *cohort, args.dev)
    save(args.out / (name + '_summary.csv'), summarize(read(file), *cohort, args.dev))
