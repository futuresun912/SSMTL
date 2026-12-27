"""Fixed-start COVER depth study using original inputs. See V6_RAW.md."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from ssmtl.deep import scores
from ssmtl.depth import DepthAdam, LayerPenalty
from .v2_summary import read, save, check
from .v4_structure import measure, prepare
from .v4_structure_summary import DIRECTIONS
from . import v5_structure as base

DEV = tuple(range(9401, 9407))
SEEDS = tuple(range(9001, 9021))
START = 42
CONTROLS = SEEDS[:5]
EPOCHS = 32
DECAY = 26
COEFFICIENTS = ((.5, 2, 5, 42, 1150), (.75, 9, 8, 10.5, 220),
                (20, 40, 150, .625, 0), (.0625, 16, 160, .625, 0))
FULL = tuple(LayerPenalty(*(c*1e-6 for c in row)) for row in COEFFICIENTS)
ARMS = {'full': FULL, 'four': tuple(replace(p, direction=0.) for p in FULL),
        'varied': FULL, 'v5': tuple(base.ARMS['full'])}


def cases(dev):
    return (DEV, ('full',)) if dev else (SEEDS, tuple(ARMS))


def included(seeds, arm):
    if arm in ('four', 'varied'):
        return tuple(s for s in seeds if s in CONTROLS)
    return tuple(seeds)


def config(arm, seed):
    return dict(start=START if arm in ('full','four') else seed,
                epochs=base.EPOCHS if arm == 'v5' else EPOCHS,
                decay=32 if arm == 'v5' else DECAY, batch=base.BATCH,
                rates=list(base.RATES), penalties=[asdict(p) for p in ARMS[arm]])


def fit(train, y, seed, arm):
    """Initialize independently of the order of training samples."""
    if arm == 'v5':
        return base.fit(train, y, seed, ARMS[arm])
    settings = config(arm, seed)
    x = torch.as_tensor(train, dtype=torch.float32)
    labels = F.one_hot(torch.as_tensor(y).long(), 7).float()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(settings['start'])
        net = base.initialize()
        initial = measure(net)
        opt = DepthAdam(net, ARMS[arm], base.RATES)
        order = torch.Generator().manual_seed(seed)
        for epoch in range(1, EPOCHS + 1):
            if epoch == DECAY:
                for group in opt.param_groups:
                    group['lr'] *= .5
            for ix in torch.randperm(len(x), generator=order).split(base.BATCH):
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(net(x[ix]), labels[ix])
                loss.backward()
                opt.step()
        return net.eval(), initial


@torch.no_grad()
def evaluate(net, x, y):
    return scores(y, net(torch.as_tensor(x)).numpy())


def run(data_dir, out, seeds, arms, dev):
    with np.load(data_dir/'cover.npz') as f:
        x, y = f['X'], f['y']
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open('w') as stream:
        for seed in seeds:
            tr, va, te = base.split_indices(y, 2000, seed)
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


def summarize(rows, seeds=SEEDS, arms=tuple(ARMS), dev=False):
    if len(rows) != sum(len(included(seeds, arm)) for arm in arms):
        raise ValueError('Unexpected number of raw COVER records')
    blocks, results = {}, []
    for arm in arms:
        block = check([r for r in rows if r['variant'] == arm], included(seeds, arm))
        blocks[arm] = block
        for r in block:
            test_keys = {'auc', 'acc', 'top1', 'task_auc'}
            if (r['settings'] != config(arm, r['seed'])
                    or (dev and test_keys.intersection(r))
                    or (not dev and not test_keys.issubset(r))):
                raise ValueError('Unexpected schedule or evaluation block')
            for score in ([r['validation']] if dev else [r['validation'], r]):
                if (len(score['task_auc']) != 7
                        or not all(0 <= value <= 1 for value in (
                            *score['task_auc'], score['acc'], score['top1']))
                        or not np.isclose(score['auc'], np.mean(score['task_auc']),
                                          atol=1e-12, rtol=0)):
                    raise ValueError('Expected macro one-vs-rest AUC')
            for layer in r['layers']:
                if (layer['net_count'] != 21 or layer['unit_count'] <= 0 or
                        not 0 <= layer['neuron_zero'] <= layer['weight_zero'] <= 1 or
                        not np.isclose(layer['net_between']+layer['net_within'],layer['net_r'])
                        or not np.isclose(layer['weight_zero'],layer['neuron_zero']+
                                          (1-layer['neuron_zero'])*layer['active_weight_zero'])):
                    raise ValueError('Inconsistent layer diagnostics')
        item = dict(variant=arm, runs=len(block))
        for key in ['val_auc', 'seconds', 'cpu_s'] + ([] if dev else ['acc', 'auc', 'top1']):
            a = np.array([r['validation']['auc'] if key == 'val_auc' else r[key] for r in block])
            item[key], item[key+'_sd'] = a.mean(), a.std(ddof=1)
        checks = []
        for key, direction in DIRECTIONS.items():
            for phase in ('initial','layers'):
                a = np.array([[l[key] for l in r[phase]] for r in block], dtype=float)
                if a.shape != (len(block),3) or not np.isfinite(a).all():
                    raise ValueError('Need three finite measurements per fit')
                for i, col in enumerate(a.T, 1):
                    item[f'{phase}_{key}_{i}'] = col.mean()
                    item[f'{phase}_{key}_{i}_sd'] = col.std(ddof=1)
            ok = (np.diff(a,axis=1)*direction>0.).all(axis=1)
            item[key+'_strict'] = int(ok.sum())
            checks.append(ok)
        item['all_strict'] = int(np.all(checks,axis=0).sum())
        results.append(item)
    if 'full' in blocks:
        init = blocks['full'][0]['initial']
        if any(r['initial'] != init for key in ['full','four'] for r in blocks.get(key,[])):
            raise ValueError('Inconsistent common initialization')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/v6'))
    parser.add_argument('--dev', action='store_true')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    name = 'v6_raw_dev' if args.dev else 'v6_raw'
    file = args.out/(name+'.jsonl')
    cohort = cases(args.dev)
    if not args.summary:
        run(args.data_dir, file, *cohort, args.dev)
    save(args.out/(name+'_summary.csv'), summarize(read(file), *cohort, args.dev))
