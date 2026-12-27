"""Evaluate accuracy and depth trends together on a single COVER classifier."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ssmtl.depth import DepthAdam, LayerPenalty
from .deep_structure import diagnostics
from .v2_summary import read, save, check, values
from .v4_structure_summary import DIRECTIONS
from .v5_cover import draw, transform, report, prior_shift
from .v5_structure import RATES, initialize

DEV = tuple(range(8701, 8705))
TEST = tuple(range(8801, 8821))
PAIRED = tuple(range(8101, 8121))
EPOCHS = 16
PENALTIES = tuple(LayerPenalty(*(c*1.e-6 for c in row)) for row in (
    (.5, 2, 5, 50, 1000), (.75, 12, 52, 9, 205), (40, 36, 190, 1.25, 0),
    (.0625, 16, 160, .625, 0)))
ARMS = {'joint': PENALTIES, 'four': tuple(replace(p, direction=0.) for p in PENALTIES)}


def prepare(x, y, seed, development):
    tr, va, te = draw(y, seed, 'sqrt')
    ix, query = (tr, va) if development else (np.concatenate([tr, va]), te)
    (a, b), _ = transform([x[ix], x[query]], y[ix], seed)
    return a, b, y[ix], y[query], np.bincount(y[va])


def fit(train, labels, seed, penalties, *, epochs=EPOCHS):
    x = torch.as_tensor(train)
    y = F.one_hot(torch.as_tensor(labels).long(), 7).float()
    weight = ((len(y)-y.sum(0))/y.sum(0)).sqrt()
    if not torch.isfinite(weight).all() or epochs < 1:
        raise ValueError('Need a nonempty training set for each class and positive epochs')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = initialize()
        with torch.no_grad():
            head = model.weights[-1]
            head[1:].copy_(head[:1].clone().expand_as(head[1:]))
            initial = [diagnostics(w.double().numpy()) for w in list(model.weights)[:-1]]
        opt = DepthAdam(model, penalties, RATES)
        # Keep five updates per epoch when moving from 1,200 to 1,600 rows.
        batch = 256 if len(y) <= 1200 else 320
        for _ in range(epochs):
            for idx in torch.randperm(len(y)).split(batch):
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(model(x[:,idx]), y[idx], pos_weight=weight).backward()
                opt.step()
    return model.eval(), weight, initial


def compare(seed, data, development):
    train, query, labels, held, counts = data
    prior = prior_shift(counts, np.bincount(labels))
    for name, penalties in ARMS.items():
        model, w, initial = fit(train, labels, seed, penalties)
        scores = report(model, query, held, w, prior)
        yield dict(seed=seed, variant=name, split='validation' if development else 'test',
                   n_fit=len(labels), n_eval=len(held), epochs=EPOCHS,
                   counts=np.bincount(labels).tolist(), validation_counts=counts.tolist(),
                   penalties=[asdict(p) for p in penalties], initial=initial, **scores)


def measure(rows, paired=False):
    result = []
    cohorts = [('test', PAIRED, 1600)] if paired else [('validation', DEV, 1200), ('test', TEST, 1600)]
    for split, seeds, n in cohorts:
        initial = None
        for name, penalties in ARMS.items():
            r = check([x for x in rows if x['split']==split and x['variant']==name], seeds)
            if initial is None:
                initial = [x['initial'] for x in r]
            for i,x in enumerate(r):
                expected = np.array([344,397,141,37,74,99,108])
                if split == 'test':
                    expected += x['validation_counts']
                if (x['n_fit'] != n or x['n_eval'] != 400 or x['epochs'] != EPOCHS
                        or not np.array_equal(x['counts'], expected) or x['initial'] != initial[i]
                        or x['penalties'] != [asdict(p) for p in penalties]
                        or len(x['task_auc']) != 7
                        or not np.isclose(np.mean(x['task_auc']), x['auc'], rtol=0, atol=1e-12)):
                    raise ValueError('Unexpected joint model, initialization or metric')
            out = dict(split=split, variant=name, runs=len(r))
            hits = (values(r, 'acc') >= .8904) & (values(r, 'auc') >= .9566)
            for key in ('acc','auc','top1'):
                v = values(r, key)
                out[key], out[key+'_sd'] = v.mean(), v.std(ddof=1)
            tests = []
            for key, direction in DIRECTIONS.items():
                for phase in ('initial','layers'):
                    a = np.asarray([[l[key] for l in x[phase]] for x in r], dtype=float)
                    if a.shape != (len(seeds),3) or not np.isfinite(a).all():
                        raise ValueError('Expected three finite observations per fit')
                    for j,u in enumerate(a.mean(axis=0),1):
                        out[f'{phase}_{key}_{j}'] = u
                ok = (np.diff(a,axis=1)*direction>0).all(axis=1)
                tests.append(ok)
                out[key+'_strict'] = int(ok.sum())
            all_four = np.all(tests,axis=0)
            out.update(all_strict=int(all_four.sum()), prediction_hits=int(hits.sum()),
                       simultaneous=int((all_four & hits).sum()))
            result.append(out)
    if sum(row['runs'] for row in result) != len(rows):
        raise ValueError('Unexpected joint measurements')
    return result


def run(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(folder/'cover.npz') as f:
        x, y = f['X'], f['y']
    for seeds, dev, file in [(DEV,True,'v5_joint'),(TEST,False,'v5_joint'),
                             (PAIRED,False,'v5_joint_paired')]:
        with (out/(file+'.jsonl')).open('a' if seeds == TEST else 'w') as stream:
            for seed in seeds:
                for row in compare(seed, prepare(x,y,seed,dev), dev):
                    print(json.dumps(row, allow_nan=False),file=stream,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v5'))
    parser.add_argument('--summary',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.summary:
        run(args.data_dir,args.out)
    for file, paired in [('v5_joint',False),('v5_joint_paired',True)]:
        save(args.out/(file+'_summary.csv'),measure(read(args.out/(file+'.jsonl')), paired))
