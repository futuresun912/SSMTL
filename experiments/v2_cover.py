"""COVER trained with leave-one-out terrain prototypes. See V2_COVER.md."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from ssmtl.deep import SoftSharingMLP, Penalty, GroupAdam, scores
from .deep import split_indices
from .deep_structure import diagnostics


def terrain(x, scale):
    """Project terrain into a scaled metric. Aspect is circular and replaced by shades."""
    e, h, v, sun, slope, area, soil = scale
    return np.column_stack((e*x[:, 0], h*x[:, 3], v*x[:, 4], x[:, 5], x[:, 9],
                            sun*x[:, 6:9], slope*x[:, 2], area*x[:, 10:14], soil*x[:, 14:]))


SCALES = ((10., 2., 3., 3., 10., 1000., 400.), (5., 1., 2., 1., 2., 1600., 100.))


def nearest(maps, y):
    """Distances to classwise prototypes. In-sample references drop their own row."""
    n = len(y)
    ref = maps[0]
    if len(ref) != n or np.any(np.bincount(y, minlength=7) < 2):
        raise ValueError('Need at least two training examples per class')
    out = [np.empty((len(a), 7)) for a in maps]
    for k in range(7):
        loc = np.flatnonzero(y == k)
        tree = cKDTree(ref[loc])
        for idx, a in enumerate(maps):
            if idx == 0:
                d, ix = tree.query(a, k=2)
                out[idx][:, k] = np.where(loc[ix[:, 0]] == np.arange(n), d[:, 1], d[:, 0])
            else:
                out[idx][:, k] = tree.query(a)[0]
    return out


def transform(parts, y):
    arrays = [np.asarray(x, dtype=np.float64) for x in parts]
    features = [[] for _ in arrays]
    for scale in SCALES:
        projected = [terrain(x, scale) for x in arrays]
        for opts, d in zip(features, nearest(projected, y)):
            z = np.log1p(d)
            opts.extend((z, z-z.min(axis=1, keepdims=True), softmax(-4*z, axis=1)))
    for x, opts in zip(arrays, features):
        angle = np.deg2rad(x[:, 1])
        opts.append(np.column_stack((x[:, [0, 2, 3, 4, 5, 9]], np.sin(angle),
                                     np.cos(angle), x[:, 10:14])))
    views = [np.column_stack(o) for o in features]
    scaler = StandardScaler().fit(views[0])
    views = [scaler.transform(o).clip(-4., 4.).astype(np.float32) for o in views]
    for x in views:
        x[:, -12:] *= .4
    return views


def calibrate(z, w, prior):
    return (F.logsigmoid(z - w.log()) + prior).log_softmax(1) + np.log(2.)


def fit(train, val, y, v, seed, epochs=60, batch=128, power=.5,
        lr=.003, gamma1=1e-6, gamma2=1e-5, balanced=False):
    torch.manual_seed(seed)
    reg = Penalty(gamma1, gamma2, 2.)
    model = SoftSharingMLP(train.shape[1], 7)
    opt = GroupAdam(model, reg, lr=lr)
    grad_penalty = Penalty(gamma1, 0., 2.)
    train, val = torch.as_tensor(train), torch.as_tensor(val)
    target = F.one_hot(torch.as_tensor(y), 7).float()
    counts = target.sum(0)
    weight = ((len(y)-counts)/counts)**power
    prior = torch.zeros_like(counts)
    if balanced:
        # Validation-fitted prior shift only in the balanced training sensitivity.
        prior = (torch.as_tensor(np.bincount(v), dtype=torch.float32) / counts).log()
    best, best_epoch = -np.inf, 0
    for epoch in range(1, epochs+1):
        for ix in torch.randperm(len(train)).split(batch):
            model.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(train[ix]), target[ix], pos_weight=weight)
            (loss+model.penalty(grad_penalty)).backward()
            opt.step()
        if epoch % 4 != 0 and epoch != epochs:
            continue
        with torch.no_grad():
            summary = scores(v, calibrate(model(val), weight, prior).numpy())
        quality = summary['auc']+.25*summary['acc']
        if quality > best:
            best, best_epoch = quality, epoch
            state = copy.deepcopy(model.state_dict())
            best_val = summary
        elif epoch - best_epoch >= 16:
            break
    model.load_state_dict(state)
    return model, weight, prior, dict(epoch=best_epoch, ran=epoch, val_auc=best_val['auc'],
                               val_acc=best_val['acc'])


def indices(y, seed, design):
    """Change training indices only. All designs share the same validation and test rows."""
    tr, va, te = split_indices(y, 2000, seed)
    rng = np.random.default_rng(seed)
    if design == 'extra':
        other = np.setdiff1d(np.arange(len(y)), np.r_[tr, va, te])
        tr = np.r_[tr, rng.choice(other, 4800, replace=False)]
    elif design == 'balanced':
        eligible = np.ones(len(y), dtype=bool)
        eligible[np.r_[va, te]] = False
        # Three classes get the remainder of 1200 / 7 in fixed index order.
        tr = np.concatenate([rng.choice(np.flatnonzero(eligible & (y == k)), n, replace=False)
                             for k, n in enumerate([172, 172, 172, 171, 171, 171, 171])])
        tr = rng.permutation(tr)
    elif design != 'paired':
        raise ValueError('Unknown training design')
    return tr, va, te


def layer_stats(model):
    return [diagnostics(w.detach().double().numpy()) for w in list(model.weights)[:-1]]


@torch.no_grad()
def project(model, strength):
    """Apply the support of the hidden sparse-group proximal map, retaining kept values."""
    candidate = copy.deepcopy(model)
    for layer, w in enumerate(list(candidate.weights)[:-1], 1):
        s = 2.**layer
        soft = (w.abs() - strength/s).clamp_min(0.)
        live = soft.norm(dim=2, keepdim=True) > strength*s
        w.mul_((soft > 0.) & live)
    return candidate


@torch.no_grad()
def choose_support(model, weight, prior, val, y):
    """Largest hidden zero count with both val scores within .001 of the trained checkpoint."""
    x = torch.as_tensor(val)
    base = scores(y, calibrate(model(x), weight, prior).numpy())
    winner, strength, best = model, 0., base
    for t in (.00625, .0125, .01875, .025, .03125, .0375, .04375, .05, .05625, .0625, .075):
        candidate = project(model, t)
        quality = scores(y, calibrate(candidate(x), weight, prior).numpy())
        if quality["auc"] >= base["auc"] - .001 and quality["acc"] >= base["acc"] - .001:
            winner, strength, best = candidate, t, quality
    return winner, dict(strength=strength, sparse_val_auc=best['auc'], sparse_val_acc=best['acc'])


def evaluate(x, y, seed, design):
    start = perf_counter()
    tr, va, te = indices(y, seed, design)
    train, val, test = transform([x[i] for i in (tr, va, te)], y[tr])
    transform_time = perf_counter() - start
    batch = 128 if len(tr) == 1200 else 512
    model, weight, prior, log = fit(train, val, y[tr], y[va], seed, batch=batch,
                                    balanced=design == 'balanced')
    winner, support = choose_support(model, weight, prior, val, y[va])
    elapsed = perf_counter() - start
    with torch.no_grad():
        tv = torch.as_tensor(test)
        raw = winner(tv)
        result = scores(y[te], calibrate(raw, weight, prior).numpy())
        raw_scores = scores(y[te], raw.numpy())
        original = scores(y[te], calibrate(model(tv), weight, prior).numpy())
    return dict(dataset='cover', seed=seed, design=design,
                series='previous' if seed<3000 else 'fresh',
                n_train=len(tr), n_val=len(va), n_test=len(te),
                counts=np.bincount(y[tr]).tolist(), batch=batch, **log, **support, **result,
                raw_auc=raw_scores['auc'], raw_acc=raw_scores['acc'],
                preprojection_auc=original['auc'], preprojection_acc=original['acc'],
                transform_seconds=transform_time, total_fit_seconds=elapsed,
                layers=layer_stats(winner), before_layers=layer_stats(model))


DESIGNS = ('paired', 'balanced', 'extra')
SEEDS = [*range(2023, 2033), *range(3101, 3111)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results'))
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--design', choices=DESIGNS, nargs='+', default=DESIGNS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with np.load(args.data_dir / "cover.npz") as data:
        x, y = data['X'], data['y']
    for design in args.design:
        with (args.out / f'v2_cover_{design}.jsonl').open('w') as out:
            for seed in SEEDS:
                row = evaluate(x, y, seed, design)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(design, seed, row['val_auc'], row['total_fit_seconds'], flush=True)


if __name__ == '__main__':
    main()
