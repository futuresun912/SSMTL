"""Train-only evidence maps for the seven COVER tasks with an optional sampling control."""
from pathlib import Path
from time import perf_counter
import argparse
import json

import numpy as np
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from ssmtl.deep import Penalty, GroupAdam, SoftSharingMLP, scores
from .deep import split_indices
from .deep_structure import diagnostics
from . import v4_cover as previous

SEEDS = tuple(range(8101, 8111))
DEV = tuple(range(8301, 8307))
SCALES = ((14, 3, 3, 4, 8, 4000, 600, 1, 1),
          (8, 3, 3, 7, 10, 5000, 900, 1, 1),
          (6, 1, 2, 1, 3, 2500, 120, 1, 1))


def draw(y, seed, design):
    """Keep the natural holdouts. Only the secondary design changes training indices."""
    tr, va, te = split_indices(y, 2000, seed)
    if design == 'natural':
        return tr, va, te
    if design != 'sqrt':
        raise ValueError('Expected natural or sqrt')
    # Stratified sampling requires a pool with known class membership.
    p = np.sqrt(np.bincount(y[tr]))
    counts = np.rint(len(tr)*p/p.sum()).astype(int)
    counts[p.argmax()] += len(tr) - counts.sum()
    valid = np.ones(len(y), bool)
    valid[va] = valid[te] = False
    rng = np.random.default_rng(seed)
    rows = [rng.choice(np.flatnonzero((y == k) & valid), n, replace=False)
            for k, n in enumerate(counts)]
    return rng.permutation(np.concatenate(rows)), va, te


def local_probabilities(x, labels):
    """Leave-one-out inverse-power probabilities, followed by kernel ridge."""
    n = len(labels)
    y = np.eye(7)[labels]
    out = []
    for i, scale in enumerate(SCALES):
        d = previous.terrain_distances(x, n, scale)
        if i == 0:
            ridge = previous.ridge_features(d, y, radius=2100., diagonal=.07)
        np.fill_diagonal(d, np.inf)
        mass = (1+d/600.)**-6 @ y
        out.append(mass/mass.sum(1, keepdims=True))
    return out, ridge


def fit_forests(train, labels, seed, trees):
    """For each training response use only trees that did not draw its row."""
    for kind in (ExtraTreesClassifier, RandomForestClassifier):
        forest = kind(n_estimators=trees, max_features=.5, bootstrap=True,
                      random_state=seed, oob_score=True, n_jobs=1).fit(train, labels)
        train_prob = forest.oob_decision_function_
        if not np.allclose(train_prob.sum(1), 1.):
            raise ValueError('Incomplete out-of-bag predictions, increase tree count')
        yield forest


def forest_probabilities(train, labels, query, seed, trees):
    for forest in fit_forests(train, labels, seed, trees):
        yield np.vstack((forest.oob_decision_function_, forest.predict_proba(query)))


def evidence_channels(local, forests, ridge):
    # Rank across classes, probability and log evidence, with equal channels per task.
    channels = []
    for p in (*local, *forests, softmax(5*ridge, axis=1)):
        denom = p.sum(1, keepdims=True)
        other = denom-p
        channels.extend((p, np.sqrt(p), np.log(p+1e-5), np.log(other+1e-5),
                         p - p.max(1, keepdims=True), p/(p+.08), p**2))
    return np.stack(channels, axis=2)


def transform(parts, labels, seed, trees=128):
    """A shared channel order per binary task. No validation or test labels."""
    n = len(labels)
    if (n != len(parts[0]) or len(parts) < 2 or np.ndim(labels) != 1 or
            not np.array_equal(np.unique(labels), np.arange(7)) or
            np.bincount(labels).min() < 2):
        raise ValueError('Expected train plus queries and two or more rows per class')
    x = np.vstack(parts).astype(float)
    previous._validate(x)
    local, ridge = local_probabilities(x, labels)
    forests = list(forest_probabilities(x[:n], labels, x[n:], seed, trees))
    evidence = evidence_channels(local, forests, ridge)
    ref = evidence[:n]
    z = (evidence-ref.mean(0))/ref.std(0).clip(min=1e-5)
    raw = previous._raw(x)
    raw = StandardScaler().fit(raw[:n]).transform(raw)
    context = np.broadcast_to(raw[:, None], (len(x), 7, 12))
    features = np.concatenate((np.clip(z,-5.,5.), .35*context), axis=2)
    cuts = np.cumsum(list(map(len,parts)))[:-1]
    control = np.mean([*local,*forests],axis=0)
    return (np.split(features.transpose(1,0,2).astype(np.float32),cuts,axis=1),
            np.split(control,cuts))


def report(model, test, labels, weight, prior):
    """Use the same evaluation convention for each paired arm."""
    with torch.no_grad():
        logits = model(torch.as_tensor(test))
        z = normalized(logits, weight, prior).numpy()
        binary = labels[:, None] == np.arange(z.shape[1])
        layers = [diagnostics(w.double().numpy()) for w in list(model.weights)[:-1]]
        return dict(**scores(labels, z), raw=scores(labels, logits.numpy()),
                    pooled_auc=float(roc_auc_score(binary.ravel(), z.ravel())), layers=layers)


def normalized(logits, weight, prior):
    return (F.logsigmoid(logits-weight.log())+prior).log_softmax(1)+np.log(2.)


def previous_fit(x, y, seed):
    tr, va, te = draw(y, seed, 'natural')
    reg = previous.ARMS['full']
    start = perf_counter()
    (train, val, test), _ = previous.transform([x[tr],x[va],x[te]], y[tr])
    prepare = perf_counter()-start
    start = perf_counter()
    model, weight, log = previous.fit(train, y[tr], val, y[va], seed, reg)
    seconds = perf_counter()-start
    return dict(seed=seed, design='natural', method='v4', **vars(reg),
                counts=np.bincount(y[tr]).tolist(), feature_seconds=prepare,
                train_seconds=seconds, **log, **report(model, test, y[te], weight, 0.))


def generate(data_dir, out, arm, seeds=SEEDS, *, extra=False):
    with np.load(data_dir/'cover.npz') as source:
        x, y = source['X'], source['y']
    out.mkdir(parents=True, exist_ok=True)
    suffix = '_extra' if extra else ''
    with (out/f'v5_cover_{arm}{suffix}.jsonl').open('w') as f:
        for seed in seeds:
            rows = [previous_fit(x,y,seed)] if arm == 'v4' else experiment(x,y,seed,arm)
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(arm, seed, row['method'], round(row['train_seconds'],2), flush=True)


REG = Penalty(1e-4, 1e-4, 2.)


def fit(train, labels, seed, reg, *, validation=None, epochs=24):
    """First validation AUC maximum, or a fixed number of epochs for a fresh refit."""
    from copy import deepcopy
    from ssmtl.gengl_torch import add_task_grad_
    if epochs < 1:
        raise ValueError('Expected a positive epoch count')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = SoftSharingMLP(54, 7)
        rng = torch.Generator()
        rng.set_state(torch.get_rng_state())
    with torch.no_grad():
        for w in model.parameters():
            w[1:].copy_(w[:1].expand_as(w[1:]))
    opt = GroupAdam(model, reg, lr=.003)
    train = torch.as_tensor(train)
    target = F.one_hot(torch.as_tensor(labels).long(), 7).float()
    counts = target.sum(0)
    weight = ((len(labels)-counts)/counts).sqrt()
    best, history = -np.inf, []
    for epoch in range(1, epochs+1):
        for ix in torch.randperm(len(labels), generator=rng).split(128):
            model.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(train[:, ix]), target[ix],
                                                       pos_weight=weight)
            loss.backward()
            add_task_grad_(model.weights, reg.gamma1, reg.phi)
            opt.step()
        if validation is None or (epoch % 4 and epoch < epochs):
            continue
        with torch.no_grad():
            x, y = validation
            met = scores(y, normalized(model(torch.as_tensor(x)), weight, 0.).numpy())
        history.append(dict(epoch=epoch, acc=met['acc'], auc=met['auc']))
        if met['auc'] > best:
            best, best_epoch = met['auc'], epoch
            state = deepcopy(model.state_dict())
        elif epoch-best_epoch >= 12:
            break
    model.eval()
    if validation is None:
        return model, weight, dict(epochs=epochs)
    model.load_state_dict(state)
    return model, weight, dict(history=history, best_epoch=best_epoch, val_auc=best, epochs=epoch)


def prior_shift(counts, source):
    """Estimated log prior ratio for the secondary stratified training design."""
    a, b = np.asarray(counts), np.asarray(source)
    if a.shape != (7,) or b.shape != a.shape or np.any(a <= 0) or np.any(b <= 0):
        raise ValueError('All classes must be represented')
    return torch.as_tensor(np.log((a/a.sum())/(b/b.sum())), dtype=torch.float32)


def experiment(x, y, seed, design):
    tr, va, te = draw(y, seed, design)
    start = perf_counter()
    (train, val, test), (_, _, reference) = transform([x[tr],x[va],x[te]], y[tr], seed)
    prepare = perf_counter()-start
    counts = np.bincount(y[tr])
    target = np.bincount(y[va])
    prior = prior_shift(target, counts) if design == 'sqrt' else torch.zeros(7)
    base = softmax(np.log(reference)+prior.numpy(), axis=1)
    for name, reg in [('full',REG), ('none',Penalty(0.,0.))]:
        start = perf_counter()
        model, weight, log = fit(train,y[tr],seed,reg,validation=(val,y[va]))
        seconds = perf_counter()-start
        if name == 'full':
            duration = log['best_epoch']
        yield dict(seed=seed, design=design, method=name, **vars(reg),
                   counts=counts.tolist(), validation_counts=target.tolist(),
                   feature_seconds=prepare, train_seconds=seconds, **log,
                   control=scores(y[te], np.log(2*base)), prior=prior.tolist(),
                   **report(model, test, y[te], weight, prior))

    # Separate protocol using the same total sample budget. Relearn every
    # representation from scratch using the first-stage epoch choice.
    merged = np.concatenate((tr, va))
    start = perf_counter()
    (train, test), _ = transform([x[merged], x[te]], y[merged], seed)
    prepare = perf_counter()-start
    start = perf_counter()
    model, weight, log = fit(train, y[merged], seed, REG, epochs=duration)
    seconds = perf_counter()-start
    counts = np.bincount(y[merged])
    prior = prior_shift(target, counts) if design == 'sqrt' else torch.zeros(7)
    yield dict(seed=seed, design=design, method='refit', **vars(REG),
               counts=counts.tolist(), validation_counts=target.tolist(),
               feature_seconds=prepare, train_seconds=seconds, **log,
               prior=prior.tolist(), **report(model,test,y[te],weight,prior))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    p.add_argument('--arms', nargs='+', choices=('v4','natural','sqrt'),
                   default=['v4','natural','sqrt'])
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    p.add_argument('--replication', action='store_true', help='Extra sqrt cohort, 8111–8120')
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.replication:
        generate(args.data_dir,args.out,'sqrt',range(8111,8121),extra=True)
    else:
        for arm in args.arms:
            generate(args.data_dir, args.out, arm, args.seeds)
