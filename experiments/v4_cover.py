"""Task-aligned terrain features for natural-prevalence COVER. See V4_COVER.md."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from ssmtl.deep import GroupAdam, Penalty, SoftSharingMLP, scores
from .deep import split_indices
from .deep_structure import diagnostics

# Elevation, horizontal/vertical hydrology, shades, slope, wilderness, soil,
# road distance, fire distance. Shared by every class and all repetitions.
SCALES = ((10, 2, 3, 3, 10, 1500, 400, 1, 1),
          (6, 1, 2, 1, 3, 1600, 100, 1, 1),
          (17, 2, 3, 4, 10, 1800, 560, 1, 1),
          (13, 1, 2, 5, 18, 1700, 500, .3, .3))
BANDS = ((120, 160, 55, 900, 35, 1600), (70, 500, 90, 2800, 65, 3600),
         (80, 200, 40, 750, 70, 800))
SEEDS = tuple(range(6101, 6111))


def _terrain(x, scale):
    e, h, v, sun, slope, area, soil, road, fire = scale
    z = x[:, [0, 3, 4, 5, 9, 6, 7, 8, 2]] * [e, h, v, road, fire, sun, sun, sun, slope]
    return z, x[:, 10:14].argmax(1), x[:, 14:].argmax(1)


def _distance(points, refs, scale):
    d = cdist(points[0], refs[0], 'sqeuclidean')
    for idx, other, factor in zip(points[1:], refs[1:], scale[5:7]):
        d += (2*factor**2) * (idx[:, None] != other[None, :])
    return np.sqrt(d, out=d)


def terrain_distances(x, n, scale):
    """Distances to the first n training rows, with two one-hot shortcuts."""
    points = _terrain(x, scale)
    return _distance(points, tuple(a[:n] for a in points), scale)


def _fit_ridge(d, y, radius=1700., diagonal=.09):
    n = len(y)
    gram = np.exp(-d/radius)
    np.fill_diagonal(gram, 1.+diagonal)
    inv = solve(gram[:n], np.eye(n), assume_a='pos')
    coefficients = inv @ y
    query = gram[n:] @ coefficients
    # Weight of each example's own label is *literally* zero.
    inv /= -inv.diagonal()[:, None]
    np.fill_diagonal(inv, 0.)
    return np.vstack((inv @ y, query)), coefficients


def ridge_features(d, y, radius=1700., diagonal=.09):
    """Exact kernel ridge leave-one-out responses and out-of-sample predictions."""
    return _fit_ridge(d, y, radius, diagonal)[0]


def _validate(x):
    if (x.ndim != 2 or x.shape[1] != 54 or not len(x) or not np.isfinite(x).all() or
            not np.isin(x[:, 10:], (0, 1)).all() or not (x[:, 10:14].sum(1) == 1).all() or
            not (x[:, 14:].sum(1) == 1).all()):
        raise ValueError('Expected finite COVER data with one wilderness and soil code per row')


def _raw(x):
    angle = np.deg2rad(x[:, 1])
    return np.column_stack((x[:, [0, 2, 3, 4, 5, 9]], np.sin(angle), np.cos(angle), x[:, 10:14]))


class TerrainMap:
    """Fit one training-only map and reuse it across future COVER queries.

    fit_transform returns the leave-one-out training views and KDE probabilities.
    transform treats every row as a new query, even if a row duplicates a reference.
    Only training projections, ridge coefficients, counts and scales are cached.
    """

    def __init__(self, physical=.4):
        self.physical = physical

    def _evidence(self, x, labels=None):
        _validate(x)
        fitting = labels is not None
        if fitting:
            labels = np.asarray(labels)
            if (labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) or
                    not np.array_equal(np.unique(labels), np.arange(7)) or
                    np.bincount(labels).min() < 2 or len(labels) > len(x)):
                raise ValueError('Need at least two training cases per class, labelled 0 through 6')
            self.labels = labels.copy()
            self.targets = np.eye(7)[labels]
            self.refs, self.coef, self.gaussians, self.counts = [], [], [], []
        y = self.targets
        n = len(y)
        channels, kernels = [], []
        for j, scale in enumerate(SCALES):
            points = _terrain(x, scale)
            if fitting:
                self.refs.append(tuple(a[:n].copy() for a in points))
            distance = _distance(points, self.refs[j], scale)
            if j < 2:
                if fitting:
                    pred, coeff = _fit_ridge(distance, y)
                    self.coef.append(coeff)
                else:
                    pred = np.exp(-distance/1700.) @ self.coef[j]
                channels.extend((pred, np.arcsinh(10*pred), softmax(4*pred, axis=1)))
            if fitting:
                np.fill_diagonal(distance, np.inf)
            nearest = np.column_stack([distance[:, self.labels == k].min(1) for k in range(7)])
            mass = ((1.+distance/260.)**-4) @ y
            prob = mass / mass.sum(1, keepdims=True)
            channels.extend((np.log1p(nearest), np.log(mass), prob, np.log(prob), np.sqrt(prob)))
            kernels.append(prob)
        for j, (e, h, v, road, sun, fire) in enumerate(BANDS):
            z = x[:, [0, 3, 4, 5, 6, 7, 8, 9]] / [e, h, v, road, sun, sun, sun, fire]
            if fitting:
                self.gaussians.append(z[:n].copy())
            kern = np.exp(-.5*cdist(z, self.gaussians[j], 'sqeuclidean'))
            if fitting:
                np.fill_diagonal(kern, 0.)
            mass = kern @ y
            prob = mass / mass.sum(1, keepdims=True).clip(min=1e-100)
            channels.extend((np.log(mass+1e-15), np.log(prob+1e-15), np.sqrt(prob), prob))
        for j, dummy in enumerate((x[:, 10:14], x[:, 14:])):
            if fitting:
                self.counts.append(dummy[:n].T @ y)
            mass = dummy @ self.counts[j]
            if fitting:
                mass[:n] -= y
            prob = (mass+.3)/(mass.sum(1, keepdims=True)+.3*7)
            channels.extend((np.log(prob), np.sqrt(prob)))
        return np.stack(channels, axis=-1), np.mean(kernels, axis=0)

    def _views(self, x, labels=None):
        features, kde = self._evidence(x, labels)
        raw = _raw(x)
        if labels is not None:
            moments = features[:len(labels)]
            self.mean = moments.mean(0)
            self.std = moments.std(0).clip(min=1e-5)
            self.scaler = StandardScaler().fit(raw[:len(labels)])
        z = (features-self.mean)/self.std
        context = self.physical*np.broadcast_to(self.scaler.transform(raw)[:, None, :],
                                                 (len(x), 7, 12))
        full = np.concatenate((z.clip(-5., 5.), context), axis=2)
        return full.transpose(1, 0, 2).astype(np.float32), kde

    def fit_transform(self, train, labels):
        if len(train) != len(labels):
            raise ValueError('Training rows and labels must have the same length')
        return self._views(np.asarray(train, float), labels)

    def transform(self, query, chunk_size=256):
        """Each chunk has O(chunk_size × reference count) temporary storage."""
        if not hasattr(self, 'scaler'):
            raise RuntimeError('Call fit_transform first')
        if not isinstance(chunk_size, int) or chunk_size < 1 or len(query) == 0:
            raise ValueError('Use a positive chunk size and a nonempty query')
        chunks = [self._views(np.asarray(query[i:i+chunk_size], float))
                  for i in range(0, len(query), chunk_size)]
        features, kde = zip(*chunks)
        return np.concatenate(features, axis=1), np.concatenate(kde)


def terrain_features(x, labels):
    """Unscaled features. Training rows come first and exclude their own labels."""
    return TerrainMap()._evidence(np.asarray(x, float), labels)


def transform(parts, labels, physical=.4):
    """Use shared evidence channels within each task-specific 54-dimensional view."""
    if len(parts[0]) != len(labels):
        raise ValueError('Training rows and labels must have the same length')
    full, kde = TerrainMap(physical)._views(np.vstack(parts).astype(float), labels)
    cuts = np.cumsum([len(part) for part in parts])[:-1]
    return np.split(full, cuts, axis=1), np.split(kde, cuts)


def normalized(z, weight):
    return F.logsigmoid(z-weight.log()).log_softmax(1)+np.log(2.)


def fit(train, labels, val, val_labels, seed, reg, *, epochs=40, shared=True):
    """All tasks use separate trainable weights. Shared initialization is optional."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = SoftSharingMLP(54, 7)
        rng = torch.Generator()
        rng.set_state(torch.get_rng_state())
    if shared:
        with torch.no_grad():
            for w in model.parameters():
                w[1:].copy_(w[:1].expand_as(w[1:]))
    opt = GroupAdam(model, reg, lr=.003)
    task = Penalty(reg.gamma1, 0., reg.phi)
    train, val = torch.as_tensor(train), torch.as_tensor(val)
    target = F.one_hot(torch.as_tensor(labels).long(), 7).float()
    counts = target.sum(0)
    weight = ((len(labels)-counts)/counts).sqrt()
    best, history = -np.inf, []
    for epoch in range(1, epochs+1):
        for ix in torch.randperm(len(labels), generator=rng).split(128):
            model.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(train[:, ix]), target[ix],
                                                       pos_weight=weight)
            (loss+model.penalty(task)).backward()
            opt.step()
        if epoch % 4 and epoch < epochs:
            continue
        with torch.no_grad():
            met = scores(val_labels, normalized(model(val), weight).numpy())
        history.append(dict(epoch=epoch, acc=met['acc'], auc=met['auc']))
        if met['auc'] > best:
            best, best_epoch = met['auc'], epoch
            state = copy.deepcopy(model.state_dict())
        elif epoch-best_epoch >= 12:
            break
    model.load_state_dict(state)
    return model.eval(), weight, dict(history=history, best_epoch=best_epoch, val_auc=best)


def trial(x, y, seed, arms):
    """Every arm sees the same draw. Test labels are used only after selection."""
    from .v2_cover import evaluate as previous

    tr, va, te = split_indices(y, 2000, seed)
    start = perf_counter()
    (train, val, test), (_, _, density) = transform([x[tr], x[va], x[te]], y[tr])
    feature_seconds = perf_counter()-start
    common = dict(seed=seed, dataset='cover', n_train=len(tr), n_val=len(va), n_test=len(te),
                  counts=np.bincount(y[tr]).tolist(), feature_seconds=feature_seconds)
    for name, reg in arms.items():
        start = perf_counter()
        model, weight, log = fit(train, y[tr], val, y[va], seed, reg)
        train_seconds = perf_counter()-start
        with torch.no_grad():
            logits = model(torch.as_tensor(test))
            predictions = scores(y[te], normalized(logits, weight).numpy())
            raw = scores(y[te], logits.numpy())
            layers = [diagnostics(w.double().numpy()) for w in list(model.weights)[:-1]]
        yield dict(**common, variant=name, **vars(reg), train_seconds=train_seconds, **log,
                   layers=layers, raw_auc=raw['auc'], raw_acc=raw['acc'], **predictions)

    # The KDE features provide a direct, parameter-free predictive control.
    yield dict(**common, variant='density', **scores(y[te], np.log(2*density)))
    old = previous(x, y, seed, 'paired')
    if old['counts'] != common['counts']:
        raise ValueError('Unpaired class counts')
    yield dict(variant='v2', **{key: old[key] for key in (
        'seed', 'dataset', 'n_train', 'n_val', 'n_test', 'counts', 'acc', 'auc',
        'top1', 'task_auc', 'layers', 'total_fit_seconds', 'val_auc', 'epoch', 'strength')})


# Chosen on development seeds 7101–7105. No test-dependent arm selection.
ARMS = dict(full=Penalty(1e-4, 1e-4), feature=Penalty(0., 1e-4),
            task=Penalty(1e-4, 0.), none=Penalty(0., 0.))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/v4'))
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.data_dir/'cover.npz') as source:
        x, y = source['X'], source['y']
    with (args.out/'v4_cover.jsonl').open('w') as out:
        for seed in args.seeds:
            for record in trial(x, y, seed, ARMS):
                print(json.dumps(record, allow_nan=False), file=out, flush=True)
                print(seed, record['variant'], flush=True)
