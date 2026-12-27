"""Train SSMTLt and choose an exact sparse support using held-out validation only."""
import argparse
from pathlib import Path
from time import perf_counter
import json
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from .deep import SETTINGS, fit, preprocess, split_indices
from .deep_extended import mnist_views
from .deep_structure import diagnostics
from .v2_deep_compact import compact_info
from ssmtl.deep import Penalty, scores


def calibrate_mnist(raw):
    return F.logsigmoid(raw).log_softmax(1) + np.log(2.)


def prepare(dataset, x, y, seed, device='cpu'):
    ix = split_indices(y, SETTINGS[dataset][0], seed)
    if dataset == 'mnist':
        views, augment = mnist_views([x[i] for i in ix], device)
    else:
        views = preprocess(dataset, x, ix)
        augment = None
    return views, [y[i] for i in ix], augment


def fit_base(dataset, views, labels, seed, augment, device):
    calibration = calibrate_mnist if dataset == 'mnist' else None
    model, log = fit(dataset, views[0], labels[0], views[1], labels[1], seed,
                     Penalty(), device, augment=augment, calibrate=calibration)
    return model, log


def seeds():
    return list(range(2023, 2033)) + list(range(3101, 3111))


@torch.no_grad()
def masked_refit(x, target, original, support, steps=10, ridge=.02):
    """Ridge-stabilized, masked layer reconstruction by batched conjugate gradients."""
    xmean = x.mean(1, keepdim=True)
    zmean = target.mean(1, keepdim=True)
    xc, zc = x - xmean, target - zmean
    gram = xc.transpose(1, 2) @ xc / x.size(1)
    reg = gram.diagonal(dim1=1, dim2=2).mean(1)[:, None, None].clamp_min(1.e-7)*ridge
    rhs = zc.transpose(1, 2) @ xc / x.size(1) + reg * original

    def apply(weight):
        return (weight @ gram + reg * weight) * support

    w = original * support
    residual = (rhs * support) - apply(w)
    p = residual.clone()
    rs = residual.square().sum(2, keepdim=True)
    for _ in range(steps):
        hp = apply(p)
        alpha = rs / (p * hp).sum(2, keepdim=True).clamp_min(1.e-20)
        w += alpha * p
        residual -= alpha * hp
        new_rs = residual.square().sum(2, keepdim=True)
        p = residual + (new_rs / rs.clamp_min(1.e-20)) * p
        rs = new_rs
    w *= support
    # Deleted rows have zero bias. The next layer is fitted with a free intercept.
    b = (zmean - xmean @ w.transpose(1, 2)) * support.any(2)[:, None, :]
    return w, b


@torch.no_grad()
def sparse_candidate(base, train, strength, phi=2.):
    """Find a support with the sparse-group prox in activation-scaled coordinates.

    The sparse support and reconstruction use the training features only.
    Empty groups propagate forwards and backwards through the connectivity.
    The prediction architecture and original four SSMTLt training terms stay intact.
    """
    if not np.isfinite([strength, phi]).all() or strength < 0 or phi <= 0:
        raise ValueError('Require strength >= 0 and phi > 0')
    net = deepcopy(base)
    if not strength:
        return net
    old = new = train.expand(base.tasks, -1, -1)
    active = torch.ones((base.tasks, 1, old.size(-1)), dtype=torch.bool, device=old.device)
    for l, (w, b) in enumerate(zip(base.weights, base.biases)):
        z = torch.baddbmm(b, old, w.transpose(1, 2))
        if l+1 < len(base.weights):
            std = old.std(1, unbiased=False, keepdim=True)
            derivative = torch.where(z > 0, 1., .01)
            slope = derivative.square().mean(1).sqrt()
            influence = base.weights[l+1].norm(dim=1) * slope
            a = w.abs() * std * influence.unsqueeze(-1)
            scale = a.norm(dim=2).median()
            tau = strength * scale
            s = phi**(l+1)
            after_l1 = (a - tau/s).clamp_min(0.) * active
            support = (after_l1 > 0) & (after_l1.norm(dim=2, keepdim=True) > tau*s)
        else:
            support = active
        ww, bb = masked_refit(new, z, w, support)
        net.weights[l].copy_(ww)
        net.biases[l].copy_(bb)
        active = support.any(2).unsqueeze(1)
        old = F.leaky_relu(z)
        new = F.leaky_relu(torch.baddbmm(bb, new, ww.transpose(1, 2)))
    for l in reversed(range(len(net.weights)-1)):
        useful = (net.weights[l+1] != 0).any(1)
        net.weights[l].mul_(useful.unsqueeze(-1))
        net.biases[l].mul_(useful.unsqueeze(1))
    return net


def structure(net):
    layers = [diagnostics(w.detach().cpu().double().numpy())
              for w in list(net.weights)[:-1]]
    weights = sum(w.numel() for w in net.weights)
    groups = sum(w.shape[0]*w.shape[1] for w in list(net.weights)[:-1])
    nnz = sum(int(w.count_nonzero()) for w in net.weights)
    used = sum(int(w.ne(0).any(2).sum()) for w in list(net.weights)[:-1])
    return dict(layers=layers, weights=weights, active_weights=nnz,
                weight_zero=1-nnz/weights, groups=groups, active_groups=used,
                neuron_zero=1-used/groups)


def mnist_eval_views(train_images, val_images, test_images, *, basis=None):
    """Symmetric translations of ±1 pixel using a PCA fitted only on training."""
    from sklearn.decomposition import PCA
    pca = basis if basis is not None else PCA(n_components=154, svd_solver='full').fit(
        train_images.astype(np.float32)/255.)

    def views(x):
        a = x.astype(np.float32).reshape(-1, 28, 28)/255.
        p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
        return np.stack([pca.transform(p[:, i:i+28, j:j+28].reshape(len(a), -1))
                         for i, j in ((1, 1), (0, 1), (2, 1), (1, 0), (1, 2))])
    return (None if val_images is None else views(val_images)), views(test_images)


@torch.no_grad()
def predict(model, x, dataset):
    if dataset == 'mnist':
        raw = model(x.flatten(0, 1)).reshape(x.size(0), x.size(1), -1)
        logits = .5 * raw[0] + .5 * raw[1:].mean(0)
    else:
        logits = model(x)
    # Avoid losing small-probability rankings in float32. score > 0 iff p > .5.
    return logits.log_softmax(dim=1) + np.log(2.)


@torch.no_grad()
def select_sparse(base, train, val, val_y, dataset, strengths=(.015, .03, .05, .075, .1)):
    """Fix the sparse support using validation ACC and macro AUC without test labels."""
    dense = scores(val_y, predict(base, val, dataset).cpu().numpy())
    path = []
    for strength in strengths:
        model = sparse_candidate(base, train, strength)
        if model.weights[-1].eq(0.).all(2).any():
            continue
        met = scores(val_y, predict(model, val, dataset).cpu().numpy())
        info = structure(model)
        candidate = dict(strength=strength, acc=met['acc'], auc=met['auc'],
                         sparsity=info['weight_zero'], neuron_sparsity=info['neuron_zero'])
        path.append(candidate)
    # Favor the largest measured sparsity satisfying both tolerance guards.
    valid = [c for c in path if c['auc'] >= dense['auc'] - .0005 and
             c['acc'] >= dense['acc'] - .001]
    if not path:
        raise ValueError('The candidates disconnected a task. Reduce the first strength.')
    if valid:
        best = max(valid, key=lambda c: c['sparsity'])
    else:
        best = max(path, key=lambda c: c['auc']+c['acc'])
    chosen = sparse_candidate(base, train, best['strength'])
    return chosen, dict(strength=best['strength'], val_acc=best['acc'], val_auc=best['auc'],
                        before_val_acc=dense['acc'], before_val_auc=dense['auc'],
                        guard_pass=bool(valid), path=path)


def process(dataset, x, y, seed, device='cpu', prepared=None, validation_only=False):
    """Optionally reuse the model and log returned by fit_base for the same split."""
    views, labels, augment = prepare(dataset, x, y, seed, device)
    if prepared is None:
        base, log = fit_base(dataset, views, labels, seed, augment, device)
    else:
        base, log = prepared
    start_selection = perf_counter()
    if dataset == 'mnist':
        ix = split_indices(y, SETTINGS[dataset][0], seed)
        va, te = mnist_eval_views(*(x[i] for i in ix))
    else:
        va, te = views[1], views[2]
    train = torch.as_tensor(views[0], device=device)
    val = torch.as_tensor(va, device=device)
    selected, status = select_sparse(base, train, val, labels[1], dataset)
    selection_seconds = perf_counter() - start_selection
    if validation_only:
        return status
    with torch.no_grad():
        test = torch.as_tensor(te, device=device)
        result = scores(labels[2], predict(selected, test, dataset).cpu().numpy())
        dense = scores(labels[2], predict(base, test, dataset).cpu().numpy())
    return dict(dataset=dataset, seed=seed, dense_acc=dense['acc'], dense_auc=dense['auc'],
                dense_top1=dense['top1'], fit=log, select_seconds=selection_seconds,
                **status, **result, **structure(selected), **compact_info(selected, train[:64]))


def run(dataset, data_dir, out, runs, device='cpu'):
    with np.load(data_dir / f'{dataset}.npz') as f:
        x, y = f['X'], f['y']
    out.mkdir(parents=True, exist_ok=True)
    with (out / f'v2_deep_{dataset}.jsonl').open('w') as f:
        for seed in runs:
            row = process(dataset, x, y, seed, device)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(dataset, seed, round(row['weight_zero'], 4), round(row['neuron_zero'], 4),
                  round(row['val_auc'], 5), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    p.add_argument('--dataset', choices=('mnist', 'ssd'), nargs='+', default=['mnist', 'ssd'])
    p.add_argument('--seeds', type=int, nargs='+', default=seeds())
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(1)
    for dataset in args.dataset:
        run(dataset, args.data_dir, args.out, args.seeds, args.device)
