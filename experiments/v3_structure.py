"""Matched Figure 4/5 experiment with independent or identical hidden initialization."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .deep import split_indices, preprocess, SETTINGS
from .v2_deep_structure import fit_structure
from ssmtl.deep import Penalty, scores


ARMS = {'full': Penalty(1.e-6, 1.e-5), 'feature': Penalty(0., 1.e-5),
        'task': Penalty(1.e-6, 0.)}
SEEDS = range(4101, 4106)


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=np.float64), where=y > 0)


def finite_mean(x):
    valid = np.isfinite(x)
    return float(np.mean(x[valid])) if np.any(valid) else None


def layer_diagnostics(weights, *, fixed_inputs):
    """Pearson correlations, their decomposition and a permutation reference.

    weights[t, j, i] joins input i to output j in task t. Unit correlations
    always use rows j. Raw correlations use the trained indices as they are.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 3 or w.shape[0] < 2 or not np.isfinite(w).all():
        raise ValueError('Expected finite [tasks, outputs, inputs] with at least two tasks')
    tasks, hidden, width = w.shape
    i, j = np.triu_indices(tasks, 1)
    centered = w - w.mean((1, 2), keepdims=True)
    means = centered.mean(2)
    rows = w - w.mean(2, keepdims=True)
    # Ensure exactly constant rows remain excluded under floating-point rounding.
    rows[np.ptp(w, axis=2) == 0] = 0
    norms = np.linalg.norm(rows, axis=2)
    whole = np.linalg.norm(centered.reshape(tasks, -1), axis=1)
    whole[np.ptp(w, axis=(1, 2)) == 0] = 0
    denominator = whole[i] * whole[j]
    net = ratio((centered[i] * centered[j]).sum((1, 2)), denominator)
    products = (rows[i] * rows[j]).sum(2)
    mass = norms[i] * norms[j]
    unit = ratio(products, mass)
    profile = [finite_mean(u) for u in unit.T]
    # Pair order is the strict upper triangle in row-major order, i < j.
    net_by_pair = [float(r) if np.isfinite(r) else None for r in net]
    unit0_by_pair = [float(r) if np.isfinite(r) else None for r in unit[:, 0]]

    # For each task pair, global Pearson r is the sum of row-centered
    # products and row-mean products divided by the SAME whole-layer norms.
    within = ratio(products.sum(1), denominator)
    between = ratio(width * (means[i] * means[j]).sum(1), denominator)
    np.testing.assert_allclose(within+between, net, atol=1.e-10, rtol=1.e-9)
    weighted = ratio(products.sum(1), mass.sum(1))

    # Independently permuting a hidden layer per task and its outgoing
    # columns preserves the logits. At layer 1 only the rows can move.
    # Later, both axes can move independently and E[net r] = 0.
    if fixed_inputs:
        avg = centered.mean(1)
        permuted = ratio(hidden * (avg[i] * avg[j]).sum(1), denominator)
    else:
        permuted = ratio(np.zeros_like(denominator), denominator)
    # Direct, unweighted Table A1 operator values on the trained hidden
    # layer. Compare like-shaped layers on the same split across arms.
    row_differences = np.linalg.norm(w[i] - w[j], axis=2)
    d_net = float(np.linalg.norm(row_differences, axis=1).sum())
    d_unit = float(row_differences.sum())
    total_net = float(np.linalg.norm(w.reshape(tasks, -1), axis=1).sum())
    total_unit = float(np.linalg.norm(w, axis=2).sum())
    return dict(tasks=tasks, net_difference_sum=d_net, neuron_difference_sum=d_unit,
                relative_net_difference=d_net / ((tasks-1)*total_net) if total_net else None,
                relative_neuron_difference=d_unit / ((tasks-1)*total_unit) if total_unit else None,
                neuron_norm_sum=total_unit,
                weight_norm_sum=float(np.abs(w).sum()),
                weight_zero=float((w == 0).mean()), neuron_zero=float((w == 0).all(2).mean()),
                net_r=finite_mean(net), net_count=int(np.isfinite(net).sum()),
                unit_r=finite_mean(unit), unit_count=int(np.isfinite(unit).sum()),
                net_within=finite_mean(within), net_between=finite_mean(between),
                norm_weighted_unit_r=finite_mean(weighted), permuted_net_r=finite_mean(permuted),
                excess_net_r=finite_mean(net - permuted), unit0_r=profile[0],
                net_by_pair=net_by_pair, unit0_by_pair=unit0_by_pair,
                unit_profile=profile, valid_pairs_per_unit=np.isfinite(unit).sum(0).tolist())


def train_model(train, y, reg, seed, shared, origin):
    start = perf_counter()
    model = fit_structure(train, y, reg, seed, epochs=200, shared=shared, origin=origin)
    return model, perf_counter() - start


@torch.no_grad()
def evaluate(model, validation, validation_labels, test, test_labels):
    layers = [layer_diagnostics(w.cpu().numpy(), fixed_inputs=(index == 0))
              for index, w in enumerate(list(model.weights)[:-1])]
    val = scores(validation_labels, model(torch.as_tensor(validation)).cpu().numpy())
    result = scores(test_labels, model(torch.as_tensor(test)).cpu().numpy())
    return dict(layers=layers, val_acc=val['acc'], val_auc=val['auc'], **result)


def run(data_dir, out, *, seeds=SEEDS, train_fn=train_model):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data_dir / 'cover.npz') as f:
        x, y = f['X'], f['y']
    with (out / 'v3_structure.jsonl').open('w') as f:
        for seed in seeds:
            ix = split_indices(y, SETTINGS['cover'][0], seed)
            train, validation, test = preprocess('cover', x, ix)
            for shared in (False, True):
                for origin in (1, 0):
                    for arm, reg in ARMS.items():
                        model, seconds = train_fn(train, y[ix[0]], reg, seed, shared, origin)
                        result = evaluate(model, validation, y[ix[1]], test, y[ix[2]])
                        row = dict(dataset='cover', seed=seed, variant=arm, shared=shared,
                                   origin=origin, epochs=200, seconds=seconds, **vars(reg), **result)
                        print(json.dumps(row, allow_nan=False), file=f, flush=True)
                        print(seed, shared, origin, arm, round(seconds, 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir, args.out, seeds=args.seeds)
