"""Paired COVER ablation with exact zeros, no selected 'illustrative' neuron."""
import json
import numpy as np
import torch

from ssmtl.deep import Penalty, scores
from .deep import SETTINGS, fit, parse_args, preprocess, split_indices


def pair_correlations(w):
    # [task, group, coordinates]. Exclude constant vectors where r is undefined.
    centered = w - w.mean(axis=2, keepdims=True)
    radius = np.linalg.norm(centered, axis=2, keepdims=True)
    z = np.divide(centered, radius, where=radius > 0, out=np.zeros_like(centered))
    i, j = np.triu_indices(len(w), k=1)
    valid = ((radius[i] > 0) & (radius[j] > 0)).squeeze(2)
    r = (z[i] * z[j]).sum(2)[valid]
    return (float(r.mean()) if len(r) else None), len(r)


def diagnostics(w):
    net, nn = pair_correlations(w.reshape(len(w), 1, -1))
    neuron, nu = pair_correlations(w)
    return dict(weight_zero=float((w == 0).mean()), neuron_zero=float((w == 0).all(2).mean()),
                net_r=net, unit_r=neuron, net_count=nn, unit_count=nu)


def run(args):
    with np.load(args.data_dir / "cover.npz") as data:
        x, y = data["X"], data["y"]
    with (args.out / "deep_structure.jsonl").open("w") as f:
        for seed in range(args.seed, args.seed + args.repeats):
            splits = split_indices(y, SETTINGS["cover"][0], seed)
            tr, va, te = (y[i] for i in splits)
            train, val, test = preprocess("cover", x, splits)
            for tag, reg in (("full", Penalty(1e-6, 1e-5)), ("task", Penalty(1e-6, 0)),
                             ("feature", Penalty(0, 1e-5))):
                model, log = fit("cover", train, tr, val, va, seed, reg,
                                 args.device, args.epochs, structural=True)
                with torch.no_grad():
                    result = scores(te, model(torch.as_tensor(test, device=args.device)).cpu().numpy())
                    layers = [diagnostics(w.cpu().double().numpy()) for w in list(model.weights)[:-1]]
                record = dict(dataset="cover", variant=tag, seed=seed, layers=layers,
                              **vars(reg), **log, **result)
                print(json.dumps(record), file=f, flush=True)
                print(seed, tag, log, layers, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(parse_args(structure=True))
