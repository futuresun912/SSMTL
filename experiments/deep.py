"""Train and validate Table A3 models. See DEEP.md for protocol and commands."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from ssmtl.deep import GroupAdam, Penalty, SoftSharingMLP, scores

SETTINGS = {
    "cover": (2000, 7, (50, 50, 25), 128),
    "ssd": (2000, 11, (40, 40, 20), 128),
    "mnist": (1000, 10, (80, 40, 20), 64),
}


def split_indices(y, n, seed):
    """Select a stratified subset, then partition into 60/20/20."""
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, random_state=seed, stratify=y)
    tr, hold = train_test_split(idx, train_size=.6, random_state=seed+1, stratify=y[idx])
    va, te = train_test_split(hold, train_size=.5, random_state=seed+2, stratify=y[hold])
    return tr, va, te


def preprocess(name, x, splits):
    tr, va, te = (x[s].astype(np.float32) for s in splits)
    if name == "mnist":
        # Fit on training only. Keep the variance structure of the raw pixels.
        transform = PCA(n_components=154, svd_solver="full").fit(tr / 255.)
        return [np.ascontiguousarray(transform.transform(t / 255.)) for t in (tr, va, te)]
    transform = StandardScaler().fit(tr)
    return [transform.transform(t).clip(-5, 5) for t in (tr, va, te)]


def fit(name, train_x, train_y, val_x, val_y, seed, reg, device="cpu", epochs=200,
        patience=40, structural=False, augment=None, pos_weight=None, calibrate=None):
    """No test inputs in model selection. Structure diagnostics use the last epoch."""
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    start = perf_counter()
    torch.manual_seed(seed)
    _, tasks, hidden, batch = SETTINGS[name]
    model = SoftSharingMLP(train_x.shape[1], tasks, hidden).to(device)
    train = torch.as_tensor(train_x, device=device)
    target = F.one_hot(torch.as_tensor(train_y, device=device).long(), tasks).float()
    val = torch.as_tensor(val_x, device=device)
    if structural:
        opt = GroupAdam(model, reg)
        grad_reg = Penalty(reg.gamma1, 0, reg.phi)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        grad_reg = reg
    best, best_epoch, state = -np.inf, 0, None
    for epoch in range(1, epochs + 1):
        features = train if augment is None else augment()
        for idx in torch.randperm(len(train), device=device).split(batch):
            model.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(features[idx]), target[idx],
                                                      pos_weight=pos_weight)
            (loss + model.penalty(grad_reg)).backward()
            opt.step()
        if (epoch % 5 or structural) and epoch != epochs:
            continue
        with torch.no_grad():
            logits = model(val)
            if calibrate is not None:
                logits = calibrate(logits)
            metrics = scores(val_y, logits.cpu().numpy())
        quality = metrics["auc"] + metrics["acc"]
        if quality > best:
            best, best_epoch = quality, epoch
            state = copy.deepcopy(model.state_dict())
            best_metrics = metrics
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    return model, dict(best_epoch=best_epoch, epochs=epoch, val_acc=best_metrics["acc"],
                       val_auc=best_metrics["auc"], seconds=perf_counter()-start)


def run(name, args):
    with np.load(args.data_dir / f"{name}.npz") as data:
        x, y = data["X"], data["y"]
    path = args.out / f"deep_{name}.jsonl"
    with path.open("w") as out:
        for seed in range(args.seed, args.seed + args.repeats):
            splits = split_indices(y, SETTINGS[name][0], seed)
            tr, va, te = (y[i] for i in splits)
            train, val, test = preprocess(name, x, splits)
            reg = Penalty()
            model, log = fit(name, train, tr, val, va, seed, reg, args.device, args.epochs)
            with torch.no_grad():
                result = scores(te, model(torch.as_tensor(test, device=args.device)).cpu().numpy())
            record = dict(dataset=name, seed=seed, **vars(reg), **log, **result)
            print(json.dumps(record), file=out, flush=True)
            print(name, seed, log, flush=True)


def parse_args(*, structure=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--repeats", type=int, default=5 if structure else 10)
    p.add_argument("--device", default="cpu")
    if not structure:
        p.add_argument("--dataset", choices=list(SETTINGS))
    args = p.parse_args()
    if args.epochs < 1 or args.repeats < 1:
        p.error("epochs and repeats must be positive")
    if args.seed < 0 or args.seed + args.repeats + 1 >= 2**32:
        p.error("seed range must fit the 32-bit split generator")
    args.out.mkdir(exist_ok=True, parents=True)
    return args


if __name__ == "__main__":
    torch.set_num_threads(1)
    opts = parse_args()
    for dataset in ([opts.dataset] if opts.dataset else SETTINGS):
        run(dataset, opts)
