"""Explicit extensions to training / inference. The MLP and four penalties are unchanged."""
import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from .deep import SETTINGS, fit, parse_args, split_indices
from ssmtl.deep import Penalty, scores


def mnist_views(parts, device, *, return_basis=False):
    images = [x.astype(np.float32) / 255 for x in parts]
    pca = PCA(n_components=154, svd_solver="full").fit(images[0])
    raw = torch.as_tensor(images[0], device=device).reshape(-1, 1, 28, 28)
    center = torch.as_tensor(pca.mean_, device=device)
    axes = torch.as_tensor(pca.components_, device=device)

    def augment():
        # A fresh affine view per training example each epoch. No validation/test transforms.
        theta = torch.rand(len(raw), 2, 3, device=device) * 2 - 1
        theta[:, :, 2] *= 1.5 / 14
        angle = theta[:, 1, 0] * .27
        theta[:, 0, 1] = theta[:, 0, 1] * .17 - angle
        theta[:, 1, 0] = angle
        for i in (0, 1):
            theta[:, i, i] = 1 + theta[:, i, i] * .12
        grid = F.affine_grid(theta, raw.shape, align_corners=False)
        warped = F.grid_sample(raw, grid, align_corners=False)
        return (warped.flatten(1) - center) @ axes.T

    views = [np.ascontiguousarray(pca.transform(x)) for x in images]
    return (views, augment, pca) if return_basis else (views, augment)


def sensor_transform(parts):
    # Decorrelate near-identical phase measurements by two contrasts. All
    # decisions, locations, scales and the subsequent z-scores use train only.
    arrays = [x.astype(np.float64) for x in parts]
    for i in range(0, arrays[0].shape[1], 3):
        triplet = arrays[0][:, i:i+3]
        if np.corrcoef(triplet.T).min() > .99:
            for x in arrays:
                x[:, i+1:i+3] -= x[:, i:i+1]
    loc = np.median(arrays[0], axis=0)
    scale = np.median(abs(arrays[0] - loc), axis=0)
    scale[scale == 0] = 1
    arrays = [np.arcsinh((x-loc)/scale) for x in arrays]
    scaler = StandardScaler().fit(arrays[0])
    return [scaler.transform(x).astype(np.float32) for x in arrays]


def forest_transform(parts):
    # Do not amplify rare dummy variables.
    arrays = [x.astype(np.float32) for x in parts]
    transform = StandardScaler().fit(arrays[0][:, :10])
    for x in arrays:
        x[:, :10] = transform.transform(x[:, :10]).clip(-5, 5)
    return arrays


def run(name, args):
    with np.load(args.data_dir / f"{name}.npz") as data:
        x, y = data["X"], data["y"]
    with (args.out / f"deep_extended_{name}.jsonl").open("w") as out:
        for seed in range(args.seed, args.seed + args.repeats):
            splits = split_indices(y, SETTINGS[name][0], seed)
            tr, va, te = (y[i] for i in splits)
            parts = [x[i] for i in splits]
            augment = weight = None
            if name == "mnist":
                arrays, augment = mnist_views(parts, args.device)
            elif name == "ssd":
                arrays = sensor_transform(parts)
            else:
                arrays = forest_transform(parts)
                scale = np.sqrt((len(tr) - np.bincount(tr)) / np.bincount(tr))
                weight = torch.as_tensor(scale, dtype=torch.float32, device=args.device)

            def calibrate(logits):
                # Normalize independent binary probabilities for mutually exclusive labels.
                # A zero score still corresponds to probability 0.5.
                if weight is not None:
                    logits = logits - weight.log()
                return F.logsigmoid(logits).log_softmax(1) + np.log(2.)

            reg = Penalty()
            train, val, test = arrays
            # A bounded training budget for the second candidate in model selection.
            cap = min(120, args.epochs) if name == "ssd" else args.epochs
            patience = 20 if name == "cover" else 40
            model, log = fit(name, train, tr, val, va, seed, reg, args.device, cap,
                             patience=patience, augment=augment, pos_weight=weight,
                             calibrate=calibrate)
            with torch.no_grad():
                raw = model(torch.as_tensor(test, device=args.device))
                result = scores(te, calibrate(raw).cpu().numpy())
                # Forensic only: the original demo accidentally pooled all tasks.
                truth = te[:, None] == np.arange(raw.shape[1])
                pooled = roc_auc_score(truth.ravel(), raw.sigmoid().cpu().numpy().ravel())
                unadjusted = scores(te, raw.cpu().numpy())
            record = dict(dataset=name, seed=seed, **vars(reg), **log, **result,
                          raw_acc=unadjusted["acc"], raw_auc=unadjusted["auc"],
                          diagnostic_pooled_raw_auc=float(pooled))
            print(json.dumps(record), file=out, flush=True)
            print(name, seed, log, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    opts = parse_args()
    for dataset in ([opts.dataset] if opts.dataset else SETTINGS):
        run(dataset, opts)
