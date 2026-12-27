"""Pool the first two splits only after validation chooses a training duration."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ssmtl.deep import Penalty, scores
from .v2_summary import check, read
from .v4_deep import (SETTINGS, split_indices, preprocess, mnist_views, mnist_eval_views,
                      fit, structure, predict, conditional)
from .v5_cover import SEEDS


def refit(x, y, row):
    name, seed = row['dataset'], row['seed']
    best = max(row['history'], key=lambda r:r['val_acc']+r['val_auc'])
    if best['epoch'] != row['epoch']:
        raise ValueError('Incorrect training duration')
    tr, va, test = split_indices(y, SETTINGS[name][0], seed)
    ids = np.concatenate([tr,va])
    if name == 'mnist':
        (train,), augment, basis = mnist_views([x[ids]], 'cpu', return_basis=True)
        _, query = mnist_eval_views(x[ids], None, x[test], basis=basis)
    else:
        train, _, query = preprocess(name,x,(ids,va,test))
        augment = None
    model, log = fit(name,torch.as_tensor(train),y[ids],None,None,seed,
                     Penalty(row['gamma1'], row['gamma2'],row['phi']),augment,
                     epochs=best['epoch'], direct=True)
    raw = predict(model,torch.as_tensor(query))
    return dict(seed=seed,dataset=name, n_train=len(ids), n_test=len(test),
                **log, **structure(model), raw=scores(y[test],raw.numpy()),
                **scores(y[test],conditional(raw).numpy()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('runs/v5'))
    p.add_argument('--dataset',nargs='+',choices=['mnist','ssd'],default=['mnist','ssd'])
    args = p.parse_args()
    torch.set_num_threads(1)
    for name in args.dataset:
        rows = check(read(args.out/f'v5_deep_{name}.jsonl'), SEEDS)
        with np.load(args.data_dir/f'{name}.npz') as source:
            x, y = source['X'],source['y']
        with (args.out/f'v5_refit_{name}.jsonl').open('w') as f:
            for r in rows:
                q = refit(x,y,r)
                print(json.dumps(q,allow_nan=False),file=f,flush=True)
                print(name,r['seed'],q['epoch'],flush=True)
