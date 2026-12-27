"""Validation-only strength and prior comparisons on COVER development splits."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torch.nn import functional as F

from .v5_cover import DEV, REG, draw, transform, prior_shift, previous, scores, Penalty
from .v2_summary import save


def trial(seed, design, train, val, ty, vy, ref):
    ratio = prior_shift(np.bincount(vy), np.bincount(ty)).numpy()
    for reg in [REG, Penalty(1.e-5, 3.e-5)]:
        model, weight, log = previous.fit(train, ty, val, vy, seed, reg, epochs=24)
        with torch.no_grad():
            raw = F.logsigmoid(model(torch.as_tensor(val))-weight.log()).numpy()
        for power in (0., .5, 1.):
            pred = softmax(raw+power*ratio, axis=1)
            base = softmax(np.log(ref)+power*ratio, axis=1)
            yield dict(seed=seed, design=design, **vars(reg), power=power,
                       val_auc=scores(vy, pred)['auc'], fixed_auc=scores(vy, base)['auc'],
                       best_epoch=log['best_epoch'],
                       **{f'zero_{j}':float((w==0).float().mean())
                          for j,w in enumerate(list(model.weights)[:-1],1)})


def develop(x, y):
    for seed in DEV:
        for name in ('natural','sqrt'):
            tr, va, _ = draw(y, seed, name)
            (a,b), (_,p) = transform([x[tr], x[va]],y[tr],seed)
            yield from trial(seed,name,a,b,y[tr],y[va],p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v5'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.data_dir/'cover.npz') as source:
        save(args.out/'v5_cover_dev.csv', list(develop(source['X'],source['y'])))
