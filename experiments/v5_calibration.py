"""COVER joint model validation only. Compare two score maps across temperatures."""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import log_expit, log_softmax
import torch
from ssmtl.deep import scores
from .v2_summary import save
from .v5_joint import prepare, fit, PENALTIES

SEEDS = tuple(range(8901, 8913))


def diagnostics(seed, logits, weight, target, source, labels):
    z = logits.astype(float) - np.log(weight)
    prior = np.log(target/target.sum()) - np.log(source/source.sum())
    for link in ('sigmoid','odds'):
        for temp in (.5,.75,1.,1.25,1.5,2.,3.,4.,6.):
            if link == 'odds' and temp == .5:
                continue
            evidence = log_expit(z/temp) if link == 'sigmoid' else z/temp
            lp = log_softmax(evidence+prior,axis=1)
            row = scores(labels, lp + np.log(2.))
            yield dict(seed=seed, link=link, temperature=temp,
                       val_nll=-lp[np.arange(len(labels)),labels].mean(),
                       val_acc=row['acc'], val_auc=row['auc'], val_top1=row['top1'])


def develop(x,y):
    for seed in SEEDS:
        a,b,c,h,t = prepare(x,y,seed,True)
        model,w,_ = fit(a,c,seed,PENALTIES)
        with torch.no_grad():
            logits = model(torch.as_tensor(b)).numpy()
        yield from diagnostics(seed,logits,w.numpy(),t,np.bincount(c),h)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v5'))
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with np.load(args.data_dir/'cover.npz') as f:
        save(args.out/'v5_calibration.csv',list(develop(f['X'],f['y'])))
