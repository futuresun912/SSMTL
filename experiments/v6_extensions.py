"""Exploratory COVER controls, outside the original V6 comparison."""
from pathlib import Path
import argparse
import json

import numpy as np
import torch
from .v2_summary import check,read
from .v5_cover import SCALES,previous,transform,report,prior_shift
from .v6_cover import SEEDS,fit,evaluate,choose
from .v6_sampling import sample

DESIGNS = ('natural','classmed')


def neighbor_targets(x,labels):
    """Training-only soft targets. No training row can vote for itself."""
    x = np.asarray(x,dtype=float)
    previous._validate(x)
    labels = np.asarray(labels)
    if (labels.shape != (len(x),) or len(x)<2 or not np.issubdtype(labels.dtype,np.integer)
            or labels.min()<0 or labels.max()>=7):
        raise ValueError('Need aligned COVER observations and labels')
    onehot = np.eye(7)[labels]
    p = np.zeros_like(onehot)
    for scale in SCALES:
        d = previous.terrain_distances(x,len(x),scale)
        np.fill_diagonal(d,np.inf)
        mass = (1+d/600.)**-6 @ onehot
        p += mass/mass.sum(axis=1,keepdims=True)
    return torch.from_numpy(p/len(SCALES)).float()


def smooth(x,y,seed,design,prepared=None):
    tr,va,te = sample(x,y,seed,design)
    if prepared is None:
        views,_ = transform([x[tr],x[va],x[te]],y[tr],seed)
        prepared = (*views,y[tr],y[va],y[te])
    if any(not np.array_equal(y[ix],lab) for ix,lab in zip((tr,va,te),prepared[3:])):
        raise ValueError('Unexpected cached labels')
    return dict(soft_weight=.6,**evaluate(prepared,design,seed,teacher=neighbor_targets(x[tr],y[tr])))


def refit(x,y,seed,design,first):
    """Reuse only the joint epoch decision. Rebuild all transforms on the enlarged fit."""
    selected = choose(first['history'])
    if first['seed']!=seed or first['design']!=design or first['selection']!=selected:
        raise ValueError('Unexpected original model')
    epoch = selected['joint']
    tr,va,te = sample(x,y,seed,design)
    ids = np.concatenate([tr,va])
    counts = np.bincount(y[ids])
    (a,b),_ = transform([x[ids],x[te]],y[ids],seed)
    prior = torch.zeros(7) if design=='natural' else prior_shift(np.bincount(y[va]),counts)
    model,weight = fit(a,y[ids],None,None,seed,'full',prior,refit_epochs=epoch)
    return dict(design=design,seed=seed,epoch=epoch,counts=counts.tolist(),
                test_counts=np.bincount(y[te]).tolist(),prior=prior.tolist(),
                **report(model,b,y[te],weight,prior))


def run(data_dir,out,method,designs):
    with np.load(data_dir/'cover.npz') as f:
        x,y = f['X'],f['y']
    out.mkdir(parents=True,exist_ok=True)
    for design in designs:
        if method=='refit':
            src = read(out/f'v6_cover_{design}.jsonl')
            first = check([r for r in src if r['arm']=='full'],SEEDS)
        with (out/f'v6_{method}_{design}.jsonl').open('w') as stream:
            for i,seed in enumerate(SEEDS):
                row = (refit(x,y,seed,design,first[i]) if method=='refit'
                       else smooth(x,y,seed,design))
                print(json.dumps(row,allow_nan=False),file=stream,flush=True)
                print(method,design,seed,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v6'))
    parser.add_argument('--designs',nargs='+',choices=DESIGNS,default=DESIGNS)
    parser.add_argument('--method',choices=('smooth','refit'),required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir,args.out,args.method,args.designs)
