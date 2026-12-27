"""Full COVER fits under four separate, fixed training-sample designs."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import log_softmax
import torch

from ssmtl.deep import scores
from .v5_cover import prior_shift, report
from .v6_sampling import sample, pool_indices
from . import v7_cover, v8_depth
from .v8_terrain import Terrain
from .v8_active import representatives

SEEDS = v8_depth.SEEDS
DEV = tuple(range(12201,12225))
DESIGNS = ('natural','active','budget1600','classmed')
SCALE = (19.,6.2,.90)


def config(seed):
    cfg = v8_depth.config(seed)
    scale = [*SCALE,1./np.prod(SCALE)]
    cfg.update(scale=scale,rates=[s*r for s,r in zip(scale,v8_depth.RATES)])
    return cfg


def fit(views,y,teacher,seed):
    return v7_cover._fit(views,y,teacher,seed,config(seed),initializer=v8_depth.initialize)


class Predictor(v7_cover.Predictor):
    """CPU predictor with a training-only regional map and optional prior correction."""
    @classmethod
    def train(cls,x,y,seed=13101,*,target_counts=None):
        mapping,views,teacher = Terrain.fit_transform(x,y)
        if target_counts is not None and not np.isfinite(np.asarray(target_counts)).all():
            raise ValueError('Target counts must be finite')
        prior = torch.zeros(7) if target_counts is None else prior_shift(target_counts,np.bincount(y))
        net,weight,_ = fit(views,y,teacher,seed)
        return cls(mapping,net,weight,prior)


def split(x,y,seed,design):
    if design not in DESIGNS:
        raise ValueError('Unknown training design')
    n = 1600 if design=='budget1600' else 1200
    if design in ('active','budget1600'):
        _,va,te = sample(x,y,seed,'natural')
        frame = pool_indices(len(y),va,te,seed)
        tr = frame[representatives(x[frame],seed,budget=n)]
    else:
        tr,va,te = sample(x,y,seed,design)
    if (len(tr),len(va),len(te),len(np.unique(np.r_[tr,va,te])))!=(n,400,400,n+800):
        raise ValueError('Require disjoint train, validation and test rows')
    return tr,va,te


def records(x,y,seed,design,dev=False):
    tr,va,te = split(x,y,seed,design)
    ix = va if dev else te
    labels = y[tr]
    counts = np.bincount(labels,minlength=7)
    valid = np.bincount(y[va]) if design=='classmed' else None
    if counts.min()<2:
        raise ValueError(f'Insufficient class support at {seed}. Do not resample')
    prior = prior_shift(valid,counts) if design=='classmed' else torch.zeros(7)
    # V7 on active design is archived by v8_active. Do not repeat these fits.
    arms = ('v8',) if design=='active' or dev else ('v7','v8')
    for arm in arms:
        start = process_time()
        if arm=='v8':
            mapping,views,teacher = Terrain.fit_transform(x[tr],labels)
            net,weight,initial = fit(views,labels,teacher,seed)
            cfg = config(seed)
        else:
            mapping,views,teacher = v7_cover.TerrainEvidence.fit_transform(x[tr],labels)
            net,weight,initial = v7_cover.fit(views,labels,teacher,seed)
            cfg = v7_cover.config(seed,'full')
        cpu = process_time()-start
        query,prob = mapping.transform(x[ix])
        out = report(net,query,y[ix],weight,prior)
        # Diagnostic teacher scores are separate from the network prediction.
        control = scores(y[ix],log_softmax(np.log(prob)+prior.numpy(),axis=1)+np.log(2.))
        yield dict(design=design,seed=seed,split='validation' if dev else 'test',
                   counts=counts.tolist(),val_counts=None if valid is None else valid.tolist(),eval_counts=np.bincount(y[ix]).tolist(),
                   arm=arm,config=cfg,prior=prior.tolist(),initial=initial,fit_cpu=cpu,
                   teacher=control,**out)


def run(data_dir,out,designs,dev=False):
    out.mkdir(exist_ok=True,parents=True)
    with np.load(data_dir/'cover.npz') as data:
        x,y = data['X'],data['y']
    for design in designs:
        tag = '_dev' if dev else ''
        with (out/f'v8_cover_{design}{tag}.jsonl').open('w') as f:
            for seed in DEV if dev else SEEDS:
                for row in records(x,y,seed,design,dev):
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print(design,seed,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('runs/v8'))
    p.add_argument('--dev',action='store_true')
    p.add_argument('--designs',choices=DESIGNS,nargs='+',default=DESIGNS)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir,args.out,('natural',) if args.dev else args.designs,args.dev)
