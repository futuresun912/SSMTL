"""Supplementary V7 study with the geometric coefficient constraints in Table 1."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ssmtl.depth import LayerPenalty
from .v7_cover import SEEDS, DEV, DESIGNS, TerrainEvidence, sample, prior_shift, config, _fit, report

EXTRA = tuple(range(11401,11411))
SCALE = (2.4,.60,.10,1./(2.4*.60*.10))
RATES = (.0015,.00285,.0055,.006)
ARMS = ('geometric','figure','unscaled','varied')


def coefficients(gamma1,gamma2,phi):
    return tuple(LayerPenalty(gamma1/s,gamma1*s,gamma2*s,gamma2/s)
                 for s in (phi**i for i in range(1,5)))


def settings(seed,arm):
    if arm not in ARMS:
        raise ValueError('Unknown coefficient experiment')
    opts = config(seed,'varied' if arm=='varied' else 'full')
    scale = (1.,)*4 if arm=='unscaled' else SCALE
    gamma1,gamma2,phi = 1.e-6,(1.e-5 if arm=='figure' else 1.e-4),2.
    opts.update(sd=[1.8,.54,.22],exponent=[.98,.74,0.,0.],epochs=14,
                scale=list(scale),rates=[s*r for s,r in zip(scale,RATES)],
                gamma1=gamma1,gamma2=gamma2,phi=phi,
                penalties=[asdict(p) for p in coefficients(gamma1,gamma2,phi)])
    return opts


FRESH = tuple(range(11501,11511))
FIGURES = ('full','task','feature','none','varied')
HIDDEN = (24.,6.3,.81)


def figure_settings(seed,arm):
    """Section 6.2.4 strengths and matched, separately rescaled starts."""
    if arm not in FIGURES:
        raise ValueError('Unknown figure control')
    opts = settings(seed,'figure')
    a,b,c = HIDDEN
    scale = [a,b,c,1./(a*b*c)]
    g1 = opts['gamma1'] if arm not in ('feature','none') else 0.
    g2 = opts['gamma2'] if arm not in ('task','none') else 0.
    opts.update(scale=scale,rates=[s*r for s,r in zip(scale,RATES)],
                init=seed if arm=='varied' else opts['init'],gamma1=g1,gamma2=g2,
                penalties=[asdict(p) for p in coefficients(g1,g2,opts['phi'])])
    return opts


def run(data_dir,out,designs=DESIGNS,*,figures=False):
    if figures:
        tag,draws,arms,options = 'figures',DEV+FRESH,FIGURES,figure_settings
    else:
        tag,draws,arms,options = 'geometric',DEV+SEEDS+EXTRA,ARMS,settings
    out.mkdir(exist_ok=True,parents=True)
    with np.load(data_dir/'cover.npz') as data:
        x,y = data['X'],data['y']
    for design in designs:
        with (out/f'v7_{tag}_{design}.jsonl').open('w') as stream:
            for seed in draws:
                tr,va,te = sample(x,y,seed,design)
                m,a,soft = TerrainEvidence.fit_transform(x[tr],y[tr])
                ix = va if seed in DEV else te
                q,_ = m.transform(x[ix])
                counts,vt = np.bincount(y[tr]),np.bincount(y[va])
                prior = torch.zeros(7) if design=='natural' else prior_shift(vt,counts)
                for arm in arms if seed in EXTRA+FRESH else arms[:1]:
                    cfg = options(seed,arm)
                    net,weight,initial = _fit(a,y[tr],soft,seed,cfg)
                    row = dict(seed=seed,design=design,arm=arm,config=cfg,initial=initial,
                               split='validation' if seed in DEV else 'test',
                               counts=counts.tolist(),val_counts=vt.tolist(),prior=prior.tolist(),
                               eval_counts=np.bincount(y[ix]).tolist(),
                               **report(net,q,y[ix],weight,prior))
                    print(json.dumps(row,allow_nan=False),file=stream,flush=True)
                    print(design,seed,arm,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v7'))
    parser.add_argument('--designs',nargs='+',choices=DESIGNS,default=DESIGNS)
    parser.add_argument('--figures',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir,args.out,args.designs,figures=args.figures)
