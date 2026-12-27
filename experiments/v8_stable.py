"""Optional bounded restarts using fitted weights alone. No prediction scores in selection."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch

from .v2_summary import read, save, check
from .v5_audit import validate_scores
from .v5_cover import prior_shift, report
from . import v7_cover, v8_depth
from .v6_cover import inspect, directions
from .v6_audit import summarize_scores
from .v7_audit import TRAIN,HOLDOUT
from .v8_cover import Terrain, Predictor, split, config as base_config

SEEDS = tuple(range(13301,13321))
DESIGNS = ('natural','classmed')
ACQUIRED = ('active','budget1600')
MAX_STARTS = 5


def config(seed,n):
    cfg = base_config(seed)
    # Match the 70 minibatch updates for both supported training budgets.
    if n==1600:
        cfg['epochs'] = 10
    return cfg


def quality(layers):
    return sum(directions(layers).values())


def choose(history):
    """Keep the first fit with most strict directions, stopping once all hold."""
    scores = [quality(h['layers']) for h in history]
    if (not 1<=len(scores)<=MAX_STARTS or 4 in scores[:-1]
            or (len(scores)<MAX_STARTS and scores[-1]!=4)):
        raise ValueError('Truncated or continued restart sequence')
    return int(np.argmax(scores))


def restart(views,y,soft,seed):
    history = []
    best = -1
    for j in range(MAX_STARTS):
        start = seed+j*100000
        net,weight,_ = v7_cover._fit(views,y,soft,start,config(start,len(y)),
                                      initializer=v8_depth.initialize)
        layers = inspect(net)
        history.append(dict(start=start,layers=layers))
        if j==0:
            first = net
        if quality(layers)>best:
            best = quality(layers)
            selected = net
        if best==4:
            break
    return first,selected,weight,history


class StablePredictor(Predictor):
    """Same inference as Predictor. Training can take up to five network fits."""
    @classmethod
    def train(cls,x,y,seed=13301,*,target_counts=None):
        mapping,views,soft = Terrain.fit_transform(x,y)
        if target_counts is not None and not np.isfinite(np.asarray(target_counts)).all():
            raise ValueError('Target counts must be finite')
        prior = torch.zeros(7) if target_counts is None else prior_shift(target_counts,np.bincount(y))
        _,net,weight,history = restart(views,y,soft,seed)
        model = cls(mapping,net,weight,prior)
        model.history = history
        model.selected = choose(history)
        return model


def record(x,y,seed,design):
    tr,va,te = split(x,y,seed,design)
    start = process_time()
    mapping,views,soft = Terrain.fit_transform(x[tr],y[tr])
    first,selected,weight,history = restart(views,y[tr],soft,seed)
    selected_index = choose(history)
    cpu = process_time()-start
    counts = np.bincount(y[tr])
    val = np.bincount(y[va]) if design=='classmed' else None
    prior = prior_shift(val,counts) if val is not None else torch.zeros(7)
    query,_ = mapping.transform(x[te])
    scores = {str(i):report(net,query,y[te],weight,prior)
              for i,net in {0:first,selected_index:selected}.items()}
    return dict(seed=seed,design=design,counts=counts.tolist(),eval_counts=np.bincount(y[te]).tolist(),
                val_counts=val.tolist() if val is not None else None,prior=prior.tolist(),
                config=config(seed,len(tr)),history=history,selected=selected_index,results=scores,cpu=cpu)


def summarize(rows,designs=DESIGNS):
    result = []
    if len(rows)!=len(designs)*len(SEEDS):
        raise ValueError('Missing or extra bounded-restart fits')
    holdout = {}
    for design in designs:
        panel = check([r for r in rows if r['design']==design],SEEDS)
        for r in panel:
            seed = r['seed']
            history = r['history']
            pos = choose(history)
            n = 1600 if design=='budget1600' else 1200
            counts = r['counts']
            if (r['selected']!=pos or r['config']!=config(seed,n) or len(counts)!=7
                    or sum(counts)!=n or any(type(v) is not int or v<2 for v in counts)
                    or (design in TRAIN and counts!=TRAIN[design])
                    or r['eval_counts'] not in HOLDOUT or r['eval_counts']!=holdout.setdefault(seed,r['eval_counts'])
                    or set(r['results'])!={'0',str(pos)} or not 0<r['cpu']<np.inf):
                raise ValueError('Invalid model, counts or selection')
            if (r['val_counts'] not in HOLDOUT if design=='classmed' else r['val_counts'] is not None):
                raise ValueError('Unexpected calibration counts')
            prior = prior_shift(r['val_counts'],r['counts']).numpy() if design=='classmed' else np.zeros(7)
            if not np.array_equal(r['prior'],prior):
                raise ValueError('Invalid calibration')
            for j,item in enumerate(history):
                if set(item)!={'start','layers'} or item['start']!=seed+j*100000:
                    raise ValueError('Invalid history or unexpected field')
                if len(item['layers'])!=3 or any(not 0<=h['neuron_zero']<=h['weight_zero']<=1
                        or any(not abs(h[key])<=1.000000000001 for key in ('net_r','unit_r'))
                        for h in item['layers']):
                    raise ValueError('Invalid restart statistics')
            for key,scores in r['results'].items():
                validate_scores(scores,7)
                validate_scores(dict(scores['raw'],layers=scores['layers']),7)
                if not 0<=scores['pooled_auc']<=1:
                    raise ValueError('Invalid pooled AUC')
                if scores['layers']!=history[int(key)]['layers']:
                    raise ValueError('The scored model differs from the selected fit')
        for policy in ('first','bounded'):
            scores = [r['results']['0' if policy=='first' else str(r['selected'])] for r in panel]
            block = summarize_scores(scores,design,'v8',policy,'confirmation')
            block['fits'] = sum(len(r['history']) for r in panel) if policy=='bounded' else len(panel)
            result.append(block)
    return result


def run(data_dir,out,designs,path):
    out.mkdir(exist_ok=True,parents=True)
    with np.load(data_dir/'cover.npz') as data:
        x,y = data['X'],data['y']
    with path.open('w') as f:
        for design in designs:
            for seed in SEEDS:
                print(json.dumps(record(x,y,seed,design),allow_nan=False),file=f,flush=True)
                print(design,seed,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('runs/v8'))
    p.add_argument('--summary',action='store_true')
    p.add_argument('--acquired',action='store_true')
    args = p.parse_args()
    designs = ACQUIRED if args.acquired else DESIGNS
    tag = 'v8_acquired' if args.acquired else 'v8_stable'
    path = args.out/(tag+'.jsonl')
    torch.set_num_threads(1)
    if not args.summary:
        run(args.data_dir,args.out,designs,path)
    save(args.out/(tag+'_summary.csv'),summarize(read(path),designs))
