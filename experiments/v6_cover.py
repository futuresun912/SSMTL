"""COVER at 1,200 training observations. Score matched checkpoints, including controls."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from ssmtl.depth import DepthAdam, LayerPenalty
from .deep_structure import diagnostics
from .v4_structure_summary import DIRECTIONS
from .v5_cover import transform, draw, normalized, prior_shift, report
from .v6_sampling import sample
from .v5_structure import initialize, RATES, schedule

SEEDS = tuple(range(9001,9021))
START = 42
CHECKS = tuple(range(6,21))
FIXED = 16
BAND = .0025
# Schedule in millionths. A common output direction is copied only once.
COEFFICIENTS = ((.5,2,5,53,1100), (.75,12,56,11.5,250),
                (32,24,139,1.25,0), (.0625,16,160,.625,0))
FULL = tuple(LayerPenalty(*(c*1.e-6 for c in row)) for row in COEFFICIENTS)
ARMS = dict(full=FULL, four=tuple(replace(p,direction=0.) for p in FULL), varied=FULL)

# Keep the main arm set stable. Only the confirmation controls use these schedules.
PENALTIES = dict(ARMS, table=schedule()['table'],
                 feature=tuple(LayerPenalty(0.,0.,p.row,p.entry) for p in FULL),
                 task=tuple(LayerPenalty(p.network,p.neuron,0.,0.) for p in FULL))


def directions(layers):
    if len(layers) != 3:
        raise ValueError('Expected three hidden layers')
    out = {}
    for key,sign in DIRECTIONS.items():
        v = np.array([layer[key] for layer in layers],dtype=float)
        if not np.isfinite(v).all():
            raise ValueError('A correlation is undefined')
        out[key] = bool((np.diff(v)*sign > 0).all())
    return out


def choose(history):
    """Three policies on the same trajectory. No test scores enter here."""
    if [h['epoch'] for h in history] != list(CHECKS):
        raise ValueError('Incomplete or unordered trajectory')
    if not all(0 <= h['val_auc'] <= 1 and 0 <= h['trends'] <= 4 for h in history):
        raise ValueError('Invalid validation scores or trends')
    best = max(history,key=lambda h:h['val_auc'])
    eligible = [h for h in history if h['val_auc'] >= best['val_auc']-BAND]
    joint = max(eligible,key=lambda h:(h['trends'],h['val_auc']))
    return dict(fixed=FIXED, validation=best['epoch'], joint=joint['epoch'])


def macro_auc(labels, pred):
    """Mean binary Mann-Whitney AUC, including half credit for ties."""
    pred, labels = np.asarray(pred), np.asarray(labels)
    if (pred.ndim!=2 or pred.shape[1]<2 or labels.shape!=(len(pred),)
            or not np.issubdtype(labels.dtype,np.integer) or not np.isfinite(pred).all()
            or not np.array_equal(np.unique(labels),np.arange(pred.shape[1]))):
        raise ValueError('Need finite predictions and all validation classes')
    y = np.eye(pred.shape[1])[labels]
    c = y.sum(axis=0)
    rank = rankdata(pred, axis=0)
    return float((((rank*y).sum(0)-c*(c+1)/2)/(c*(len(y)-c))).mean())


@torch.no_grad()
def inspect(model):
    return [diagnostics(w.double().numpy()) for w in list(model.weights)[:-1]]


def fit(train, labels, val, val_labels, seed, arm, prior, *, refit_epochs=None, teacher=None):
    """One training trajectory. Retain one checkpoint per policy."""
    if arm not in PENALTIES:
        raise ValueError('Unknown training arm')
    refit = refit_epochs is not None
    if refit:
        if refit_epochs not in CHECKS or val is not None or val_labels is not None:
            raise ValueError('A predetermined refit uses no validation rows for scoring')
    elif val is None or val_labels is None or val.shape != (7,len(val_labels),54):
        raise ValueError('Missing validation data')
    x = torch.as_tensor(train)
    if not refit:
        xv = torch.as_tensor(val)
    y = F.one_hot(torch.as_tensor(labels).long(),7).float()
    counts = y.sum(0)
    if not counts.min() or x.shape != (7,len(labels),54):
        raise ValueError('Expected seven task views and all training classes')
    weight = ((len(y)-counts)/counts).sqrt()
    if teacher is not None:
        if (teacher.shape != y.shape or not (teacher >= 0).all()
                or not torch.allclose(teacher.sum(1), torch.ones(len(y)))):
            raise ValueError('Expected a probability vector for every training row')
        y = .4*y + .6*teacher
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed if arm=='varied' else START)
        model = initialize()
        with torch.no_grad():
            head = model.weights[-1]
            head[1:].copy_(head[:1].clone().expand_as(head[1:]))
        initial = inspect(model)
        opt = DepthAdam(model, PENALTIES[arm], RATES)
        rng = torch.Generator().manual_seed(seed)
        history, states = [], {}
        for epoch in range(1,(refit_epochs if refit else max(CHECKS))+1):
            for ix in torch.randperm(len(labels),generator=rng).split(320 if refit else 256):
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x[:,ix]),y[ix],pos_weight=weight)
                loss.backward()
                opt.step()
            if not refit and epoch in CHECKS:
                with torch.no_grad():
                    z = normalized(model(xv),weight,prior).numpy()
                    layer = inspect(model)
                    history.append(dict(epoch=epoch,val_auc=macro_auc(val_labels,z),
                                        trends=sum(directions(layer).values()),layers=layer))
                    states[epoch] = {k:v.detach().clone() for k,v in model.state_dict().items()}
    if refit:
        return model.eval(),weight
    selection = choose(history)
    return model.eval(), weight, initial, history, selection, {e:states[e] for e in set(selection.values())}


def evaluate(data, design, seed, arm='full', *, teacher=None):
    train,val,test,ty,vy,te = data
    prior = torch.zeros(7) if design=='natural' else prior_shift(np.bincount(vy),np.bincount(ty))
    start, cpu = perf_counter(), process_time()
    net,w,init,hist,selection,states = fit(train,ty,val,vy,seed,arm,prior,teacher=teacher)
    elapsed, duration = perf_counter()-start, process_time()-cpu
    results = {}
    for epoch,state in states.items():
        net.load_state_dict(state)
        results[str(epoch)] = report(net,test,te,w,prior)
    return dict(seed=seed, design=design, arm=arm, init=START if arm!='varied' else seed,
                penalties=[asdict(p) for p in PENALTIES[arm]], counts=np.bincount(ty).tolist(),
                val_counts=np.bincount(vy).tolist(), test_counts=np.bincount(te).tolist(),
                prior=prior.tolist(), initial=init, history=hist, selection=selection,
                results=results, seconds=elapsed, cpu=duration)


def prepare(x,y,seed,design):
    tr,va,te = sample(x,y,seed,design)
    parts,_ = transform([x[tr],x[va],x[te]],y[tr],seed)
    return (*parts,y[tr],y[va],y[te])


def development(x,y,stream):
    """Replay final presets on the six V5 pilot splits. No test features or scores."""
    for design in ('natural','sqrt'):
        for seed in range(8301,8307):
            tr,va,_ = draw(y,seed,design)
            (a,b),_ = transform([x[tr],x[va]],y[tr],seed)
            prior = (torch.zeros(7) if design=='natural' else
                     prior_shift(np.bincount(y[va]),np.bincount(y[tr])))
            _,_,initial,hist,sel,_ = fit(a,y[tr],b,y[va],seed,'full',prior)
            row = dict(design=design,seed=seed,initial=initial,history=hist,selection=sel)
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)


def run(folder,out,designs):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(folder/'cover.npz') as f:
        x,y = f['X'],f['y']
    for design in designs:
        if design == 'dev':
            with (out/'v6_cover_dev.jsonl').open('w') as stream:
                development(x,y,stream)
            continue
        with (out/f'v6_cover_{design}.jsonl').open('w') as stream:
            for seed in SEEDS:
                data = prepare(x,y,seed,design)
                for arm in ARMS if seed in SEEDS[:5] else ['full']:
                    row = evaluate(data,design,seed,arm)
                    print(json.dumps(row,allow_nan=False),file=stream,flush=True)
                    print(design,seed,arm,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v6'))
    parser.add_argument('--designs',nargs='+',default=['dev','natural','sqrt','classmed'],
                        choices=['dev','natural','sqrt','classmed'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir,args.out,args.designs)
