"""Single-checkpoint, four-penalty COVER fits. No test data or structure criteria in fitting."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import softmax
import torch
from torch.nn import functional as F

from ssmtl.blocks import BlockAdam
from ssmtl.deep import SoftSharingMLP, scores
from ssmtl.depth import LayerPenalty
from ssmtl.compact import pack
from .v5_structure import schedule
from .v5_cover import normalized, prior_shift, report
from .v6_cover import inspect
from .v6_sampling import sample
from .v7_map import TerrainEvidence

SEEDS = tuple(range(11101,11121))
DEV = tuple(range(11301,11307))
DESIGNS = ('natural','classmed')
START = 42
EPOCHS = 16
BATCH = 256
ALPHA = .7
RATES = (.0015,.0035,.007,.006)
SD = (1.4,.8,.8)
EXPONENT = (.86,.38,0.,0.)
MODES = ('shared','shared','neuron','neuron')
# Each row is (network difference, neuron difference, row norm, entry norm), in millionths.
COEFFICIENTS = ((1,1,60,165),(90,1,100,18),(110,1,80,.5),(.0625,16,160,.625))
FULL = tuple(LayerPenalty(*(c*1e-6 for c in row)) for row in COEFFICIENTS)
PENALTIES = dict(full=FULL,varied=FULL,diagonal=FULL,hard=FULL,
                 table=tuple(schedule()['table']),
                 task=tuple(LayerPenalty(p.network,p.neuron,0.,0.) for p in FULL),
                 feature=tuple(LayerPenalty(0.,0.,p.row,p.entry) for p in FULL),
                 none=tuple(LayerPenalty(0.,0.,0.,0.) for p in FULL))


def config(seed,arm):
    diagonal = arm=='diagonal'
    return dict(init=seed if arm=='varied' else START,epochs=EPOCHS,batch=BATCH,
                rates=list(RATES),sd=list(SD),alpha=0. if arm=='hard' else ALPHA,
                modes=['diagonal']*4 if diagonal else list(MODES),
                exponent=[0.]*4 if diagonal else list(EXPONENT),
                penalties=[asdict(p) for p in PENALTIES[arm]])


@torch.no_grad()
def initialize(init,sd,exponent):
    """One common direction per neuron. Task-specific magnitudes are learned freely."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(init)
        net = SoftSharingMLP(54,7)
        gains = []
        for j,w in enumerate(net.weights):
            w[1:].copy_(w[:1].clone().expand_as(w[1:]))
            if j<3:
                net.biases[j].fill_((.1,.05,0.)[j])
                g = (torch.randn(*w.shape[:2],1)*sd[j]).exp().clip(.05,5.)
                g /= g.square().mean().sqrt()
                w.mul_(g)
                gains.append(g.pow(exponent[j]) if exponent[j] else None)
            else:
                gains.append(None)
    return net,gains


def fit(views,labels,teacher,seed,arm='full'):
    return _fit(views,labels,teacher,seed,config(seed,arm))


def _fit(views,labels,teacher,seed,settings,*,initializer=initialize):
    n = len(labels)
    x = torch.as_tensor(views,dtype=torch.float32)
    soft = torch.as_tensor(teacher,dtype=torch.float32)
    y = np.asarray(labels)
    if (x.shape!=(7,n,54) or not x.isfinite().all() or y.shape!=(n,)
            or not np.issubdtype(y.dtype,np.integer) or not np.array_equal(np.unique(y),np.arange(7))
            or soft.shape!=(n,7) or not (soft>=0).all()
            or not torch.allclose(soft.sum(1),torch.ones(n))):
        raise ValueError('Expected seven finite aligned views, labels and probability targets')
    target = F.one_hot(torch.as_tensor(y).long(),7).float()
    counts = target.sum(0)
    weight = ((n-counts)/counts).sqrt()
    alpha = settings['alpha']
    target = (1-alpha)*target+alpha*soft
    net,gains = initializer(settings['init'],settings['sd'],settings['exponent'])
    if 'scale' in settings:
        # LeakyReLU is positively homogeneous. Scale each hidden bias by
        # the cumulative factor, so initial outputs are unchanged.
        cumulative = 1.
        with torch.no_grad():
            for w,b,s in zip(net.weights,net.biases,settings['scale']):
                w.mul_(s)
                cumulative *= s
                b.mul_(cumulative)
    initial = inspect(net)
    penalties = [LayerPenalty(**p) for p in settings['penalties']]
    opt = BlockAdam(net,penalties,settings['rates'],settings['modes'],gains)
    order = torch.Generator().manual_seed(seed)
    for _ in range(settings['epochs']):
        for ix in torch.randperm(n,generator=order).split(settings['batch']):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(x[:,ix]),target[ix],pos_weight=weight)
            loss.backward()
            opt.step()
    return net.eval(),weight,initial


class Predictor:
    """CPU inference with training-only reference rows and optional prevalence adjustment."""
    def __init__(self,mapping,net,weight,prior):
        self.mapping,self.packed = mapping,pack(net)
        self.weight,self.prior = weight,prior

    @classmethod
    def train(cls,x,y,seed=11101,*,target_counts=None):
        mapping,views,soft = TerrainEvidence.fit_transform(x,y)
        prior = torch.zeros(7) if target_counts is None else prior_shift(target_counts,np.bincount(y))
        net,weight,_ = fit(views,y,soft,seed)
        return cls(mapping,net,weight,prior)

    @torch.inference_mode()
    def predict_proba(self,x,*,chunk=512):
        x = np.asarray(x)
        if x.ndim!=2 or x.shape[1]!=54 or not isinstance(chunk,int) or chunk<1:
            raise ValueError('Expected a 54-column matrix and a positive chunk size')
        pred = np.empty((len(x),7),dtype=np.float32)
        for i in range(0,len(x),chunk):
            a,_ = self.mapping.transform(x[i:i+chunk])
            z = normalized(self.packed(torch.from_numpy(a)),self.weight,self.prior)
            pred[i:i+chunk] = (z-np.log(2.)).exp().numpy()
        return pred


def records(x,y,seed,design,*,dev=False):
    tr,va,te = sample(x,y,seed,design)
    ix = va if dev else te
    counts = np.bincount(y[tr])
    val_counts = np.bincount(y[va])
    prior = torch.zeros(7) if design=='natural' else prior_shift(val_counts,counts)
    t,u = perf_counter(),process_time()
    mapping,train,teacher = TerrainEvidence.fit_transform(x[tr],y[tr])
    feature_time,feature_cpu = perf_counter()-t,process_time()-u
    query,base = mapping.transform(x[ix])
    control = scores(y[ix],np.log(2*softmax(np.log(base)+prior.numpy(),axis=1)))
    for arm in PENALTIES if not dev and seed in SEEDS[:5] else ('full',):
        t,u = perf_counter(),process_time()
        net,weight,initial = fit(train,y[tr],teacher,seed,arm)
        fit_time,fit_cpu = perf_counter()-t,process_time()-u
        stats = report(net,query,y[ix],weight,prior)
        yield dict(seed=seed,design=design,arm=arm,split='validation' if dev else 'test',
                   config=config(seed,arm),counts=counts.tolist(),val_counts=val_counts.tolist(),
                   eval_counts=np.bincount(y[ix]).tolist(),prior=prior.tolist(),initial=initial,
                   feature_seconds=feature_time,feature_cpu=feature_cpu,
                   fit_seconds=fit_time,fit_cpu=fit_cpu,teacher=control,**stats)


def run(data_dir,out,designs=DESIGNS,dev=False):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(data_dir/'cover.npz') as data:
        x,y = data['X'],data['y']
    for design in designs:
        tag = '_dev' if dev else ''
        with (out/f'v7_cover_{design}{tag}.jsonl').open('w') as stream:
            for seed in DEV if dev else SEEDS:
                for row in records(x,y,seed,design,dev=dev):
                    print(json.dumps(row,allow_nan=False),file=stream,flush=True)
                    print(design,seed,row['arm'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('runs/v7'))
    p.add_argument('--designs',nargs='+',choices=DESIGNS,default=DESIGNS)
    p.add_argument('--dev',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir,args.out,args.designs,args.dev)
