"""Fit once, predict new raw COVER rows with cached feature transforms and packed networks."""
import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from ssmtl.compact import pack
from ssmtl.forest import ForestTable
from .v2_summary import save
from .v5_cover import (SCALES, previous, fit_forests, evidence_channels, prior_shift,
                       normalized, draw)
from .v6_cover import fit


class EvidenceMap:
    """Fitted COVER feature map with leave-one-out and out-of-bag training channels."""
    @classmethod
    def build(cls, train, labels, seed, trees=128):
        x = np.asarray(train, dtype=float)
        y = np.asarray(labels)
        previous._validate(x)
        if (y.shape != (len(x),) or not np.issubdtype(y.dtype,np.integer)
                or not np.array_equal(np.unique(y),np.arange(7)) or np.bincount(y).min()<2):
            raise ValueError('Expected at least two examples of each COVER class')
        m = cls()
        m.targets = np.eye(7)[y]
        m.refs = [previous._terrain(x,s) for s in SCALES]
        m.forests = tuple(fit_forests(x,y,seed,trees))
        m.tables = tuple(ForestTable(f) for f in m.forests)
        features = m._views(x, training=True)
        return m,features

    def _views(self, x, *, training=False, fast=True):
        local = []
        for i,(s,ref) in enumerate(zip(SCALES,self.refs)):
            d = previous._distance(previous._terrain(x,s),ref,s)
            if i==0:
                if training:
                    ridge,self.coef = previous._fit_ridge(d,self.targets,2100.,.07)
                else:
                    ridge = np.exp(-d/2100.) @ self.coef
            if training:
                np.fill_diagonal(d,np.inf)
            mass = (1+d/600.)**-6 @ self.targets
            local.append(mass/mass.sum(1,keepdims=True))

        if training:
            # Reuse leave-one-out votes before evidence standardization.
            self.neighbor_targets = torch.from_numpy(np.mean(local,axis=0)).float()
            forests = [f.oob_decision_function_ for f in self.forests]
        else:
            sources = self.tables if fast else self.forests
            forests = [f.predict_proba(x) for f in sources]
        a = evidence_channels(local,forests,ridge)
        raw = previous._raw(x)
        if training:
            self.mean = a.mean(0)
            self.sd = a.std(0).clip(min=1e-5)
            self.standardize = StandardScaler().fit(raw)
        z = ((a-self.mean)/self.sd).clip(-5.,5.)
        context = np.broadcast_to(self.standardize.transform(raw)[:,None],(len(x),7,12))
        return np.concatenate((z,.35*context),axis=2).transpose(1,0,2).astype(np.float32)

    def views(self, query, *, fast=True):
        x = np.asarray(query,dtype=float)
        previous._validate(x)
        return self._views(x,fast=fast)


class CoverPredictor:
    """Fitted CPU model. Retains the reference implementation for benchmarking."""
    def __init__(self, mapping, net, weight, prior):
        self.mapping, self.net = mapping, net.eval()
        self.packed = pack(net)
        self.weight, self.prior = weight,prior

    @classmethod
    def train(cls, x, y, xv, yv, seed=9001, *, correct_prior=False, policy='joint',
              smoothing=False):
        """Use raw [n,54] arrays. Enable prior correction for altered training prevalence."""
        if policy not in ('fixed','validation','joint'):
            raise ValueError('Unknown policy')
        yv = np.asarray(yv)
        if (yv.shape != (len(xv),) or not np.issubdtype(yv.dtype,np.integer)
                or not np.array_equal(np.unique(yv),np.arange(7))):
            raise ValueError('Validation labels must span classes 0 through 6')
        mapping,train = EvidenceMap.build(x,y,seed)
        val = mapping.views(xv)
        prior = prior_shift(np.bincount(yv),np.bincount(y)) if correct_prior else torch.zeros(7)
        teacher = mapping.neighbor_targets if smoothing else None
        net,w,_,_,choices,states = fit(train,y,val,yv,seed,'full',prior,teacher=teacher)
        del mapping.neighbor_targets
        net.load_state_dict(states[choices[policy]])
        return cls(mapping,net,w,prior)

    @torch.inference_mode()
    def predict_proba(self, query, *, chunk=512, fast=True):
        """Return seven normalized probabilities, in class order 0 through 6."""
        x = np.asarray(query)
        if not isinstance(chunk,int) or chunk<1 or x.ndim!=2 or x.shape[1]!=54:
            raise ValueError('Expected a positive chunk size and a 54-column matrix')
        out = np.empty((len(x),7),dtype=np.float32)
        for i in range(0,len(x),chunk):
            block = x[i:i+chunk]
            # The tree table removes Python dispatch cost on small queries.
            z = self.mapping.views(block,fast=fast and len(block)<=64)
            net = self.packed if fast else self.net
            scores = normalized(net(torch.as_tensor(z)),self.weight,self.prior)
            out[i:i+chunk] = (scores-np.log(2.)).exp().numpy()
        return out


def benchmark(x,y,seeds=(9001,9002,9003),reps=5):
    for seed in seeds:
        tr,va,te = draw(y,seed,'natural')
        estimator = CoverPredictor.train(x[tr],y[tr],x[va],y[va],seed)
        for n in (1,32,400):
            batch = x[te[:n]]
            a,b = [estimator.predict_proba(batch,fast=flag) for flag in (False,True)]
            err = float(np.max(np.abs(a-b)))
            if err > 2.e-6:
                raise ValueError('Optimized probabilities differ from reference')
            for i in range(reps):
                row = dict(seed=seed,n=n,repeat=i,max_error=err)
                for flag in (i%2,1-i%2):
                    prefix = 'fast' if flag else 'reference'
                    t,u = perf_counter(),process_time()
                    estimator.predict_proba(batch,fast=flag)
                    row[prefix+'_cpu'] = process_time()-u
                    row[prefix+'_wall'] = perf_counter()-t
                yield row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/v6'))
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    with np.load(args.data_dir/'cover.npz') as f:
        save(args.out/'v6_inference.csv',list(benchmark(f['X'],f['y'])))
