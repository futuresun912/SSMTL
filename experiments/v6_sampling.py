"""Training sample design experiments on COVER. Holdouts always follow natural prevalence."""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from .v5_cover import draw, SCALES, previous
from .v2_summary import save

DEV = tuple(range(9101,9113))
DESIGNS = ('natural','sqrt','strat0.5','strat0.8','classrand','classmed','divmed')
POOL = 24000


def representatives(z, indices, number, rng, *, center=True):
    """Split along the highest variance axis, allocating near-equal mass to each leaf."""
    if number < 1 or number > len(indices):
        raise ValueError('Not enough candidates for the requested number of representatives')
    order = np.asarray(indices).copy()
    stack = [(0,len(order),number)]
    selected = []
    while stack:
        s,t,m = stack.pop()
        ids = order[s:t]
        if m == 1:
            if center:
                a = z[ids]
                pick = ids[((a-a.mean(0))**2).sum(1).argmin()]
            else:
                pick = rng.choice(ids)
            selected.append(pick)
            continue
        a = z[ids]
        col = a[:,np.var(a,axis=0).argmax()]
        left = m//2
        cut = int(round((t-s)*left/m))
        order[s:t] = ids[np.argpartition(col,cut)]
        stack.extend([(s+cut,t,m-left),(s,s+cut,left)])
    return np.array(selected)


def terrain(x):
    """Use common physical scales, irrespective of class, for recursive partitioning."""
    x = np.asarray(x, dtype=float)
    cont = x[:,[0,3,4,5,9,6,7,8,2]]*np.array([10,2,3,1,1,4,4,4,7])
    return np.column_stack([cont,x[:,10:14]*3500,x[:,14:]*650])


def pool_indices(n, va, te, seed):
    allowed = np.ones(n,dtype=bool)
    allowed[va] = allowed[te] = False
    rng = np.random.default_rng(seed)
    return rng.choice(np.flatnonzero(allowed),POOL,replace=False)


def sample(x,y,seed,design):
    if design not in DESIGNS:
        raise ValueError('Unknown sampling design')
    if design in ('natural','sqrt'):
        return draw(y,seed,design)
    tr,va,te = draw(y,seed,'natural')
    ix = pool_indices(len(y),va,te,seed)
    raw = x[ix].astype(float)
    z = terrain(raw)
    rng = np.random.default_rng(seed)
    if design.startswith('class'):
        # These two arms need class membership for the entire sampling frame.
        p = np.sqrt(np.bincount(y[tr]))
        quota = np.rint(len(tr)*p/p.sum()).astype(int)
        quota[p.argmax()] += len(tr)-quota.sum()
        labels = y[ix]
        sel = np.concatenate([representatives(z,np.flatnonzero(labels==i),q,rng,
                                               center=(design=='classmed'))
                              for i,q in enumerate(quota)])
    elif design.startswith('strat'):
        bins = (raw[:,0]//150).astype(int)
        key = raw[:,10:14].argmax(1)*2000 + raw[:,14:].argmax(1)*40 + bins
        prob = np.bincount(key)[key]**(-float(design[5:]))
        sel = rng.choice(len(ix),len(tr),replace=False,p=prob/prob.sum())
    else:
        sel = representatives(z,np.arange(len(ix)),len(tr),rng)
    return rng.permutation(ix[sel]),va,te


def normalize(p):
    return p/p.sum(axis=-1,keepdims=True)


def proxy(x,y,tr,va,seed):
    """Cheap validation proxy. Never used for final network evaluation."""
    train, val = x[tr].astype(float), x[va].astype(float)
    target = np.eye(7)[y[tr]]
    truth = np.eye(7)[y[va]]
    counts = truth.sum(0)
    if not target.sum(0).min():
        return -1., -1., np.zeros(7)
    prior = normalize(np.bincount(y[va]))/normalize(np.bincount(y[tr]))

    def auc(probs):
        score = normalize(np.mean(probs,axis=0)*prior)
        ranks = rankdata(score,axis=0)
        return ((ranks*truth).sum(0)-counts*(counts+1)/2)/(counts*(len(val)-counts))

    probs = []
    for scale in SCALES:
        d = previous._distance(previous._terrain(val,scale),previous._terrain(train,scale),scale)
        probs.append(normalize(((1+d/600.)**-6)@target))
    local = auc(probs)
    for kind in (ExtraTreesClassifier,RandomForestClassifier):
        f = kind(n_estimators=40,random_state=seed,max_features=.5,n_jobs=1,bootstrap=True)
        probs.append(f.fit(train,y[tr]).predict_proba(val))
    mixed = auc(probs)
    return local.mean(), mixed.mean(), mixed


def develop(x,y):
    for seed in DEV:
        for design in DESIGNS:
            tr,va,_ = sample(x,y,seed,design)
            a,b,by_class = proxy(x,y,tr,va,seed)
            yield dict(seed=seed,design=design,local_auc=round(a,6),proxy_auc=round(b,6),
                       **{f'auc_{i+1}':v for i,v in enumerate(np.round(by_class,5))},
                       **{f'n_{i+1}':v for i,v in enumerate(np.bincount(y[tr],minlength=7))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v6'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with np.load(args.data_dir/'cover.npz') as data:
        save(args.out/'v6_sampling_dev.csv',list(develop(data['X'],data['y'])))
