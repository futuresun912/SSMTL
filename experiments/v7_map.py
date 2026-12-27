"""Training-only terrain evidence with leave-one-out channels and no tree ensemble."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from .v4_cover import _raw, _validate, _fit_ridge, _terrain, _distance
from .v5_cover import SCALES, evidence_channels


def _check(x):
    _validate(x)
    if (x[:,[3,5,9]]<0).any():
        raise ValueError('COVER horizontal distances must be nonnegative')


def _physical(x):
    return np.column_stack((x[:,0],np.sqrt(x[:,3]),np.sqrt(x[:,5]),
                            np.sqrt(x[:,9]),x[:,2],x[:,6:8]))


def _city(x):
    z = np.column_stack((x[:,0],x[:,0]-x[:,4],x[:,3:6],x[:,9],x[:,6:9],x[:,2]))
    return z*np.array([10,5,1,2,1,.3,2,2,2,4])


def _drainage(x):
    return np.column_stack((x[:,[0,3,4,5,9,6,7,8,2]]*[6,1,1,1,1,1.5,1.5,1.5,4],
                            (x[:,0]-x[:,4])*5,x[:,14:]*350))


def _codes(x):
    return x[:,10:14].argmax(1),x[:,14:].argmax(1)


def _normalize(x):
    return x/x.sum(1,keepdims=True)


class Discriminant:
    """Gaussian and categorical class evidence with vectorized self-exclusion."""
    def __init__(self,x,target):
        self.scaler = StandardScaler().fit(_physical(x))
        z = self.scaler.transform(_physical(x))
        self.count = target.sum(0)
        self.sums = target.T@z
        self.outer = np.einsum('ik,ij,il->kjl',target,z,z,optimize=True)
        self.freq = [a.T@target for a in (x[:,10:14],x[:,14:])]

    @staticmethod
    def _logpdf(z,n,s,o):
        mean = s/n[...,None]
        outer = mean[...,None]*mean[...,None,:]
        cov = (o-n[...,None,None]*outer)/(n[...,None,None]-1).clip(min=1.)
        eye = np.eye(z.shape[1])
        cov = .7*cov + eye*(.3*cov+.04)
        d = z-mean
        t = np.einsum('ij,ij->i', d, np.linalg.solve(cov,d[...,None])[...,0])
        return -.5*(t+np.linalg.slogdet(cov)[1])

    def logits(self,x,exclude=None):
        z = self.scaler.transform(_physical(x))
        n = np.broadcast_to(self.count,(len(x),7))
        if exclude is not None:
            n = n-exclude
        prior = _normalize(n)
        out = np.log(prior)
        for code,hist,pseudo,exponent in zip(_codes(x),self.freq,(10.,5.),(1.,.75)):
            counts = hist[code]
            if exclude is not None:
                counts -= exclude
            q = _normalize(counts+pseudo*prior)
            out += exponent*np.log(q/prior)
        for k,(total,s,o) in enumerate(zip(self.count,self.sums,self.outer)):
            col = self._logpdf(z,total,s,o)
            if exclude is not None:
                idx = exclude[:,k].astype(bool)
                a = z[idx]
                col[idx] = self._logpdf(a,n[idx,k],s-a,o-a[:,:,None]*a[:,None,:])
            out[:,k] += col
        return out


class TerrainEvidence:
    """Return seven aligned 54-column views. Only a fitted training set supplies labels."""
    @classmethod
    def fit_transform(cls,x,y):
        x,y = np.asarray(x,dtype=float),np.asarray(y)
        _check(x)
        if (y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer)
                or not np.array_equal(np.unique(y),np.arange(7)) or np.bincount(y).min()<2):
            raise ValueError('Need two or more training observations in each of seven classes')
        model = cls()
        model.target = np.eye(7)[y]
        model.codes = _codes(x)
        model.city = _city(x)
        model.refs = [_terrain(x,s) for s in SCALES]
        model.disc = Discriminant(x,model.target)
        model.ridge = {}
        views,teacher = model._project(x,True)
        return model,views,teacher

    def _regional(self,x,training):
        response = np.zeros((len(x),7))
        h = _drainage(x)
        area,_ = _codes(x)
        for j in np.unique(area):
            mask = area==j
            z = h[mask]
            if training:
                d = cdist(z,z)
                v,c = _fit_ridge(d,self.target[mask],2400.,.06)
                self.ridge[j] = z,c
            elif j in self.ridge:
                ref,c = self.ridge[j]
                v = np.exp(-cdist(z,ref)/2400.)@c
            else:
                continue
            response[mask] = v
        return response

    def _project(self,x,training):
        def local(d,radius,power):
            if training:
                np.fill_diagonal(d,np.inf)
            return _normalize((1+d/radius)**(-power)@self.target)

        probs = [local(_distance(_terrain(x,s),ref,s),600.,6)
                 for s,ref in zip(SCALES,self.refs)]
        a = np.mean(probs,axis=0)
        d = cdist(_city(x),self.city,'cityblock')
        for i,j,factor in zip(_codes(x),self.codes,(10000.,700.)):
            d += factor*(i[:,None]!=j[None,:])
        b = local(d,1560.,9)
        c = self.disc.logits(x,self.target if training else None)
        r = self._regional(x,training)
        mix = softmax(.45*np.log(a)+.4*np.log(b)+.15*c+1.2*r,axis=1)
        # Three terrain neighborhoods, one Manhattan neighborhood, pooled evidence and ridge.
        features = evidence_channels(probs,[b,mix],r)
        raw = _raw(x)
        if training:
            self.context = StandardScaler().fit(raw)
            self.mean = features.mean(0)
            self.sd = features.std(0).clip(min=1.e-5)
        z = ((features-self.mean)/self.sd).clip(-5.,5.)
        context = np.broadcast_to(self.context.transform(raw)[:,None],(len(x),7,12))
        views = np.concatenate((z,.25*context),axis=2).transpose(1,0,2).astype(np.float32)
        return views,mix

    def transform(self,query):
        x = np.asarray(query,dtype=float)
        _check(x)
        return self._project(x,False)
