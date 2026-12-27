"""COVER evidence with regional searches and a regularized Student t discriminant."""
import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.lapack import dtrtri
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from .v4_cover import _raw, _terrain
from .v5_cover import SCALES
from .v7_map import _check, _city, _codes, _drainage, _normalize, _physical


def physical(x):
    return np.column_stack((_physical(x),x[:,0]-x[:,4],x[:,4]))


def factors(n,sums,outer):
    center = sums/n[...,None]
    scatter = outer - center[...,None]*sums[...,None,:]
    sample = scatter/np.maximum(n-1,1.)[...,None,None]
    eye = np.eye(sample.shape[-1])
    cov = .5*sample + eye*(.5*sample+.04)
    L = np.linalg.cholesky(cov)
    return center,L,np.log(L.diagonal(axis1=-2,axis2=-1)).sum(-1)


class Student:
    """Nine-dimensional t score with nine degrees of freedom."""
    def __init__(self,x,target):
        self.scaler = StandardScaler().fit(physical(x))
        z = self.scaler.transform(physical(x))
        self.count = target.sum(0)
        self.sums = target.T@z
        self.outer = np.einsum('ik,ij,il->kjl',target,z,z,optimize=True)
        self.freq = (x[:,10:14].T@target,x[:,14:].T@target)
        self.center,L,self.logdet = factors(self.count,self.sums,self.outer)
        self.whiten = np.linalg.solve(L.transpose(0,2,1),np.broadcast_to(np.eye(9),L.shape))

    def logits(self,x,area,soil,exclude=None):
        z = (physical(x)-self.scaler.mean_)/self.scaler.scale_
        d = (z[None,:,:]-self.center[:,None,:])@self.whiten
        kernel = -9*np.log1p(np.einsum('knd,knd->nk',d,d)/9)-self.logdet
        n = np.broadcast_to(self.count,(len(x),7))
        if exclude is not None:
            n = n-exclude
            rows = np.arange(len(x))
            k = exclude.argmax(1)
            center,L,logdet = factors(n[rows,k],self.sums[k]-z,
                                       self.outer[k]-z[:,:,None]*z[:,None,:])
            d = np.linalg.solve(L,(z-center)[...,None])[...,0]
            kernel[rows,k] = -9*np.log1p(np.einsum('nd,nd->n',d,d)/9)-logdet
        prior = _normalize(n)
        out = np.log(prior)+kernel
        for code,hist,pseudo,power in zip((area,soil),self.freq,(10.,5.),(1.,.75)):
            counts = hist[code]
            if exclude is not None:
                counts -= exclude
            out += power*np.log(_normalize(counts+pseudo*prior)/prior)
        return out,prior


def ridge(distance,target):
    """Exponential kernel ridge and training predictions excluding each row.

    K = LL'. diag(K^-1) consists of squared column norms of L^-1.
    Form only the triangular inverse, then multiply by the seven responses.
    """
    gram = np.exp(-distance/2400.)
    np.fill_diagonal(gram,1.06)
    L = cholesky(gram,lower=True,check_finite=False,overwrite_a=True)
    B,info = dtrtri(L,lower=1,overwrite_c=1)
    if info:
        raise np.linalg.LinAlgError('Regional triangular solve failed')
    diag = np.einsum('ij,ij->j',B,B)
    coef = B.T@(B@target)
    return target-coef/diag[:,None],coef


def channels(probs):
    p = np.stack(probs,axis=-1)
    other = p.sum(1,keepdims=True)-p
    z = np.stack((p,np.sqrt(p),np.log(p+1.e-5),np.log(other+1.e-5),
                  p-p.max(1,keepdims=True),p/(p+.08),p*p),axis=-1)
    return z.reshape(len(p),7,42)


class Terrain:
    """The same fitted object computes all future views without retaining query data."""
    @classmethod
    def fit_transform(cls,x,y):
        x,y = np.asarray(x,dtype=float),np.asarray(y)
        _check(x)
        if (y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer)
                or not np.array_equal(np.unique(y),np.arange(7))
                or np.bincount(y.astype(np.int64)).min()<2):
            raise ValueError('Require two or more rows per class with integer labels 0 through 6')
        model = cls()
        target = np.eye(7)[y]
        model.disc = Student(x,target)
        model.regions = {}
        model.context = StandardScaler().fit(_raw(x))
        views,teacher = model._project(x,target)
        return model,views,teacher

    def _evidence(self,x,exclude):
        training = exclude is not None
        area,soil = _codes(x)
        robust,prior = self.disc.logits(x,area,soil,exclude)
        # Unseen regions use global prior votes and a zero regional ridge score.
        votes = [prior.copy() for _ in range(4)]
        response = np.zeros_like(prior)
        for region in np.unique(area):
            ix = np.flatnonzero(area==region)
            if not training and region not in self.regions:
                continue
            a = x[ix]
            cols = [np.ascontiguousarray(_terrain(a,s)[0]) for s in SCALES]
            cols.extend((_city(a),np.ascontiguousarray(_drainage(a)[:,:-40])))
            if training:
                refs,codes,target = cols,soil[ix],exclude[ix]
            else:
                refs,codes,target,coef = self.regions[region]
            mismatch = soil[ix,None]!=codes
            for j,(z,ref) in enumerate(zip(cols,refs)):
                metric = 'cityblock' if j==3 else 'sqeuclidean'
                d = squareform(pdist(z,metric)) if training else cdist(z,ref,metric)
                if j==3:
                    d += 700*mismatch
                else:
                    factor = SCALES[j][6] if j<3 else 350.
                    d += (2*factor**2)*mismatch
                    np.sqrt(d,out=d)
                if j==4:
                    if training:
                        response[ix],coef = ridge(d,target)
                        self.regions[region] = refs,codes,target,coef
                    else:
                        response[ix] = np.exp(-d/2400.)@coef
                    continue
                if training:
                    np.fill_diagonal(d,np.inf)
                w = 1./(1.+d/(1560. if j==3 else 600.))
                cube = w*w*w
                mass = (cube*cube*cube if j==3 else cube*cube)@target
                votes[j][ix] = _normalize(mass+.0001*prior[ix])
        local = .45*np.log(np.mean(votes[:3],axis=0))+.4*np.log(votes[3])
        return votes,local+.23*robust+1.2*response,response

    def _project(self,x,exclude=None):
        votes,score,response = self._evidence(x,exclude)
        teacher = softmax(.75*score,axis=1)
        evidence = channels([*votes,teacher,softmax(5*response,axis=1)])
        if exclude is not None:
            self.mean = evidence.mean(0)
            self.sd = evidence.std(0).clip(min=1.e-5)
        z = ((evidence-self.mean)/self.sd).clip(-5.,5.)
        raw = (_raw(x)-self.context.mean_)/self.context.scale_
        context = np.broadcast_to(raw[:,None],(len(x),7,12))
        views = np.concatenate((z,.25*context),axis=2).transpose(1,0,2)
        return views.astype(np.float32),teacher

    def transform(self,x):
        x = np.asarray(x,dtype=float)
        _check(x)
        return self._project(x)
