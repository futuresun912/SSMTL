"""Cached V8 COVER inference and a direct timing comparison with cached V7."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import torch

from .v2_summary import read, save
from .v4_cover import _raw
from .v5_cover import SCALES
from .v7_map import _check, _codes, _normalize
from .v8_cover import Predictor
from .v8_speed import benchmark, ratios
from .v8_terrain import channels, physical

# All distances share nine continuous coordinates. The fourth and fifth
# distances include estimated water elevation as a tenth coordinate.
_COLUMNS = [0, 3, 4, 5, 9, 6, 7, 8, 2]
_SCALES = np.array([[e, h, v, road, fire, sun, sun, sun, slope]
                    for e, h, v, sun, slope, _, _, road, fire in SCALES])
_CITY = np.array([10., 5., 1., 2., 1., .3, 2., 2., 2., 4.])
_RIDGE = np.array([6., 1., 1., 1., 1., 1.5, 1.5, 1.5, 4., 5.])
_SOIL = [2*s[6]**2 for s in SCALES] + [700., 2*350.**2]
_EUCLIDEAN = np.vstack((np.pad(_SCALES, ((0, 0), (0, 1))), _RIDGE)).T**2
_ONE_CITY = _CITY[[0, 2, 3, 4, 5, 6, 7, 8, 9, 1]]
_ONE_SOIL = np.array([*_SOIL[:3], _SOIL[-1]])


def _softmax(logits):
    return _normalize(np.exp(logits-logits.max(1, keepdims=True)))


class _Cache:
    """Only immutable training statistics and references survive a call."""
    def __init__(self, mapping):
        self.source = mapping
        disc = mapping.disc
        prior = disc.count/disc.count.sum()
        self.prior = prior
        self.pseudo = .0001*prior
        a, b = [power*np.log(_normalize(hist+pseudo*prior)/prior)
                for hist, pseudo, power in zip(disc.freq, (10., 5.), (1., .75))]
        self.intercept = np.log(prior)-disc.logdet+a[:, None, :]+b[None, :, :]

        self.points = {key: refs[-1]/_RIDGE for key, (refs, *_) in mapping.regions.items()}

    def _logits(self, x, area, soil):
        disc = self.source.disc
        z = (physical(x)-disc.scaler.mean_)/disc.scaler.scale_
        diff = (z[None]-disc.center[:, None])@disc.whiten
        return self.intercept[area, soil]-9*np.log1p(np.einsum('knd,knd->nk', diff, diff)/9)

    def _one(self, x, key, soil):
        # One residual matrix suffices for all five distances to the region.
        _, codes, target, coef = self.source.regions[key]
        z = np.empty(10)
        z[:9] = x[0, _COLUMNS]
        z[-1] = x[0, 0]-x[0, 4]
        delta = z-self.points[key]
        mismatch = soil != codes
        d = np.sqrt((delta*delta)@_EUCLIDEAN + mismatch[:, None]*_ONE_SOIL)
        response = np.exp(-d[:, 3:4].T/2400.)@coef
        d[:, :3] /= 600.
        d[:, 3] = (np.abs(delta)@_ONE_CITY+700*mismatch)/1560.
        w = 1./(1.+d)
        cube = w*w*w
        w = cube*cube
        w[:, 3] *= cube[:, 3]
        return _normalize(w.T@target+self.pseudo)[:, None, :], response

    def _regional(self, x, area, soil):
        if len(x) == 1 and area[0] in self.source.regions:
            return self._one(x, area[0], soil[0])
        votes = np.empty((4, len(x), 7))
        response = np.zeros((len(x), 7))
        # Transform all continuous features once, before splitting by region.
        raw = x[:, _COLUMNS]
        elevation = x[:, 0]-x[:, 4]
        local = raw[None]*_SCALES[:, None, :]
        city = np.column_stack((x[:, 0], elevation, raw[:, 1:]))*_CITY
        water = np.column_stack((raw, elevation))*_RIDGE
        for key in np.unique(area):
            rows = np.flatnonzero(area == key)
            if key not in self.source.regions:
                votes[:, rows] = self.prior
                continue
            refs, codes, target, coef = self.source.regions[key]
            mismatch = soil[rows, None] != codes
            for j, (q, ref) in enumerate(zip((*local, city, water), refs)):
                d = cdist(q[rows], ref, 'cityblock' if j == 3 else 'sqeuclidean')
                d += _SOIL[j]*mismatch
                if j != 3:
                    np.sqrt(d, out=d)
                if j == 4:
                    response[rows] = np.exp(-d/2400.)@coef
                else:
                    w = 1./(1.+d/(1560. if j == 3 else 600.))
                    cube = w*w*w
                    mass = (cube*cube*cube if j == 3 else cube*cube)@target
                    votes[j, rows] = _normalize(mass+self.pseudo)
        return votes, response

    def transform(self, x):
        x = np.asarray(x, dtype=float)
        _check(x)
        area, soil = _codes(x)
        robust = self._logits(x, area, soil)
        votes, response = self._regional(x, area, soil)
        local = .45*np.log(votes[:3].sum(0)/3)+.4*np.log(votes[3])
        teacher = _softmax(.75*(local+.23*robust+1.2*response))
        evidence = channels([*votes, teacher, _softmax(5*response)])
        m = self.source
        raw = (_raw(x)-m.context.mean_)/m.context.scale_
        views = np.empty((len(x), 7, 54), dtype=np.float32)
        views[:, :, :42] = ((evidence-m.mean)/m.sd).clip(-5., 5.)
        views[:, :, 42:] = .25*raw[:, None]
        return views.transpose(1, 0, 2), teacher


class FastPredictor(Predictor):
    """Use inherited training and prediction with cached V8 query statistics."""
    def __init__(self, mapping, net, weight, prior):
        super().__init__(_Cache(mapping), net, weight, prior)
        self._prepare()

    def _prepare(self):
        self.layers = [(getattr(self.packed, f'w{i}').numpy().swapaxes(1, 2),
                        getattr(self.packed, f'b{i}').numpy()) for i in range(self.packed.depth)]
        self.log_weight = self.weight.log().numpy()

    def predict_proba(self, x, *, chunk=512):
        x = np.asarray(x)
        if x.shape != (1, 54) or not isinstance(chunk, int) or chunk < 1:
            return super().predict_proba(x, chunk=chunk)
        # For an individual query avoid tensor dispatch. These arrays share
        # the packed CPU buffers, with the same .01 negative slope.
        a, _ = self.mapping.transform(x)
        for i, (w, b) in enumerate(self.layers):
            if i:
                a = np.where(a < 0, .01*a, a)
            a = a@w+b
        return _softmax(self.prior.numpy()-np.logaddexp(0., self.log_weight-a[:, :, 0].T))

    @classmethod
    def from_predictor(cls, predictor):
        """Reuse a V8 fitted predictor without another fit. Treat both as read-only."""
        if isinstance(predictor, cls):
            return predictor
        if not isinstance(predictor, Predictor):
            raise TypeError('Expected a fitted V8 predictor')
        obj = cls.__new__(cls)
        obj.mapping = _Cache(predictor.mapping)
        obj.packed = predictor.packed
        obj.weight, obj.prior = predictor.weight, predictor.prior
        obj._prepare()
        return obj


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v8'))
    p.add_argument('--summary', action='store_true')
    args = p.parse_args()
    path = args.out/'v8_fast.csv'
    torch.set_num_threads(1)
    if not args.summary:
        args.out.mkdir(exist_ok=True, parents=True)
        with threadpool_limits(limits=1), np.load(args.data_dir/'cover.npz') as source:
            rows = list(benchmark(source['X'], source['y'], predictor=FastPredictor))
            ratios(rows)
            save(path, rows)
    for row in ratios(read(path)):
        print(row)
