"""Optional faster inference for fitted V7 COVER models. Only training constants are cached."""
import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from .v2_summary import read, save, values
from .v4_cover import _raw, _terrain
from .v5_cover import draw, SCALES
from .v7_benchmark import SEEDS, SIZES, REPEATS, TOL, verify
from .v7_cover import Predictor
from .v7_map import _check, _city, _codes, _drainage, _normalize, _physical


class _Evidence:
    """Query-only evaluation of a fitted TerrainEvidence map."""
    def __init__(self, mapping):
        self.mapping = mapping
        disc = mapping.disc
        n = disc.count[:, None, None]
        self.center = disc.sums / disc.count[:, None]
        cov = (disc.outer - n * self.center[:, :, None] * self.center[:, None, :]) / (n-1)
        cov = .7*cov + np.eye(7) * (.3*cov + .04)
        # For C = LL', the quadratic term is ||(x - center)' L^(-T)||².
        chol = np.linalg.cholesky(cov)
        self.whiten = np.linalg.solve(chol.transpose(0, 2, 1), np.broadcast_to(np.eye(7), cov.shape))
        prior = disc.count / disc.count.sum()
        self.intercept = np.log(prior) - np.log(chol.diagonal(axis1=1, axis2=2)).sum(1)
        self.effects = [power*np.log(_normalize(hist + pseudo*prior) / prior)
                        for hist, pseudo, power in zip(disc.freq, (10., 5.), (1., .75))]
        self.refs = [np.ascontiguousarray(ref[0]) for ref in mapping.refs]
        self.ridge = {key: (np.ascontiguousarray(z[:, :-40]), z[:, -40:].argmax(1), coef)
                      for key, (z, coef) in mapping.ridge.items()}

    def _logits(self, x, area, soil):
        scaler = self.mapping.disc.scaler
        z = (_physical(x) - scaler.mean_) / scaler.scale_
        d = (z[None, :, :] - self.center[:, None, :]) @ self.whiten
        return (self.intercept + self.effects[0][area] + self.effects[1][soil]
                - .5*np.einsum('knd,knd->nk', d, d))

    def _regional(self, x, area, soil):
        response = np.zeros((len(x), 7))
        h = _drainage(x)[:, :-40]
        for key in np.unique(area):
            if key in self.ridge:
                ref, codes, coef = self.ridge[key]
                mask = area == key
                d = cdist(h[mask], ref, 'sqeuclidean')
                # The removed soil columns are one-hot, scaled by 350.
                d += (2 * 350**2) * (soil[mask, None] != codes)
                response[mask] = np.exp(np.sqrt(d, out=d)/-2400.) @ coef
        return response

    def transform(self, query):
        x = np.asarray(query, dtype=float)
        _check(x)
        m = self.mapping
        area, soil = _codes(x)
        different_area = area[:, None] != m.codes[0]
        different_soil = soil[:, None] != m.codes[1]
        probs = []
        for ref, scale in zip(self.refs, SCALES):
            d = cdist(_terrain(x, scale)[0], ref, 'sqeuclidean')
            d += (2*scale[5]**2)*different_area
            d += (2*scale[6]**2)*different_soil
            w = 1./(1. + np.sqrt(d, out=d)/600.)
            cube = w*w*w
            probs.append(_normalize((cube*cube) @ m.target))
        a = np.mean(probs, axis=0)
        d = cdist(_city(x), m.city, 'cityblock')
        d += 10000.*different_area
        d += 700.*different_soil
        w = 1./(1. + d/1560.)
        cube = w*w*w
        b = _normalize((cube*cube*cube) @ m.target)
        c = self._logits(x, area, soil)
        r = self._regional(x, area, soil)
        mix = softmax(.45*np.log(a) + .4*np.log(b) + .15*c + 1.2*r, axis=1)
        # Preserve the six groups of seven evidence channels in V5 order.
        p = np.stack((*probs, b, mix, softmax(5*r, axis=1)), axis=-1)
        other = p.sum(1, keepdims=True) - p
        features = np.stack((p, np.sqrt(p), np.log(p+1.e-5), np.log(other+1.e-5),
                             p-p.max(1, keepdims=True), p/(p+.08), p*p), axis=-1)
        z = ((features.reshape(len(x), 7, 42)-m.mean)/m.sd).clip(-5., 5.)
        raw = (_raw(x)-m.context.mean_)/m.context.scale_
        context = np.broadcast_to(raw[:, None], (len(x), 7, 12))
        views = np.concatenate((z, .25*context), axis=2).transpose(1, 0, 2)
        return views.astype(np.float32), mix


class CachedPredictor(Predictor):
    """Identical train and predict_proba APIs. Treat the fitted source as read-only."""
    def __init__(self, mapping, net, weight, prior):
        super().__init__(_Evidence(mapping), net, weight, prior)

    @classmethod
    def from_predictor(cls, source):
        """Share an existing fitted network and add query constants without retraining."""
        if isinstance(source, cls):
            return source
        instance = cls.__new__(cls)
        instance.mapping = _Evidence(source.mapping)
        instance.packed = source.packed
        instance.weight = source.weight
        instance.prior = source.prior
        return instance


def benchmark(x, y):
    for seed in SEEDS:
        tr, _, te = draw(y, seed, 'natural')
        regular = Predictor.train(x[tr], y[tr], seed)
        start = process_time()
        cached = CachedPredictor.from_predictor(regular)
        setup_cpu = process_time() - start
        query = x[te]
        reference = regular.predict_proba(query)
        errors = verify(cached, query, reference)
        for n in SIZES:
            batch = query[:n]
            regular.predict_proba(batch)
            cached.predict_proba(batch)
            for i in range(REPEATS):
                order = [('regular', regular), ('cached', cached)]
                if (seed+i) % 2 == 0:
                    order.reverse()
                row = dict(seed=seed, n=n, repeat=i, first=order[0][0],
                           setup_cpu=setup_cpu, **errors)
                results = []
                for tag, model in order:
                    start, cpu = perf_counter(), process_time()
                    pred = model.predict_proba(batch)
                    row[tag+'_cpu'] = process_time() - cpu
                    row[tag+'_wall'] = perf_counter() - start
                    results.append(pred)
                row['max_error'] = float(np.max(np.abs(results[0]-results[1])))
                yield row
        print('Completed', seed, flush=True)


def ratios(rows):
    expected = {(s, n, i) for s in SEEDS for n in SIZES for i in range(REPEATS)}
    keys = {(int(r['seed']), int(r['n']), int(r['repeat'])) for r in rows}
    if keys != expected or len(rows) != len(keys):
        raise ValueError('Incomplete or duplicate timing pairs')
    for row in rows:
        first = 'regular' if (int(row['seed'])+int(row['repeat'])) % 2 else 'cached'
        if row['first'] != first or any(not 0. <= float(row[k]) <= TOL
                                        for k in ('reference_error', 'batch_error', 'max_error')):
            raise ValueError('Invalid timing order or probabilities')
    if values(rows, 'setup_cpu').min() <= 0.:
        raise ValueError('Invalid preparation cost')
    summaries = []
    for n in SIZES:
        block = [r for r in rows if int(r['n']) == n]
        row = dict(n=n, pairs=len(block), max_error=values(block, 'max_error').max().item())
        for clock in ('cpu', 'wall'):
            old, new = [values(block, tag+'_'+clock) for tag in ('regular', 'cached')]
            if min(old.min(), new.min()) <= 0.:
                raise ValueError('Invalid elapsed time')
            row[clock] = float(np.median(old/new))
        summaries.append(row)
    return summaries


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v7'))
    p.add_argument('--summary', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / 'v7_cached.csv'
    torch.set_num_threads(1)
    if not args.summary:
        with threadpool_limits(limits=1), np.load(args.data_dir / 'cover.npz') as source:
            rows = list(benchmark(source['X'], source['y']))
            ratios(rows)
            save(archive, rows)
    for row in ratios(read(archive)):
        print(row)
