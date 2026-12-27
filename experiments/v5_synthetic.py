"""Paired noise stress tests for GenGL. Estimators use training arrays only."""
import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from ssmtl.adaptive import fit_adaptive, pilot
from ssmtl.robust import fit_robust, robust_pilot, _pilot_rho
from .synthetic import generate, SIZES
from .v3_synthetic import score, train
from .v4_synthetic import write

SEEDS = tuple(range(8101, 8111))
GRAPH_SEEDS = tuple(range(8201, 8211))
GRAPH_METHODS = ('v4', 'v5', 'v5_graph')
NOISE = (.1, .3, .6)
METHODS = ('direct', 'v4', 'v5_prior_pilot', 'v5_fixed_entry', 'v5')


def perturb(x, y, seed, noise):
    """Same task permutation and standard noise draws for both stress levels."""
    if noise < .1 or not np.isfinite(noise):
        raise ValueError('Training SD must be at least .1')
    if noise == .1:
        return x, y, np.arange(len(y))
    rng = np.random.default_rng([seed, 4])
    order = rng.permutation(len(y))
    noisy = y+rng.normal(0., np.sqrt(noise**2-.1**2), y.shape)
    return x[order], noisy[order], np.argsort(order)


def _time(fn, *args, **kwargs):
    cpu, wall = process_time(), perf_counter()
    value = fn(*args, **kwargs)
    return value, process_time()-cpu, perf_counter()-wall


def estimators(x, y, reverse=False, refine=False):
    """Include pilot cost in every fit that reuses it. Alternate fit order."""
    if not refine:
        (w, d), cpu, wall = _time(train, x, y, 'full')
        info = {key: d[key] for key in ('steps', 'converged', 'residual')}
        yield 'direct', w, dict(**info, cpu_s=cpu, wall_s=wall)
    batches = [(pilot, .1, [('v4', fit_adaptive, True), ('v5_prior_pilot', fit_robust, True)]),
               (robust_pilot, _pilot_rho(x, y),
                [('v5', fit_robust, True), ('v5_fixed_entry', fit_robust, False)])]
    if refine:
        batches = [(pilot, .1, [('v4', fit_adaptive, True)]),
                   (robust_pilot, _pilot_rho(x, y),
                    [('v5', fit_robust, True), ('v5_graph', fit_robust, True)])]
    if reverse:
        batches.reverse()
    for fn, rho, variants in batches:
        init, t, s = _time(fn, x, y)
        for method, estimator, calibrate in (reversed(variants) if reverse else variants):
            kwargs = {} if calibrate else dict(calibrate=False)
            if method == "v5_graph":
                kwargs["refine"] = True
            (fit, reg, info), cpu, wall = _time(estimator, x, y, initial=init, **kwargs)
            info.update(cpu_s=cpu+t, wall_s=wall+s, pilot_cpu_s=t, pilot_rho=rho,
                        fusion=reg.fusion, converged=int(fit.converged_))
            yield method, fit.coef_, info


def run(seeds=SEEDS, levels=NOISE, refine=False):
    for noise in levels:
        for seed in seeds:
            for name in SIZES:
                x, y, truth, active = generate(name, seed)
                a, b, restore = perturb(x, y, seed, noise)
                for method, w, info in estimators(a, b, reverse=bool(seed % 2), refine=refine):
                    row = dict(scenario=name, seed=seed, noise=noise, method=method,
                               groups='', diffuse='', edges='', dual_peak='', fallback='',
                               pilot_steps='', pilot_converged='', pilot_residual='',
                               pilot_rho='', pilot_cpu_s='', sigma='', diameter='',
                               level='', suspected='', fusion='')
                    if refine:
                        row['added'] = ''
                    row.update(info)
                    row.update(score(name, seed, w[:, restore], truth, active))
                    yield row
                    print(name, seed, noise, method, row['converged'], row['exact_entries'],
                          round(row['fresh_nmse'], 8), round(row['cpu_s'], 3), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/v5'))
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--refine', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        suffix = '_graph' if args.refine else ''
        seeds = args.seeds or (GRAPH_SEEDS if args.refine else SEEDS)
        write(args.out/f'v5_synthetic{suffix}.csv', run(seeds, refine=args.refine))
