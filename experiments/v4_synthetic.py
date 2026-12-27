"""Fresh synthetic predictions and exact structure for adaptive matrix GenGL."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ssmtl.adaptive import fit_adaptive, pilot
from .synthetic import generate, SIZES
from .v3_synthetic import score, train
from .v3_synthetic_extra import design_scale

SEEDS = tuple(range(6101, 6111))
METHODS = ('direct', 'scaled', 'pilot', 'adaptive', 'no_fusion', 'no_robust')
MEASURES = ('fresh_nmse', 'inlier_nmse', 'outlier_nmse', 'relative_coef_error',
            'row_ap', 'task_ap', 'row_precision', 'row_recall', 'entry_precision',
            'entry_recall', 'exact_rows', 'exact_entries', 'pair_exact_f1',
            'pair_distance_f1', 'dense_f1', 'full_zero_fraction',
            'elapsed_s', 'converged')


def estimators(x, y):
    """Training-only variants. Count cached pilot cost in each dependent fit."""
    start = perf_counter()
    w, d = train(x, y, 'full')
    cost = perf_counter()-start
    yield w, dict(steps=d['steps'], residual=d['residual'], converged=d['converged'],
                  elapsed_s=cost)
    start = perf_counter()
    scale = design_scale(w)
    z, a = train(x*scale.T[:, None, :], y, 'full')
    yield z*scale, dict(steps=a['steps'], residual=a['residual'], converged=a['converged'],
                        pilot_steps=d['steps'], pilot_converged=d['converged'],
                        pilot_residual=d['residual'], elapsed_s=cost+perf_counter()-start)
    start = perf_counter()
    init = pilot(x, y)
    cost = perf_counter()-start
    yield init.coef_, dict(steps=init.n_iter_, residual=init.residual_,
                           converged=int(init.converged_), elapsed_s=cost)
    for options in ({}, {'fusion': 0.}, {'robust': False}):
        start = perf_counter()
        fit, reg, diagnostics = fit_adaptive(x, y, initial=init, **options)
        yield fit.coef_, dict(**diagnostics, elapsed_s=cost+perf_counter()-start)


def run(seeds):
    for name in SIZES:
        for seed in seeds:
            x, y, truth, active = generate(name, seed)
            for method, (coef, details) in zip(METHODS, estimators(x, y), strict=True):
                row = dict(scenario=name, seed=seed, method=method,
                           groups='', diffuse='', edges='', dual_peak='', fallback='',
                           pilot_steps='', pilot_converged='', pilot_residual='')
                row.update(details)
                row.update(score(name, seed, coef, truth, active))
                yield row
                print(name, seed, method, row['steps'], row['converged'],
                      row['exact_entries'], round(row['fresh_nmse'], 6), flush=True)


def summarize(records, seeds):
    expected = {(name, seed, method) for name in SIZES for seed in seeds for method in METHODS}
    rows = {(r['scenario'], int(r['seed']), r['method']): r for r in records}
    if len(records) != len(expected) or rows.keys() != expected:
        raise ValueError('Expected one result for each scenario, seed and method')
    for name in SIZES:
        for method in METHODS:
            group = [rows[name, seed, method] for seed in seeds]
            stats = dict(scenario=name, method=method, n=len(group))
            for k in MEASURES:
                values = [float(r[k]) for r in group if r[k] != '']
                values = [z for z in values if np.isfinite(z)]
                if len(values) not in (0, len(group)):
                    raise ValueError('Incomplete measure')
                stats[k] = np.mean(values) if values else ''
                if k == 'fresh_nmse':
                    if not values:
                        raise ValueError('Missing fresh nMSE')
                    stats['nmse_sd'] = np.std(values, ddof=1) if len(values) > 1 else ''
                    delta = [float(rows[name, seed, 'direct'][k])-z for seed, z in zip(seeds, values)]
                    stats['wins_vs_direct'] = sum(d > 1.e-9 for d in delta)
            yield stats


def stress():
    """Independent stress block. More training noise and randomly ordered tasks."""
    for name in SIZES:
        for seed in range(6401, 6404):
            x, y, truth, active = generate(name, seed)
            rng = np.random.default_rng([seed, 4])
            permutation = rng.permutation(len(x))
            # Increase training noise SD from .1 to .3 without using truth.
            noisy = y + rng.normal(0., np.sqrt(.3**2-.1**2), size=y.shape)
            a, b = x[permutation], noisy[permutation]
            direct, baseline = train(a, b, 'full')
            fitted, _, info = fit_adaptive(a, b)
            for tag, w, log in [('direct', direct, baseline),
                                ('adaptive', fitted.coef_, info)]:
                restored = w[:, np.argsort(permutation)]
                yield dict(scenario=name, seed=seed, method=tag, converged=log['converged'],
                           pilot_converged=log.get('pilot_converged', ''),
                           fallback=log.get('fallback', ''),
                           **score(name, seed, restored, truth, active))


def write(path, rows):
    records = []
    with path.open('w', newline='') as f:
        for row in rows:
            if not records:
                out = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                out.writeheader()
            clean = {k: '' if isinstance(v, float) and np.isnan(v) else v for k, v in row.items()}
            records.append(clean)
            out.writerow(clean)
            f.flush()
    return records


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    p.add_argument('--stress', action='store_true',
                   help='Only run the separate high-noise stress block')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.stress:
            write(args.out/'v4_synthetic_stress.csv', stress())
        else:
            all_rows = write(args.out/'v4_synthetic.csv', run(args.seeds))
            write(args.out/'v4_synthetic_summary.csv', summarize(all_rows, args.seeds))
