"""Verify all matched runs and compute the V5 synthetic summary."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .v5_synthetic import GRAPH_METHODS, GRAPH_SEEDS, METHODS, NOISE, SEEDS, SIZES, write

MEANS = ('fresh_nmse', 'inlier_nmse', 'outlier_nmse', 'relative_coef_error',
         'row_ap', 'task_ap', 'row_precision', 'row_recall', 'entry_precision',
         'entry_recall', 'pair_exact_f1', 'pair_distance_f1', 'dense_f1',
         'full_zero_fraction', 'cpu_s', 'wall_s', 'pilot_steps', 'sigma', 'level')
COUNTS = ('exact_rows', 'exact_entries', 'converged', 'fallback')


def _validate(rows, seeds, levels, methods):
    keys = {(sd, name, seed, method) for name in SIZES for sd in levels
            for seed in seeds for method in methods}
    table = {(float(r['noise']), r['scenario'], int(r['seed']), r['method']): r for r in rows}
    if len(table) != len(rows) or table.keys() != keys:
        raise ValueError('Need one record per seed, scenario, noise level and method')
    for (sd, name, seed, method), r in table.items():
        if (not np.isfinite(float(r['fresh_nmse'])) or float(r['fresh_nmse']) < 0.
                or min(float(r['cpu_s']), float(r['wall_s'])) <= 0.
                or not 0. <= float(r['full_zero_fraction']) <= 1.
                or int(r['exact_entries']) > int(r['exact_rows'])):
            raise ValueError('Invalid measurements')
        if method == 'direct':
            continue
        if not all(np.isfinite(float(r[k])) for k in
                   ('fusion', 'dual_peak', 'residual', 'pilot_residual')):
            raise ValueError('Invalid solver diagnostics')
        if (int(r['converged']) > int(r['pilot_converged'])
                or int(r['fallback']) != int(float(r['dual_peak']) > float(r['fusion']))):
            raise ValueError('Inconsistent convergence or fusion diagnostics')
        if method.startswith('v5'):
            if (float(r['level']) < .1 or float(r['sigma']) < 0.
                    or (method == 'v5_fixed_entry' and float(r['level']) != .1)
                    or not 0 <= int(r['diffuse']) <= int(r['suspected'])):
                raise ValueError('Invalid noise or dense-task diagnostics')
            ref = table[sd, name, seed, 'v4' if method == 'v5_prior_pilot' else 'v5']
            if any(float(r[k]) != float(ref[k]) for k in
                   ('pilot_steps', 'pilot_residual', 'pilot_rho', 'pilot_cpu_s')):
                raise ValueError('Mismatched training pilot')
            if method == 'v5_graph':
                if int(r['groups'])+int(r['added']) != int(ref['groups']):
                    raise ValueError('Mismatch between attachments and group count')
            if method == 'v5_fixed_entry' and any(float(r[k]) != float(ref[k]) for k in
                    ('sigma', 'fusion', 'diameter', 'diffuse')):
                raise ValueError('V5 entry ablation changes other settings')
    return table


def summarize(rows, seeds=SEEDS, levels=NOISE, refine=False):
    methods = GRAPH_METHODS if refine else METHODS
    table = _validate(rows, seeds, levels, methods)
    for sd in levels:
        for name in SIZES:
            for method in methods:
                group = [table[sd, name, seed, method] for seed in seeds]
                prev = [table[sd, name, seed, 'v4'] for seed in seeds]
                prior = 'v5' if refine else 'direct'
                other = [table[sd, name, seed, prior] for seed in seeds]
                out = dict(scenario=name, noise=sd, method=method, n=len(seeds))
                if refine:
                    out['added'] = (sum(int(r['added']) for r in group)
                                    if method == 'v5_graph' else '')
                for k in (*COUNTS, *MEANS):
                    values = [float(r[k]) for r in group if r[k] != '']
                    if len(values) not in (0, len(group)) or not np.isfinite(values).all():
                        raise ValueError(f'Incomplete or invalid measure {k}')
                    out[k] = ''
                    if not values:
                        continue
                    if k in COUNTS:
                        if not set(values).issubset({0., 1.}):
                            raise ValueError(f'Expected indicator {k}')
                        out[k] = int(sum(values))
                    else:
                        out[k] = np.mean(values)
                    if k == 'fresh_nmse':
                        out['nmse_sd'] = np.std(values, ddof=1) if len(values) > 1 else ''
                        for label, refs in ((prior, other), ('v4', prev)):
                            diff = np.array([float(r[k]) for r in refs])-values
                            out[f'wins_vs_{label}'] = int(np.sum(diff > 1.e-9))
                            out[f'losses_vs_{label}'] = int(np.sum(diff < -1.e-9))
                            out[f'gain_vs_{label}'] = np.mean(diff)
                for k in ('cpu_s', 'wall_s'):
                    out[f'v4_over_{k}'] = np.median([float(r[k])/float(s[k])
                                                     for r, s in zip(prev, group)])
                yield out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--refine', action='store_true')
    args = p.parse_args()
    suffix = '_graph' if args.refine else ''
    seeds = args.seeds or (GRAPH_SEEDS if args.refine else SEEDS)
    with (args.out/f'v5_synthetic{suffix}.csv').open() as stream:
        records = list(csv.DictReader(stream))
    write(args.out/f'v5_synthetic{suffix}_summary.csv',
          summarize(records, seeds, refine=args.refine))
