"""Matched V7 repeats outside COVER. All fitting presets come from earlier development."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import lstsq
from threadpoolctl import threadpool_limits
import torch

from ssmtl import Problem, fit_hybrid
from .shallow import score, split
from .v2_shallow import parameters, structural
from . import v6_baseline as base
from . import v6_voice as voice
from .v2_summary import ROOT, check, read, save, values
from .v5_audit import validate_scores
from .v5_shallow import calibrated, config_of, geometry, load_pool

SEEDS = tuple(range(11101, 11121))
REGRESSION = base.REGRESSION + ('parkinsons',)
DEEP = base.DEEP
DATASETS = REGRESSION + DEEP
PAIRED = SEEDS[:5]
CONTROLS = ('feature', 'task', 'vector', 'element')


def path(out, name):
    return Path(out) / f'v7_base_{name}.jsonl'


def run_deep(data_dir, out):
    for name in DEEP:
        with path(out, name).open('w') as stream:
            for row in base.evaluate(data_dir, name, SEEDS):
                row['variant'] = 'full'
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print(name, row['seed'], flush=True)


def preset(name):
    if name == 'parkinsons':
        return voice.select(read(ROOT / 'results/v6_voice_dev.csv'))
    return base.preset(name)


def matrix_data(pool, name, seed, config):
    raw = split(pool, name, seed)
    start = perf_counter()
    if name == 'parkinsons':
        parts = voice.mapping(voice.geometry(raw), config.blend)
    else:
        if config.mapping != 'ridge':
            raise ValueError('Unexpected frozen V5 feature map')
        parts = calibrated(*geometry(name, raw), config.level)
        if name in ('rf1', 'sarcos'):
            # Share identical read-only predictors when retaining matched draws.
            for xs, _ in parts:
                if not all(np.array_equal(x, xs[0]) for x in xs):
                    raise ValueError('Expected a common design')
                xs[:] = [xs[0]] * len(xs)
    return parts, perf_counter()-start


def common_start(problem, h):
    """Training-only pooled solution for the unpenalized common component.

    For task-only regularization, adding a common vector leaves all contrasts
    unchanged. When designs coincide, least squares gives the optimal mean.
    Otherwise this is just an initialization. ADMM still checks convergence.
    """
    xs, ys = zip(*problem.data)
    if all(np.array_equal(x, xs[0]) for x in xs):
        design, response = xs[0], np.mean(ys, axis=0)
    else:
        design, response = np.vstack(xs), np.concatenate(ys)
    z = lstsq(design, response, cond=1.e-11, lapack_driver='gelsy')[0]
    return np.broadcast_to(z[None, :, None] / h, (h, problem.p, problem.m)).copy()


def fit_matrix(name, seed, config, prepared, arm='full', *, problem=None):
    """Remove only penalties specified by arm, retaining the full training map."""
    if arm not in ('full',) + CONTROLS:
        raise ValueError('Unexpected matrix arm')
    (train, val, test), setup = prepared
    opts = parameters(name, arm)
    opts.update(gamma1=config.gamma1, gamma2=config.gamma2)
    start = perf_counter()
    if problem is None:
        problem = Problem(*train)
    warm = name != 'parkinsons' and arm == 'task'
    if name == 'parkinsons':
        model, log = fit_hybrid(problem, config.gamma1, config.gamma2, mode=arm, h=opts['h'],
                                phi=opts['phi'], radius=.06, tol=1.e-6, max_iter=20000)
        extra = dict(solver='hybrid', preset=config.name, blend=config.blend,
                     smooth_pairs=log.smooth_pairs, tol=1.e-6)
        counts = [sum(map(len, ys)) for _, ys in (train, val, test)]
    else:
        init = common_start(problem, opts['h']) if warm else None
        opts['max_iter'] = 200000 if warm else 30000
        model = problem.fit(init=init, **opts)
        extra = dict(solver='admm', mapping=config.mapping, level=config.level, tol=opts['tol'])
        counts = [sum(map(len, ys)) if name == 'isolet' else len(ys[0])
                  for _, ys in (train, val, test)]
    duration = perf_counter()-start
    return dict(dataset=name, seed=seed, variant=arm, mode=opts['mode'], h=opts['h'],
                phi=opts['phi'], gamma1=config.gamma1, gamma2=config.gamma2,
                n_train=counts[0], n_val=counts[1], n_test=counts[2], common_start=warm,
                **extra, **structural(model, problem.p), steps=int(model.n_iter_),
                converged=int(model.converged_), residual=float(model.residual_),
                setup_seconds=setup, fit_seconds=duration,
                **{'val_'+k: v for k,v in score(model, val).items()}, **score(model, test))


def run_matrices(data_dir, out):
    # Keep only the five matching designs per dataset for the ablation pass.
    controls = []
    for name in REGRESSION:
        config = preset(name)
        pool = load_pool(data_dir, name)
        with path(out, name).open('w') as stream:
            for seed in SEEDS:
                prepared = matrix_data(pool, name, seed, config)
                row = fit_matrix(name, seed, config, prepared)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                if seed in PAIRED:
                    controls.append((name, seed, config, prepared))
                print(name, seed, 'full', row['converged'], flush=True)
        del pool
    for name, seed, config, prepared in controls:
        # Reuse the same factorization when rho agrees. Each fit has its own state.
        problem = Problem(*prepared[0][0])
        with path(out, name).open('a') as stream:
            for arm in CONTROLS:
                row = fit_matrix(name, seed, config, prepared, arm, problem=problem)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print(name, seed, arm, row['converged'], flush=True)


def validate_matrix(row, name, config, arm):
    is_voice = name == 'parkinsons'
    counts = (3508,1176,1191) if is_voice else (600,200,200)
    solver, tol = ('hybrid',1.e-6) if is_voice else ('admm',2.e-5)
    if is_voice:
        valid = (row['preset'] == config.name and row['blend'] == config.blend
                 and row['gamma1'] == config.gamma1 and row['gamma2'] == config.gamma2)
    else:
        valid = config_of(row) == config
    if (not valid or row['dataset'] != name or row['variant'] != arm or row['mode'] != arm
            or (row['n_train'],row['n_val'],row['n_test']) != counts
            or (row['solver'],row['tol'],row['h'],row['phi']) != (solver,tol,2,2.)
            or row['common_start'] != (not is_voice and arm == 'task')
            or row['steps'] <= 0 or row['converged'] != 1 or not 0 <= row['residual'] <= tol):
        raise ValueError('Unexpected matrix settings, sample counts or residual')
    if (row['features'] < 1 or not 0 <= row['active_rows'] <= row['features']
            or not np.isclose(row['row_zero'], 1.-row['active_rows']/row['features'])
            or not row['row_zero']-1.e-12 <= row['entry_zero'] <= 1.
            or not np.isfinite([row[k] for k in ('nmse','mae','ev')]).all()
            or row['nmse'] + row['ev'] < 1.-1.e-10):
        raise ValueError('Invalid score or structure')


def validate_deep(row, name):
    validate_scores(row, base.SETTINGS[name][1])
    n = base.SETTINGS[name][0]
    choice = max(row['history'], key=lambda h: h['val_acc'] + h['val_auc'])
    if (row['dataset'] != name or row['variant'] != 'full' or not row['direct']
            or (row['gamma1'],row['gamma2'],row['phi']) != (1.e-6,1.e-5,2.)
            or (row['n_train'],row['n_val'],row['n_test']) != (3*n//5,n//5,n//5)
            or any(row[k] != val for k,val in choice.items())):
        raise ValueError('Unexpected classifier, sample counts or checkpoint')


def full_models(out):
    """Validated full-model records ordered by V7 seed for all six datasets."""
    result = {}
    for name in DATASETS:
        rows = read(path(out, name))
        if name in REGRESSION:
            choice = preset(name)
            if any(r['variant'] not in ('full',) + CONTROLS for r in rows):
                raise ValueError('Unexpected matrix variant')
            rows = [r for r in rows if r['variant'] == 'full']
            for row in rows:
                validate_matrix(row, name, choice, 'full')
        else:
            for row in rows:
                validate_deep(row, name)
        result[name] = check(rows, SEEDS)
    return result


def summarize(out):
    all_models = full_models(out)
    summary, paired = [], []
    for name, rows in all_models.items():
        keys = (('acc','auc','top1','neuron_zero','weight_zero') if name in DEEP
                else ('nmse','mae','ev','row_zero','entry_zero'))
        for cohort, part in (('first',rows[:10]),('second',rows[10:]),('combined',rows)):
            for metric in keys:
                x = values(part, metric)
                summary.append(dict(dataset=name, cohort=cohort, metric=metric, runs=len(x),
                                    mean=x.mean(), sd=x.std(ddof=1)))
        if name in DEEP:
            continue
        config = preset(name)
        archive = read(path(out, name))
        full = check([r for r in rows if r['seed'] in PAIRED], PAIRED)
        for arm in ('full',) + CONTROLS:
            group = check([r for r in archive if r['variant'] == arm and
                           (arm != 'full' or r['seed'] in PAIRED)], PAIRED)
            for r,b in zip(group, full):
                validate_matrix(r, name, config, arm)
                if r['features'] != b['features']:
                    raise ValueError('Changed basis dimension in paired experiment')
            row = dict(dataset=name, variant=arm, runs=len(group))
            for metric in keys:
                x = values(group, metric)
                row[metric], row[metric+'_sd'] = x.mean(), x.std(ddof=1)
            delta = values(group, 'nmse') - values(full, 'nmse')
            row.update(variant_minus_full_nmse=delta.mean(), paired_sd=delta.std(ddof=1),
                       full_wins=int((delta > 1.e-5).sum()), full_losses=int((delta < -1.e-5).sum()),
                       ties=int((np.abs(delta) <= 1.e-5).sum()))
            paired.append(row)
    return summary, paired


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v7'))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--matrices-only', action='store_true', help='Reuse completed deep replays')
    mode.add_argument('--summary', action='store_true', help='Verify records and rebuild tables')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if not args.summary:
            if not args.matrices_only:
                run_deep(args.data_dir, args.out)
            run_matrices(args.data_dir, args.out)
        table, ablations = summarize(args.out)
        save(args.out/'v7_base_summary.csv', table)
        save(args.out/'v7_base_ablation.csv', ablations)
