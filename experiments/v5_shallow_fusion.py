"""Check whether exact task fusion solves the unrestricted Table 1 problem.

This shortcut is useful with strongly coupled tasks. If a dual certificate
cannot be found, the public fit_fusion function runs the regular ADMM solver.
"""
import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from sklearn.linear_model import Lasso
from threadpoolctl import threadpool_limits

from ssmtl.shallow import Model, Problem, weights, penalty
from .v2_summary import read, save
from .v5_shallow import (SEEDS, calibrated, geometry, load_pool, parameters,
                         paths, score, select, split)


def _residual(z, gradient, eta, row, entry, active):
    """Remove the best admissible feature subgradient for a fixed edge flow."""
    target = -gradient-eta
    # At a zero row the admissible subgradient set is a box plus a ball.
    soft = np.sign(target)*np.maximum(np.abs(target)-entry, 0.)
    norms = np.linalg.norm(soft, axis=1, keepdims=True)
    error = soft*np.maximum(0., 1.-row/np.maximum(norms, 1.e-100))
    if active:
        # On nonzero shared rows, every entry has the same sign.
        live = z != 0
        cost = row/np.sqrt(gradient.shape[1])+entry
        error[live] = target[live] - cost*np.sign(z[live, None])
    return error


def _certificate(problem, z, k, tv, fv, fe, tol, cap):
    gradient = np.column_stack([x.T@(x@z-y) for x, y in problem.data])
    d = problem.edges  # rows are (e_i-e_j)/sqrt(m)
    step_count = 0
    worst = 0.
    # Normalization gives ||d||_2 = 1, permitting a unit projected step.
    for level, (a, b, c) in enumerate(zip(tv, fv, fe)):
        flow = np.zeros((problem.p, len(d)))
        limit = a*np.sqrt(problem.m)
        previous = flow
        for step in range(cap):
            residual = _residual(z, gradient, flow@d, b, c, level == k)
            err = float(np.max(np.abs(residual)))
            step_count += 1
            if err <= tol:
                worst = max(worst, err)
                break
            # Extrapolate only for the gradient step. The certificate always
            # checks a feasible projected flow, never the extrapolated point.
            proposal = flow + step/(step+3.)*(flow-previous)
            gradient_step = _residual(z, gradient, proposal@d, b, c, level == k)
            previous, flow = flow, proposal + gradient_step@d.T
            flow *= np.minimum(1., limit/np.maximum(1.e-100, np.linalg.norm(flow, axis=0)))
        else:
            return False, err, step_count
    return True, worst, step_count


def fit_fusion(problem, gamma1, gamma2, phi=2., h=2, *, certificate_tol=1.e-8,
               certificate_steps=500, **admm):
    """Try a shared optimum. Return a Model and the certificate diagnostics.

    Only the full, squared-contrast model is supported. ADMM-specific options
    control the fallback. Residuals have different meanings on the two paths.
    """
    if (not np.isfinite(certificate_tol) or certificate_tol <= 0.
            or not isinstance(certificate_steps, int) or certificate_steps < 1):
        raise ValueError('A positive tolerance and step cap are required')
    if set(admm)-{'rho','max_iter','tol','init'}:
        raise ValueError('Expected ADMM fallback options only')
    tv, _, fv, fe = [x.ravel() for x in weights(gamma1, gamma2, phi, h, 'full')]
    cost = fv*np.sqrt(problem.m)+fe*problem.m
    k = np.argmin(cost)
    x, y = [np.concatenate(v, axis=0) for v in zip(*problem.data)]
    if cost[k] > 0:
        model = Lasso(alpha=cost[k]/len(x), max_iter=3000, tol=1.e-9, fit_intercept=False,
                      precompute=problem.p <= len(x))
        z = model.fit(x, y).coef_
        n_iter = model.n_iter_
    else:
        z = np.linalg.lstsq(x, y, rcond=None)[0]
        n_iter = 1
    ok, err, steps = _certificate(problem, z, k, tv, fv, fe, certificate_tol, certificate_steps)
    log = dict(certified=int(ok), candidate_residual=err, checks=steps)
    if ok:
        w = np.zeros((h, problem.p, problem.m))
        w[k] = z[:, None]
        return Model(w, problem.ymean-z@problem.xmean, n_iter, err, True), log
    return problem.fit(gamma1, gamma2, phi, h, **admm), log


def objective(problem, model, config):
    w = model.coef_
    loss = sum(.5*np.sum((x@w[:, i]-y)**2) for i, (x, y) in enumerate(problem.data))
    return loss+penalty(model.components_, config.gamma1, config.gamma2, 2.)


def benchmark(pool, config, seed):
    """Use the same frozen Isolet design. Alternate execution order by split."""
    raw = split(pool, 'isolet', seed)
    if config.mapping == 'v4':
        from .v2_shallow import design
        train, valid, test = design('isolet', raw)
    else:
        train, valid, test = calibrated(*geometry('isolet', raw), config.level)
    opts = parameters('isolet', 'full')
    del opts['mode']
    opts.update(gamma1=config.gamma1, gamma2=config.gamma2, max_iter=30000)
    order = ('admm', 'fusion')
    out = dict(seed=seed)
    preds = {}
    for method in (order if seed % 2 else order[::-1]):
        start, cpu = perf_counter(), process_time()
        problem = Problem(*train)
        if method == 'admm':
            model = problem.fit(**opts)
        else:
            model, log = fit_fusion(problem, **opts)
        out[method+'_cpu'] = process_time()-cpu
        out[method+'_seconds'] = perf_counter()-start
        out[method+'_converged'] = int(model.converged_)
        out[method+'_objective'] = objective(problem, model, config)
        out[method+'_zero_rows'] = int(np.sum(np.all(model.coef_ == 0, axis=1)))
        out[method+'_nmse'] = score(model, test)['nmse']
        out[method+'_max_column_difference'] = float(np.ptp(model.coef_, axis=1).max())
        preds[method] = np.concatenate(model.predict(valid[0]))
    out['max_val_delta'] = float(np.max(np.abs(preds['admm']-preds['fusion'])))
    out['relative_objective_gap'] = abs(out['admm_objective']-out['fusion_objective'])/out['admm_objective']
    return dict(**out, **log)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    args = p.parse_args()
    config = select('isolet', read(paths(args.out, 'isolet')[0]))
    with threadpool_limits(limits=1):
        pool = load_pool(args.data_dir, 'isolet')
        result = []
        for seed in SEEDS:
            row = benchmark(pool, config, seed)
            result.append(row)
            print(seed, row['certified'], row['relative_objective_gap'], flush=True)
    save(args.out/'v5_shallow_fusion.csv', result)
