"""Paired wall and process time for two routes to the same Table 1 solution."""
import argparse
import csv
from pathlib import Path
from time import process_time, perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from .v4_shallow import SEEDS, settings, voice, load_pool, split, Problem, solve, parameters
from ssmtl.shallow import penalty


def objective(problem, model, a, b):
    w = model.coef_
    loss = sum(.5*np.linalg.norm(x@w[:, j]-y)**2 for j,(x,y) in enumerate(problem.data))
    return loss+penalty(model.components_, a, b, 2.)


def benchmark(pool, seed):
    name = 'parkinsons'
    kind, a, b = settings(name)
    train, val = voice(split(pool, name, seed)[:2], kind=kind)
    params = dict(parameters(name, 'full'), gamma1=a, gamma2=b)
    outputs = {}
    record = dict(seed=seed)
    order = ['hybrid', 'admm'] if seed%2 else ['admm', 'hybrid']
    for solver in order:
        start, t0 = perf_counter(), process_time()
        problem = Problem(*train)
        if solver == 'hybrid':
            model, log = solve(name, problem, params)
            record['smooth_pairs'] = log.smooth_pairs
        else:
            model = problem.fit(**dict(params, tol=1e-5, max_iter=10000))
        record[solver+'_cpu'] = process_time()-t0
        record[solver+'_wall'] = perf_counter()-start
        record[solver+'_objective'] = objective(problem, model, a, b)
        record[solver+'_steps'] = model.n_iter_
        record[solver+'_converged'] = int(model.converged_)
        outputs[solver] = np.concatenate(model.predict(val[0]))
    record['rel_gap'] = abs(record['admm_objective']-record['hybrid_objective'])/record['admm_objective']
    record['max_delta'] = np.max(np.abs(outputs['hybrid']-outputs['admm']))
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1), (args.out/'v4_speed.csv').open('w', newline='') as f:
        pool = load_pool(args.data_dir, 'parkinsons')
        writer = None
        for seed in SEEDS:
            r = benchmark(pool, seed)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=r, lineterminator='\n')
                writer.writeheader()
            writer.writerow(r)
            f.flush()
            print(seed, r['rel_gap'], flush=True)
