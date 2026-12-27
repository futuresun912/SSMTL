"""Rebuild paired means and nMSE deltas for the V5 regression confirmation."""
import argparse
from pathlib import Path

import numpy as np

from .v2_summary import check, read, save, values
from .v5_shallow import ARMS, DATASETS, SEEDS, candidates, config_of, paths, select


def verify(name, rows, choice):
    if len(rows) != len(SEEDS)*len(ARMS):
        raise ValueError('Incomplete confirmation')
    groups = {}
    for arm in ARMS:
        group = check([r for r in rows if r['variant'] == arm], SEEDS)
        want = next(candidates(name)) if arm == 'v4' else choice
        mode = arm if arm in ('task', 'feature', 'vector', 'element') else 'full'
        h = {'h1': 1, 'h3': 3}.get(arm, 2)
        solver = 'hybrid' if name == 'parkinsons' else 'admm'
        for r in group:
            if (r['dataset'] != name or config_of(r) != want or r['solver'] != solver
                    or int(r['h']) != h or r['mode'] != mode or float(r['phi']) != 2.
                    or int(r['converged']) != 1 or int(r['steps']) <= 0
                    or not 0 <= float(r['residual']) <= (1.e-6 if solver == 'hybrid' else 2.e-5)):
                raise ValueError('Incorrect configuration or unconverged fit')
            if (int(r['features']) < 1 or not 0 <= int(r['active_rows']) <= int(r['features'])
                    or not np.isclose(1-int(r['active_rows'])/int(r['features']), float(r['row_zero']))
                    or not float(r['row_zero'])-1.e-12 <= float(r['entry_zero']) <= 1.
                    or float(r['nmse']) + float(r['ev']) < 1.-1.e-10):
                raise ValueError('Inconsistent support or metric definitions')
        groups[arm] = group
    return groups


def summarize(folder):
    table = []
    for name in DATASETS:
        dev, test = paths(folder, name)
        choice = select(name, read(dev))
        groups = verify(name, read(test), choice)
        full = values(groups['full'], 'nmse')
        for arm, group in groups.items():
            row = dict(dataset=name, variant=arm, runs=len(group))
            for key in ('nmse', 'mae', 'ev', 'row_zero', 'entry_zero', 'setup_seconds', 'fit_seconds'):
                x = values(group, key)
                row[key], row[key+'_sd'] = x.mean(), x.std(ddof=1)
            delta = values(group, 'nmse')-full
            row.update(variant_minus_full_nmse=delta.mean(), paired_sd=delta.std(ddof=1),
                       full_wins=int((delta > 1.e-5).sum()),
                       ties=int((np.abs(delta) <= 1.e-5).sum()),
                       full_losses=int((delta < -1.e-5).sum()),
                       converged=int(values(group, 'converged').sum()))
            table.append(row)
    return table


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    folder = p.parse_args().out
    save(folder/'v5_shallow_summary.csv', summarize(folder))
