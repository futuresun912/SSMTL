"""Replay V5 full models on fresh V6 splits, with no validation-set refitting."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from ssmtl.deep import Penalty
from . import v5_cover as cover
from .deep import SETTINGS
from .v2_summary import ROOT, read
from .v4_deep import run as deep_run
from .v5_shallow import load_pool, paths, select, variants


SEEDS = tuple(range(9001, 9021))
REGRESSION = ('rf1', 'sarcos', 'isolet')
DEEP = ('mnist', 'ssd')
COVER = ('cover_natural', 'cover_sqrt')
DATASETS = REGRESSION + DEEP + COVER


def preset(name):
    """Select using the archived V5 validation draws only."""
    dev, _ = paths(ROOT / 'results', name)
    return select(name, read(dev))


def evaluate(data_dir, name, seeds=SEEDS):
    """Run a single fixed V5 candidate on each split using the original row budget."""
    if name not in DATASETS:
        raise ValueError('Unknown baseline')
    dataset = name.split('_')[0]
    if name in REGRESSION:
        pool = load_pool(data_dir, name)
        config = preset(name)
        n = 1000
    else:
        with np.load(data_dir / (dataset+'.npz')) as pool:
            x, y = pool['X'], pool['y']
        n = SETTINGS[dataset][0]
    for seed in seeds:
        if name in REGRESSION:
            row, = variants(name, pool, seed, [('full', config)])
            if not row['converged']:
                raise RuntimeError(f'V5 full model did not converge on {name} seed {seed}')
        elif name in DEEP:
            row = deep_run(name, x, y, seed, Penalty(1.e-6, 1.e-5), direct=True)
            row.update(direct=True)
        else:
            design = name.split('_')[1]
            # The generator yields full first, followed by controls and a larger refit.
            row = next(cover.experiment(x, y, seed, design))
            if row['method'] != 'full' or sum(row['counts']) != 3*n//5:
                raise ValueError('Unexpected COVER model or training budget')
            row.update(dataset=dataset)
        row.update(n_train=3*n//5, n_val=n//5, n_test=n//5)
        yield row


def run(data_dir, out, datasets=DATASETS):
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for name in datasets:
            path = out / f'v6_baseline_{name}.jsonl'
            with path.open('w') as stream:
                for row in evaluate(data_dir, name):
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    print(name, row['seed'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v6'))
    p.add_argument('--dataset', nargs='+', choices=DATASETS, default=DATASETS)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir, args.out, args.dataset)
