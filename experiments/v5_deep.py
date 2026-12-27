"""Repeat the V4 MNIST/SSD settings on the same seed block as V5 COVER."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ssmtl.deep import Penalty
from .v4_deep import run
from .v5_cover import SEEDS


def replay(folder, out, dataset, control=False, direct=False, seeds=SEEDS):
    with np.load(folder/f'{dataset}.npz') as source:
        x, y = source['X'], source['y']
    reg = Penalty(0., 0.) if control else Penalty(1.e-6, 1.e-5)
    suffix = '_control' if control else '_direct' if direct else ''
    out.mkdir(parents=True, exist_ok=True)
    with (out/f'v5_deep_{dataset}{suffix}.jsonl').open('w') as f:
        for seed in seeds:
            r = run(dataset, x, y, seed, reg, direct=direct)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(dataset, seed, suffix, r['epoch'], round(r['seconds'], 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    p.add_argument('--dataset', nargs='+', choices=('ssd','mnist'), default=['ssd','mnist'])
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    p.add_argument('--direct', action='store_true', help='Run the optional direct gradient check')
    args = p.parse_args()
    torch.set_num_threads(1)
    for dataset in args.dataset:
        for control in ([False] if args.direct else [False, True]):
            replay(args.data_dir, args.out, dataset, control, args.direct, args.seeds)
