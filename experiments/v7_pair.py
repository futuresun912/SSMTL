"""Frozen V6 smoothed networks on the same 20 V7 COVER draws."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .v6_extensions import smooth
from .v7_cover import SEEDS,DESIGNS


def run(data_dir,out):
    out.mkdir(exist_ok=True,parents=True)
    with np.load(data_dir/'cover.npz') as data:
        x,y = data['X'],data['y']
    for design in DESIGNS:
        with (out/f'v7_pair_{design}.jsonl').open('w') as stream:
            for seed in SEEDS:
                record = smooth(x,y,seed,design)
                print(json.dumps(record,allow_nan=False),file=stream,flush=True)
                print(design,seed,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v7'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir,args.out)
