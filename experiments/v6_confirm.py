"""Fresh COVER splits for the frozen hard-label and neighborhood-smoothed models."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .v2_summary import read,save,check
from .v6_cover import prepare,evaluate
from .v6_extensions import DESIGNS,smooth
from .v6_audit import POLICIES,summarize_scores,validate_run

SEEDS = tuple(range(9201,9211))


def confirm(x,y):
    for seed in SEEDS:
        for design in DESIGNS:
            data = prepare(x,y,seed,design)
            for arm in ('full','smooth'):
                row = (smooth(x,y,seed,design,data) if arm=='smooth' else
                       dict(soft_weight=0.,**evaluate(data,design,seed)))
                yield row


def summarize(rows):
    if len(rows)!=len(SEEDS)*len(DESIGNS)*2:
        raise ValueError('Incomplete confirmation')
    summary = []
    initial = rows[0]['initial']
    splits = {}
    for name in DESIGNS:
        for arm,alpha in [('full',0.),('smooth',.6)]:
            selected = check([r for r in rows if r['design']==name and r['soft_weight']==alpha],SEEDS)
            for row in selected:
                validate_run(row,name)
                key = (row['test_counts'],row['val_counts'])
                if (row['initial']!=initial or row['arm']!='full' or
                        key!=splits.setdefault(row['seed'],key)):
                    raise ValueError('Inconsistent confirmation run')
            for policy in POLICIES:
                fits = [r['results'][str(r['selection'][policy])] for r in selected]
                summary.append(summarize_scores(fits,name,arm,policy,'confirmation'))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('runs/v6'))
    p.add_argument('--summary',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    path = args.out/'v6_confirm.jsonl'
    if not args.summary:
        with np.load(args.data_dir/'cover.npz') as f, path.open('w') as stream:
            for row in confirm(f['X'],f['y']):
                print(json.dumps(row,allow_nan=False),file=stream,flush=True)
                print(row['seed'],row['design'],row['soft_weight'],flush=True)
    save(args.out/'v6_confirm_summary.csv',summarize(read(path)))
