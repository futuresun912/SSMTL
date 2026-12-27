"""Post-confirmation ablations with identical smoothed targets and paired minibatches."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .v2_summary import check, read, save
from .v5_cover import transform
from .v6_audit import POLICIES, summarize_scores, validate_run
from .v6_confirm import SEEDS
from .v6_cover import evaluate
from .v6_extensions import DESIGNS, neighbor_targets
from .v6_sampling import sample

CONTROLS = ('table','four','feature','task','varied')


def controls(x,y,design):
    for seed in SEEDS:
        tr,va,te = sample(x,y,seed,design)
        parts,_ = transform([x[tr],x[va],x[te]],y[tr],seed)
        data = (*parts,y[tr],y[va],y[te])
        teacher = neighbor_targets(x[tr],y[tr])
        for arm in CONTROLS:
            yield dict(soft_weight=.6,**evaluate(data,design,seed,arm,teacher=teacher))


def summarize(out,design):
    refs = check([r for r in read(out/'v6_confirm.jsonl')
                  if r['design']==design and r['soft_weight']==.6], SEEDS)
    data = read(out/f'v6_controls_{design}.jsonl')
    if len(data) != len(CONTROLS)*len(SEEDS):
        raise ValueError('Unexpected number of controls')
    result = []
    for arm in ('full',*CONTROLS):
        rows = refs if arm=='full' else check([r for r in data if r['arm']==arm],SEEDS)
        for row,base in zip(rows,refs):
            validate_run(row,design)
            keys = ['counts','test_counts','val_counts','prior','soft_weight']
            if arm!='varied':
                keys.append('initial')
            if row['arm']!=arm or any(row[k]!=base[k] for k in keys):
                raise ValueError('Unmatched control')
        for policy in POLICIES:
            scores = [r['results'][str(r['selection'][policy])] for r in rows]
            result.append(summarize_scores(scores,design,arm,policy,'confirmation'))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v6'))
    parser.add_argument('--designs',nargs='+',choices=DESIGNS,default=DESIGNS)
    parser.add_argument('--summary',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.summary:
        with np.load(args.data_dir/'cover.npz') as f:
            x,y = f['X'],f['y']
        for design in args.designs:
            with (args.out/f'v6_controls_{design}.jsonl').open('w') as stream:
                for row in controls(x,y,design):
                    print(json.dumps(row,allow_nan=False),file=stream,flush=True)
                    print(design,row['seed'],row['arm'],flush=True)
    for design in args.designs:
        save(args.out/f'v6_controls_{design}.csv',summarize(args.out,design))
