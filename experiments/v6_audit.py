"""Recompute V6 mean targets and strict joint counts, without searching across protocols."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .v2_summary import ROOT, read, save, check, values
from .v5_audit import compare, validate_scores
from .v5_cover import prior_shift
from .v6_baseline import REGRESSION, DEEP
from .v6_cover import ARMS, PENALTIES, SEEDS, START, DIRECTIONS, choose, directions
from .v6_voice import summarize as voice_summary, select as voice_select

DESIGNS = ('natural','sqrt','classmed')
COHORTS = {'first':slice(10), 'second':slice(10,None), 'combined':slice(None)}
POLICIES = ('fixed','validation','joint')


def check_history(row):
    history = row['history']
    if row['selection'] != choose(history):
        raise ValueError('Checkpoint was not selected by the specified rule')
    for item in history:
        if set(item) != {'epoch','val_auc','trends','layers'}:
            raise ValueError('Unexpected validation field')
        if item['trends'] != sum(directions(item['layers']).values()):
            raise ValueError('Inconsistent trend count')


def validate_run(row, design):
    arm = row['arm']
    if arm not in PENALTIES:
        raise ValueError("Unknown training arm")
    counts = [437,585,74,5,20,36,43] if design=='natural' else [344,397,141,37,74,99,108]
    prior = np.zeros(7) if design=='natural' else prior_shift(row['val_counts'],counts).numpy()
    if (row['counts'] != counts or row['design'] != design or
            not np.array_equal(row['prior'],prior) or
            row['init'] != (row['seed'] if arm=='varied' else START) or
            sum(row['val_counts']) != 400 or sum(row['test_counts']) != 400 or
            row['penalties'] != [asdict(p) for p in PENALTIES[arm]]):
        raise ValueError('Inconsistent sampling, initialization or penalty')
    check_history(row)
    if set(row['results']) != {str(e) for e in row['selection'].values()}:
        raise ValueError('Expected exactly the selected test evaluations')
    hist = {h['epoch']:h for h in row['history']}
    for epoch, result in row['results'].items():
        validate_scores(result,7)
        if result['layers'] != hist[int(epoch)]['layers']:
            raise ValueError('The test network differs from the selected checkpoint')


def load_runs(out,design):
    data = read(out/f'v6_cover_{design}.jsonl')
    arms = {name:check([x for x in data if x['arm']==name],
                       SEEDS if name=='full' else SEEDS[:5]) for name in ARMS}
    if len(data)!=sum(map(len,arms.values())):
        raise ValueError('Unexpected arm')
    for row in data:
        validate_run(row,design)
        if row['arm']!='varied' and row['initial']!=arms['full'][0]['initial']:
            raise ValueError('Fixed starts differ')
    return arms


def summarize_scores(scores, design, arm, policy, cohort):
    n = len(scores)
    out = dict(design=design,arm=arm,policy=policy,cohort=cohort,runs=n)
    for key in ['acc','auc','top1']:
        x = values(scores,key)
        out[key],out[key+'_sd'] = x.mean(),x.std(ddof=1)
    for i,a in enumerate(np.mean([r['task_auc'] for r in scores],axis=0),1):
        out[f'auc_{i}'] = a
    passes = []
    for key,sign in DIRECTIONS.items():
        v = np.asarray([[w[key] for w in x['layers']] for x in scores],dtype=float)
        if v.shape != (n,3) or not np.isfinite(v).all():
            raise ValueError('Missing or invalid layer statistic')
        for j,col in enumerate(v.T,1):
            out[f'{key}_{j}'] = col.mean()
        ok = (np.diff(v,axis=1)*sign>0).all(axis=1)
        passes.append(ok)
        out[key+'_strict'] = int(ok.sum())
    structure = np.all(passes,axis=0)
    prediction = (values(scores,'auc')>=.9566)&(values(scores,'acc')>=.8904)
    out.update(all_strict=int(structure.sum()),both_scores=int(prediction.sum()),
               simultaneous=int((prediction & structure).sum()))
    return out


def cover(out):
    learned, summary = {}, []
    reference = None
    for design in DESIGNS:
        groups = load_runs(out,design)
        holdouts = [(r['val_counts'],r['test_counts']) for r in groups['full']]
        if reference is None:
            reference = holdouts
        elif reference!=holdouts:
            raise ValueError('Holdout counts differ between training designs')
        for arm,rows in groups.items():
            for policy in POLICIES:
                models = [r['results'][str(r['selection'][policy])] for r in rows]
                if arm=='full' and policy=='joint':
                    learned[design] = models
                blocks = dict(COHORTS,matched=slice(5)) if arm=='full' else {'matched':slice(5)}
                for cohort,sl in blocks.items():
                    summary.append(summarize_scores(models[sl],design,arm,policy,cohort))
        if design!='classmed':
            old = check(read(out/f'v6_baseline_cover_{design}.jsonl'),SEEDS)
            for k,row in enumerate(old):
                validate_scores(row,7)
                if (row['counts']!=groups['full'][k]['counts'] or
                        row['validation_counts']!=holdouts[k][0] or row['n_train']!=1200):
                    raise ValueError('Mismatched baseline')
            for cohort,sl in COHORTS.items():
                summary.append(summarize_scores(old[sl],design,'v5','validation',cohort))
    return learned,summary


def build(out):
    models = {}
    for name in REGRESSION + DEEP:
        rows = check(read(out/f'v6_baseline_{name}.jsonl'),SEEDS)
        n = 1200 if name=='ssd' else 600
        for row in rows:
            if (row['dataset'] != name or
                    (row['n_train'],row['n_val'],row['n_test']) != (n,n//3,n//3)):
                raise ValueError('Original split required')
            if name in DEEP:
                validate_scores(row,10 if name=='mnist' else 11)
                chosen = max(row['history'],key=lambda r:r['val_acc']+r['val_auc'])
                if chosen['epoch'] != row['epoch']:
                    raise ValueError('Unexpected deep checkpoint')
            elif row['converged'] != 1 or row['variant']!='full':
                raise ValueError('Expected converged full model')
        models[name] = rows
    voice = read(out/'v6_voice.csv')
    voice_summary(voice,voice_select(read(out/'v6_voice_dev.csv')))
    models['parkinsons'] = check([x for x in voice if x['variant']=='full'],SEEDS)
    learned,summary = cover(out)
    target = read(ROOT/'results/comparison.csv')
    keys = {(n,m) for n in list(models)+['cover'] for m in (
        ('acc','auc') if n in DEEP+('cover',) else ('nmse','mae','ev'))}
    if len(target)!=18 or {(x['dataset'],x['metric']) for x in target}!=keys:
        raise ValueError('Unexpected target set')
    result = []
    for design in DESIGNS:
        models['cover'] = learned[design]
        for cohort,sl in COHORTS.items():
            subset = {k:v[sl] for k,v in models.items()}
            scores = compare(target,subset)
            for r in scores:
                # Count using the individual values before rounding.
                a = values(subset[r['dataset']],r['metric'])
                r['splits_met'] = int(np.sum((a-r['paper'])*(-1 if r['direction']=='min' else 1)>=0))
                result.append(dict(design=design,cohort=cohort,**r))
    return result,summary


def supplementary(out,main):
    """Keep exploratory interventions separate, including the 400-row refit increase."""
    extra,summary = [],[]
    for design in ('natural','classmed'):
        base = load_runs(out,design)['full']
        soft = check(read(out/f'v6_smooth_{design}.jsonl'),SEEDS)
        refit = check(read(out/f'v6_refit_{design}.jsonl'),SEEDS)
        for s,r,b in zip(soft,refit,base):
            validate_run(s,design)
            validate_scores(r,7)
            counts = np.add(b['counts'],b['val_counts'])
            prior = (np.zeros(7) if design=='natural' else
                     prior_shift(b['val_counts'],counts).numpy())
            if (s['soft_weight']!=.6 or s['arm']!='full' or s['initial']!=b['initial']
                    or s['test_counts']!=b['test_counts'] or s['val_counts']!=b['val_counts']
                    or r['epoch']!=b['selection']['joint'] or r['design']!=design
                    or not np.array_equal(counts,r['counts']) or r['test_counts']!=b['test_counts']
                    or not np.array_equal(prior,r['prior'])):
                raise ValueError('Mismatched exploratory run')
        for cohort,sl in COHORTS.items():
            for policy in POLICIES:
                block = [s['results'][str(s['selection'][policy])] for s in soft[sl]]
                summary.append(summarize_scores(block,design,'smooth',policy,cohort))
            summary.append(summarize_scores(refit[sl],design,'refit','joint',cohort))
            for method in ('smooth','refit'):
                # The joint policy is fixed for all target comparisons.
                block = (refit[sl] if method=='refit' else
                         [s['results'][str(s['selection']['joint'])] for s in soft[sl]])
                previous = [r for r in main if r['design']==design and r['cohort']==cohort]
                for row in previous:
                    converted = dict(intervention=method,**row)
                    if row['dataset']=='cover':
                        x = values(block,row['metric'])
                        converted.update(mean=x.mean(),sd=x.std(ddof=1),margin=x.mean()-row['paper'],
                                         meets=int(x.mean()>=row['paper']),
                                         splits_met=int((x>=row['paper']).sum()))
                    extra.append(converted)
    return extra,summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/v6'))
    p.add_argument('--extensions',action='store_true')
    args = p.parse_args()
    results,summary = build(args.out)
    save(args.out/'v6_comparison.csv',results)
    save(args.out/'v6_cover_summary.csv',summary)
    if args.extensions:
        extra,arms = supplementary(args.out,results)
        save(args.out/'v6_extensions_comparison.csv',extra)
        save(args.out/'v6_extensions_summary.csv',arms)
    for design in DESIGNS:
        for group in COHORTS:
            hits = sum(r['meets'] for r in results if r['design']==design and r['cohort']==group)
            print(design,group,hits,'/18')
