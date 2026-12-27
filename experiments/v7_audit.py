"""Audit all V7 COVER models and recover both seven-dataset comparisons."""
import argparse
from pathlib import Path

import numpy as np

from .v2_summary import ROOT, read, save, check, values, REGRESSION, CLASSIFICATION
from .v5_audit import compare, validate_scores
from .v5_cover import prior_shift
from .v6_audit import COHORTS, summarize_scores, validate_run
from .v7_base import full_models
from .v7_cover import DESIGNS, DEV, SEEDS, PENALTIES, config
from .v7_geometric import ARMS, EXTRA, settings, FIGURES, FRESH, figure_settings

TRAIN = dict(natural=[437,585,74,5,20,36,43],classmed=[344,397,141,37,74,99,108])
HOLDOUT = ([146,195,24,2,7,12,14],[146,195,25,2,6,12,14])


def validate(row,design,options=config):
    seed,arm = row['seed'],row['arm']
    dev = seed in DEV
    cfg = options(seed,arm)
    if (row['config']!=cfg or row['design']!=design or row['counts']!=TRAIN[design]
            or row['val_counts'] not in HOLDOUT or row['eval_counts'] not in HOLDOUT
            or row['split']!=('validation' if dev else 'test')
            or (dev and row['eval_counts']!=row['val_counts'])):
        raise ValueError('Inconsistent dataset, evaluation split or training settings')
    expected = np.zeros(7) if design=='natural' else prior_shift(row['val_counts'],row['counts']).numpy()
    if not np.array_equal(row['prior'],expected):
        raise ValueError('Unexpected class prior')
    validate_scores(row,7)
    for key in ('raw',) if options is not config else ('raw','teacher'):
        validate_scores(dict(row[key],layers=row['layers']),7)
    if not 0<=row['pooled_auc']<=1:
        raise ValueError('Invalid pooled AUC')
    for stage in ('initial','layers'):
        layers = row[stage]
        if len(layers)!=3:
            raise ValueError('Expected three hidden layers')
        for layer,width in zip(layers,(50,50,25)):
            if (layer['net_count']!=21 or not 0<layer['unit_count']<=21*width or
                    any(not -1.000000000001<=layer[k]<=1.000000000001 for k in ('net_r','unit_r'))
                    or not 0<=layer['neuron_zero']<=layer['weight_zero']<=1):
                raise ValueError('Invalid zero counts or correlation statistics')


def groups(data,plan):
    if len(data)!=sum(map(len,plan.values())):
        raise ValueError('Missing or extra fits')
    return {arm:check([r for r in data if r['arm']==arm],seeds) for arm,seeds in plan.items()}


def paired(old,new,design):
    rows = []
    for ref,cur in zip(check(old,SEEDS),new):
        validate_run(ref,design)
        if (ref['arm']!='full' or ref['soft_weight']!=.6 or ref['seed']!=cur['seed']
                or ref['val_counts']!=cur['val_counts'] or ref['test_counts']!=cur['eval_counts']):
            raise ValueError('Unmatched V6 comparator')
        rows.append(ref['results'][str(ref['selection']['joint'])])
    return rows


def contrasts(base,rows,design,reference):
    summary = dict(design=design,reference=reference,runs=len(rows))
    for key in ('acc','auc','top1'):
        diff = values(rows,key)-values(base,key)
        summary.update({f'delta_{key}':diff.mean(),f'sd_{key}':diff.std(ddof=1),
                        f'wins_{key}':int((diff>1.e-12).sum()),f'losses_{key}':int((diff< -1.e-12).sum())})
    return summary


def effects(design,panel):
    """Measure the size and sign of each term-removal contrast on paired fits."""
    result = []
    for key in ('net_r','unit_r','neuron_zero','weight_zero'):
        control = 'feature' if key.endswith('_r') else 'task'
        for j in range(3):
            full,partial = (np.array([x['layers'][j][key] for x in panel[arm]
                                      if x['seed'] in FRESH]) for arm in ('full',control))
            delta = full-partial
            result.append(dict(design=design,metric=key,layer=j+1,control=control,
                               full=full.mean(),partial=partial.mean(),delta=delta.mean(),
                               sd=delta.std(ddof=1),greater=int((delta>0).sum()),
                               equal=int((delta==0).sum()),runs=len(delta)))
    return result


def cover(out):
    models,summary,geo,deltas,figures = {},[],[],[],[]
    holdout,starts = {},{}
    contrasts_by_layer = []
    for design in DESIGNS:
        dev = check(read(out/f'v7_cover_{design}_dev.jsonl'),DEV)
        if any(r['arm']!='full' for r in dev):
            raise ValueError('Expected full model on development splits')
        main = groups(read(out/f'v7_cover_{design}.jsonl'),
                      {k:SEEDS if k=='full' else SEEDS[:5] for k in PENALTIES})
        study = groups(read(out/f'v7_geometric_{design}.jsonl'),
                       {k:DEV+SEEDS+EXTRA if k=='geometric' else EXTRA for k in ARMS})
        panel = groups(read(out/f'v7_figures_{design}.jsonl'),
                       {k:DEV+FRESH if k=='full' else FRESH for k in FIGURES})
        for options,arms in [(config,dict(development=dev,**main)),(settings,study),
                             (figure_settings,panel)]:
            for rows in arms.values():
                for r in rows:
                    validate(r,design,options)
                    counts = r['val_counts'],r['eval_counts']
                    if holdout.setdefault(r['seed'],counts)!=counts:
                        raise ValueError('Holdout counts differ across matched arms')
                    key = options,r['config']['init'],tuple(r['config'].get('scale',[]))
                    if starts.setdefault(key,r['initial'])!=r['initial']:
                        raise ValueError('Inconsistent initialization')
        full = models[design] = main['full']
        old = paired(read(out/f'v7_pair_{design}.jsonl'),full,design)
        for ref,base in [('v6',old),('teacher',[r['teacher'] for r in full])]:
            deltas.append(contrasts(base,full,design,ref))
        summary.append(summarize_scores(dev,design,'full','fixed16','development'))
        for arm,rows in main.items():
            slices = dict(COHORTS,matched=slice(5)) if arm=='full' else {'matched':slice(5)}
            for name,sl in slices.items():
                summary.append(summarize_scores(rows[sl],design,arm,'fixed16',name))
        fixed = study['geometric']
        geo.append(summarize_scores(check([x for x in fixed if x['seed'] in DEV],DEV),
                                    design,'geometric','fixed14','development'))
        matched = check([x for x in fixed if x['seed'] in SEEDS],SEEDS)
        for name,sl in COHORTS.items():
            summary.append(summarize_scores(old[sl],design,'v6','joint',name))
            geo.append(summarize_scores(matched[sl],design,'geometric','fixed14',name))
        for arm,rows in study.items():
            extra = check([x for x in rows if x['seed'] in EXTRA],EXTRA)
            geo.append(summarize_scores(extra,design,arm,'fixed14','confirmation'))
        contrasts_by_layer.extend(effects(design,panel))
        for arm,rows in panel.items():
            if arm=='full':
                val = check([x for x in rows if x['seed'] in DEV],DEV)
                figures.append(summarize_scores(val,design,arm,'fixed14','development'))
            extra = check([x for x in rows if x['seed'] in FRESH],FRESH)
            figures.append(summarize_scores(extra,design,arm,'fixed14','confirmation'))
    return models,summary,geo,deltas,figures,contrasts_by_layer


def build(out):
    learned,summary,geo,deltas,figures,by_layer = cover(out)
    models = full_models(out)
    target = read(ROOT/'results/comparison.csv')
    keys = {(n,m) for n in REGRESSION+CLASSIFICATION for m in (
        ('nmse','mae','ev') if n in REGRESSION else ('acc','auc'))}
    if len(target)!=18 or {(x['dataset'],x['metric']) for x in target}!=keys:
        raise ValueError('Unexpected paper targets')
    result = []
    for design,rows in learned.items():
        models['cover'] = rows
        for name,sl in COHORTS.items():
            scores = compare(target,{k:v[sl] for k,v in models.items()})
            result.extend(dict(design=design,cohort=name,**r) for r in scores)
    return {'comparison':result,'cover_summary':summary,'geometric_summary':geo,
            'figures_summary':figures,'paired':deltas,'figure_effects':by_layer}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/v7'))
    args = p.parse_args()
    tables = build(args.out)
    for name,rows in tables.items():
        save(args.out/f'v7_{name}.csv',rows)
    for design in DESIGNS:
        for cohort in COHORTS:
            rows = [r for r in tables['comparison'] if (r['design'],r['cohort'])==(design,cohort)]
            print(design,cohort,sum(r['meets'] for r in rows),'of',len(rows))
