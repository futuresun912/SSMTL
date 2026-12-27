"""Validate V8 split records and compare complete panels without best-of-test selection."""
import argparse
from pathlib import Path

import numpy as np

from .v2_summary import ROOT, read, check, save, values, REGRESSION, CLASSIFICATION
from .v5_audit import compare, validate_scores
from .v5_cover import prior_shift
from .v6_audit import COHORTS, summarize_scores
from .v7_audit import TRAIN, HOLDOUT, contrasts
from . import v7_cover, v8_active, v8_base, v8_depth, v8_cover, v8_speed, v8_stable
from .v8_cover import SEEDS, DEV, DESIGNS


def validate(row,design,dev=False):
    arm,seed = row['arm'],row['seed']
    if arm not in ('v7','v8') or row['design']!=design or design not in DESIGNS:
        raise ValueError('Unexpected model or sampling design')
    cfg = v8_cover.config(seed) if arm=='v8' else v7_cover.config(seed,'full')
    n = 1600 if design=='budget1600' else 1200
    counts = row['counts']
    if (row['config']!=cfg or len(counts)!=7 or sum(counts)!=n
            or any(type(c) is not int or c<2 for c in counts)
            or (design in TRAIN and counts!=TRAIN[design])
            or row['split']!=('validation' if dev else 'test')
            or seed not in (DEV if dev else SEEDS) or row['eval_counts'] not in HOLDOUT):
        raise ValueError('Unexpected split, label count or model settings')
    if design=='classmed':
        if row['val_counts'] not in HOLDOUT:
            raise ValueError('Missing calibration data')
        prior = prior_shift(row['val_counts'],counts).numpy()
    else:
        if row['val_counts'] is not None:
            raise ValueError('Unexpected calibration data')
        prior = np.zeros(7)
    if (not np.array_equal(prior,row['prior']) or not 0<row['fit_cpu']<np.inf
            or not 0<=row['pooled_auc']<=1):
        raise ValueError('Invalid prior, AUC or time')
    validate_scores(row,7)
    for source in ('raw','teacher'):
        validate_scores(dict(row[source],layers=row['layers']),7)
    for stage in ('initial','layers'):
        if len(row[stage])!=3:
            raise ValueError('Expected three hidden layers')
        for layer,width,inputs in zip(row[stage],(50,50,25),(54,50,50)):
            if (not 0<=layer['neuron_zero']<=layer['weight_zero']<=1 or layer['net_count']!=21
                    or not 0<layer['unit_count']<=21*width
                    or any(not abs(layer[k])<=1.000000000001 for k in ('net_r','unit_r'))):
                raise ValueError('Invalid layer statistic')
            for key,total in [('weight_zero',width*inputs*7),('neuron_zero',width*7)]:
                value = layer[key]*total
                if abs(round(value)-value)>1.e-8:
                    raise ValueError('Zero fraction must correspond to a whole count')


def describe(rows,design,arm,cohort):
    data = summarize_scores(rows,design,arm,'fixed14' if arm=='v8' else 'fixed16',cohort)
    data.update(teacher_auc=np.mean([r['teacher']['auc'] for r in rows]),
                pooled_auc=values(rows,'pooled_auc').mean(),
                raw_auc=np.mean([r['raw']['auc'] for r in rows]),
                train_rows=sum(rows[0]['counts']))
    return data


def cover(out):
    dev = check(read(out/'v8_cover_natural_dev.jsonl'),DEV)
    for row in dev:
        validate(row,'natural',True)
        if row['arm']!='v8':
            raise ValueError('Development panel must contain V8 fits')
    summary = [describe(dev,'natural','v8','development')]
    models,deltas,holdout,starts = {},[],{},{}
    for design in DESIGNS:
        rows = read(out/f'v8_cover_{design}.jsonl')
        for row in rows:
            validate(row,design)
        v8 = check([r for r in rows if r['arm']=='v8'],SEEDS)
        if design=='active':
            if len(rows)!=len(SEEDS):
                raise ValueError('Unexpected duplicate V7 active fits')
            v7 = check(read(out/'v8_active.jsonl'),SEEDS)
            v8_active.summarize(v7)
        else:
            v7 = check([r for r in rows if r['arm']=='v7'],SEEDS)
        for old,new in zip(v7,v8):
            seed = new['seed']
            if any(new[k]!=old[k] for k in ('counts','prior','eval_counts','seed')):
                raise ValueError('V7 and V8 budgets or holdouts differ')
            if holdout.setdefault(seed,new['eval_counts'])!=new['eval_counts']:
                raise ValueError('Unmatched test counts')
            if starts.setdefault(seed,new['initial'])!=new['initial']:
                raise ValueError('Initial networks differ between designs')
        for arm,panel in [('v7',v7),('v8',v8)]:
            for cohort,sl in COHORTS.items():
                summary.append(describe(panel[sl],design,arm,cohort))
        models[design] = v8
        deltas.append(contrasts(v7,v8,design,'v7'))
        deltas.append(contrasts([r['teacher'] for r in v8],v8,design,'teacher'))
        if design!='natural':
            deltas.append(contrasts(models['natural'],v8,design,'v8_natural'))
    return models,summary,deltas


def comparison(out,learned):
    targets = read(ROOT/'results/comparison.csv')
    keys = {(n,m) for n in REGRESSION+CLASSIFICATION for m in (
            ('nmse','mae','ev') if n in REGRESSION else ('acc','auc'))}
    if len(targets)!=18 or {(t['dataset'],t['metric']) for t in targets}!=keys:
        raise ValueError('Missing or repeated paper target')
    base = v8_base.full_models(out)
    result = []
    for voice,panel in [('original',base['parkinsons']),('recalibrated',v8_base.voice_models(out))]:
        for design in DESIGNS:
            models = dict(base,parkinsons=panel,cover=learned[design])
            for cohort,sl in COHORTS.items():
                part = {k:v[sl] for k,v in models.items()}
                for row in compare(targets,part):
                    subset = part[row['dataset']]
                    result.append(dict(voice=voice,design=design,cohort=cohort,
                                       first_seed=subset[0]['seed'],last_seed=subset[-1]['seed'],**row))
    return result


def build(out):
    learned,summary,deltas = cover(out)
    return dict(comparison=comparison(out,learned),cover_summary=summary,paired=deltas)


def check_table(path,expected):
    archived = read(path)
    if len(archived)!=len(expected):
        raise ValueError(f'{path}: wrong number of rows')
    for i,(stored,row) in enumerate(zip(archived,expected),start=2):
        if stored.keys()!=row.keys():
            raise ValueError(f'{path}: unexpected fields')
        for k,v in row.items():
            if isinstance(v,(float,np.floating)):
                match = np.isclose(float(stored[k]),v,rtol=1.e-11,atol=1.e-13)
            else:
                match = stored[k]==str(v)
            if not match:
                raise ValueError(f'{path}: row {i} column {k} disagrees with split records')


def verify(out,*,check_only=False):
    """Recompute every summary in one process and validate the timing archives."""
    base,timing,components = v8_base.summarize(out)
    depth,effects = v8_depth.summarize(read(out/'v8_depth.jsonl'),read(out/'v8_depth_starts.jsonl'))
    active = v8_active.summarize(read(out/'v8_active_dev.jsonl'),dev=True)
    active += v8_active.summarize(read(out/'v8_active.jsonl'))
    v8_speed.ratios(read(out/'v8_speed.csv'))
    v8_speed.ratios(read(out/'v8_fast.csv'))
    tables = dict(base_summary=base,base_timing=timing,base_components=components,
                  voice_summary=v8_base.voice_summary(out),depth_summary=depth,depth_effects=effects,
                  stable_summary=v8_stable.summarize(read(out/"v8_stable.jsonl")),
                  acquired_summary=v8_stable.summarize(read(out/"v8_acquired.jsonl"),v8_stable.ACQUIRED),
                  active_summary=active,**build(out))
    for name,rows in tables.items():
        fn = check_table if check_only else save
        fn(out/f'v8_{name}.csv',rows)
    for voice in ('original','recalibrated'):
        for design in DESIGNS:
            hits = [sum(r['meets'] for r in tables['comparison'] if
                        (r['voice'],r['design'],r['cohort'])==(voice,design,cohort))
                    for cohort in COHORTS]
            print(voice,design,'first, second, combined',*hits)
    return tables


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--check',action='store_true',help='Check existing tables without rewriting')
    args = parser.parse_args()
    verify(args.out,check_only=args.check)
