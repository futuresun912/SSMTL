"""Rebuild all V5 target comparisons and keep alternate training budgets separate."""
import argparse
from pathlib import Path
import numpy as np

from .v2_summary import ROOT, read, save, check, values, REGRESSION
from .v5_shallow import config_of, select, paths
from .v5_cover import SEEDS, REG, prior_shift


def validate_scores(row, tasks):
    auc = row['task_auc']
    if (len(auc) != tasks or not all(0 <= a <= 1 for a in (*auc, row['acc'], row['top1']))
            or not np.isclose(np.mean(auc), row['auc'], atol=1e-12, rtol=0)):
        raise ValueError('Expected valid binary scores and a macro AUC')
    if len(row['layers']) != 3 or any(not 0 <= layer[k] <= 1 for layer in row['layers']
                                      for k in ('weight_zero','neuron_zero')):
        raise ValueError('Expected three hidden layers')


def cover_rows(folder, design, extra=False):
    seeds = tuple(range(8111,8121)) if extra else SEEDS
    suffix = '_extra' if extra else ''
    records = read(folder/f'v5_cover_{design}{suffix}.jsonl')
    methods = ('v4',) if design == 'v4' else ('full','none','refit')
    if len(records) != len(methods)*len(seeds):
        raise ValueError('Missing or extra COVER fits')
    groups = {}
    for method in methods:
        rows = check([x for x in records if x['method']==method], seeds)
        groups[method] = rows
        for i, r in enumerate(rows):
            validate_scores(r,7)
            # An exact rounding tie in stratification can swap one class 3/5 slot.
            target = r.get('validation_counts')
            if method != 'v4' and (target not in ([146,195,25,2,6,12,14],[146,195,24,2,7,12,14])
                                   or groups['full'][i]['validation_counts'] != target):
                raise ValueError('Inconsistent validation counts')
            counts = ([344,397,141,37,74,99,108] if design=='sqrt'
                      else [437,585,74,5,20,36,43])
            if method == 'refit':
                counts = list(map(sum,zip(counts,target)))
                if (r['epochs'] != groups['full'][i]['best_epoch'] or 'history' in r
                        or 'val_auc' in r):
                    raise ValueError('Refit must follow the full model epoch choice')
            else:
                winner = max(r['history'],key=lambda h:h['auc'])
                if (winner['auc'],winner['epoch']) != (r['val_auc'],r['best_epoch']):
                    raise ValueError('Unexpected validation choice')
            if (r['design'] != ('sqrt' if design=='sqrt' else 'natural')
                    or r['counts'] != counts or not 0<=r['pooled_auc']<=1
                    or (r['gamma1'],r['gamma2']) != ((0.,0.) if method=='none' else
                                                      (REG.gamma1,REG.gamma2)) or r['phi'] != 2.):
                raise ValueError('Unexpected COVER design or training configuration')
            if method != 'v4':
                prior = prior_shift(target,counts).numpy() if design=='sqrt' else np.zeros(7)
                if not np.allclose(prior,r['prior']):
                    raise ValueError('Incorrect prior calibration')
    return groups


def deep_rows(folder, dataset):
    groups = {}
    for key,suffix in [('full',''), ('none','_control'), ('direct','_direct')]:
        seeds = SEEDS[:3] if key == 'direct' else SEEDS
        rows = check(read(folder/f'v5_deep_{dataset}{suffix}.jsonl'), seeds)
        for i,r in enumerate(rows):
            validate_scores(r,10 if dataset=='mnist' else 11)
            best = max(r['history'],key=lambda x:x['val_auc']+x['val_acc'])
            if (any(r[k] != v for k,v in best.items()) or r['dataset'] != dataset
                    or (r['gamma1'],r['gamma2']) != ((0.,0.) if key=='none' else (1e-6,1e-5))):
                raise ValueError('Unexpected deep model checkpoint')
            if key=='direct':
                ref = groups['full'][i]
                for k in ('epoch','auc','acc','top1','weight_zero','neuron_zero'):
                    if not np.isclose(r[k], ref[k], rtol=0, atol=1e-7):
                        raise ValueError('Direct replay differs from the analytical gradient path')
        groups[key] = rows
    return {k:groups[k] for k in ('full','none')}


def describe(name, design, method, rows, primary):
    out = dict(dataset=name, design=design, method=method, runs=len(rows),
               n_train=(sum(rows[0]['counts']) if name=='cover' else
                        (600 if name=='mnist' else 1200)))
    for k in ('acc','auc','top1'):
        x = values(rows,k)
        delta = x-values(primary,k)
        out.update({k:x.mean(), k+'_sd':x.std(ddof=1), 'delta_'+k:delta.mean(),
                    'wins_'+k:int((delta>1.e-10).sum()), 'losses_'+k:int((delta< -1.e-10).sum())})
    out['raw_auc'] = np.mean([x['raw']['auc'] for x in rows])
    out['pooled_auc'] = out['fixed_auc'] = out['auc_hits'] = ''
    if name == 'cover':
        out['pooled_auc'] = values(rows,'pooled_auc').mean()
        out['auc_hits'] = int((values(rows,'auc')>=.9566).sum())
        if 'control' in rows[0]:
            out['fixed_auc'] = np.mean([x['control']['auc'] for x in rows])
    for key, sizes in [('neuron_zero',(50,50,25)),('weight_zero',(2700,2500,1250))]:
        out[key] = (np.mean([np.average([l[key] for l in r['layers']],weights=sizes)
                             for r in rows]) if name=='cover' else values(rows,key).mean())
    return out


def summarize(folder):
    target = read(ROOT/'results/comparison.csv')
    primary, deep = {}, []
    for dataset in REGRESSION:
        dev, path = paths(folder,dataset)
        expected = select(dataset, read(dev))
        rows = check([r for r in read(path) if r['variant']=='full'], SEEDS)
        if any(config_of(r) != expected or int(r['converged']) != 1 or r['dataset']!=dataset
               or r['mode']!='full' or int(r['h'])!=2 or float(r['phi'])!=2. for r in rows):
            raise ValueError('Unexpected regression model')
        primary[dataset] = rows
    for dataset in ('mnist','ssd'):
        groups = deep_rows(folder,dataset)
        primary[dataset] = groups['full']
        for name,rows in groups.items():
            deep.append(describe(dataset,'natural',name,rows,groups['full']))
    for design in ('natural','v4','sqrt'):
        groups = cover_rows(folder,design)
        if design=='natural':
            primary['cover'] = groups['full']
        for name,rows in groups.items():
            deep.append(describe('cover',design,name,rows,primary['cover']))
    extra = cover_rows(folder,'sqrt',extra=True)
    for name,rows in extra.items():
        deep.append(describe('cover','sqrt_extra',name,rows,extra['full']))
    expected = {(n,k) for n in primary for k in
                (('nmse','mae','ev') if n in REGRESSION else ('acc','auc'))}
    if len(target)!=18 or {(r['dataset'],r['metric']) for r in target}!=expected:
        raise ValueError('Missing comparison target')
    return compare(target,primary), deep


def compare(target, models):
    comparison = []
    for r in target:
        n,k = r['dataset'],r['metric']
        x = values(models[n],k)
        ref = float(r['paper'])
        margin = (x-ref)*(-1 if k in ('mae','nmse') else 1)
        comparison.append(dict(dataset=n,metric=k,direction=r['direction'],paper=ref,
                               mean=x.mean(),sd=x.std(ddof=1),margin=margin.mean(),
                               meets=int(margin.mean()>=0),splits_met=int((margin>=0).sum()),
                               runs=len(x)))
    return comparison


def refit_scores(folder):
    """All seven datasets evaluated with the enlarged final fit, including COVER options."""
    all_rows = read(folder/'v5_shallow_refit_others.csv')+read(folder/'v5_shallow_refit.csv')
    models = {}
    for name in REGRESSION:
        fit = check([x for x in all_rows if x['dataset']==name and x['variant']=='full'
                     and int(x['seed']) in SEEDS], SEEDS)
        config = select(name,read(paths(folder,name)[0]))
        sizes = (4684,1191) if name=='parkinsons' else (800,200)
        if any((int(r['n_train']),int(r['n_test']))!=sizes or config_of(r)!=config
               or r['converged']!='1' or r['mode']!='full' for r in fit):
            raise ValueError('Unexpected refit sample size or model')
        models[name] = fit
    for name in ('mnist','ssd'):
        base = check(read(folder/f'v5_deep_{name}.jsonl'),SEEDS)
        rows = check(read(folder/f'v5_refit_{name}.jsonl'),SEEDS)
        sizes = (800,200) if name=='mnist' else (1600,400)
        for r,b in zip(rows,base):
            validate_scores(r,10 if name=='mnist' else 11)
            if (r['dataset']!=name or (r['n_train'],r['n_test'])!=sizes or 'history' in r
                    or any(r[k]!=b[k] for k in ('gamma1','gamma2','phi','epoch','lr'))):
                raise ValueError('Incorrect final fit or epoch choice')
        models[name] = rows
    result = []
    for design in ('natural','sqrt'):
        models['cover'] = cover_rows(folder,design)['refit']
        result.extend(dict(cover_training=design, **row)
                      for row in compare(read(ROOT/'results/comparison.csv'),models))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/v5'))
    out = p.parse_args().out
    main, deep = summarize(out)
    save(out/'v5_comparison.csv',main)
    save(out/'v5_deep_summary.csv',deep)
    print(sum(x['meets'] for x in main), '/ 18 at the original training budget')
    refit = refit_scores(out)
    save(out/'v5_refit_comparison.csv',refit)
    for arm in ('natural','sqrt'):
        print(sum(x['meets'] for x in refit if x['cover_training']==arm),
              '/ 18 with train + validation, COVER',arm)
