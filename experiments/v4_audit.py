"""Rebuild the 18 targets and paired summaries with one primary fit per split."""
import argparse
from pathlib import Path
import numpy as np
from .v2_summary import ROOT, read, save, check, values, REGRESSION, CLASSIFICATION
from .v4_shallow import SEEDS, MODES, settings, candidates


def classification(folder, name, control=False):
    if name == 'cover':
        rows = [r for r in read(folder/'v4_cover.jsonl')
                if r['variant'] == ('none' if control else 'full')]
    else:
        suffix = '_control' if control else ''
        rows = read(folder/f'v4_deep_{name}{suffix}.jsonl')
    rows = check(rows, SEEDS)
    for r in rows:
        if name == 'cover':
            if (r['n_train'], r['n_val'], r['n_test']) != (1200, 400, 400):
                raise ValueError('Unexpected primary sample budget')
            best = max(r['history'], key=lambda x: x['auc'])
            if best['epoch'] != r['best_epoch']:
                raise ValueError('Expected the first validation AUC winner')
        else:
            best = max(r['history'], key=lambda x: x['val_acc']+x['val_auc'])
            if any(best[k] != r[k] for k in best):
                raise ValueError('Validation winner mismatch')
        expected = (0.,0.) if control else ((1e-4,1e-4) if name == 'cover' else (1e-6,1e-5))
        if ((r['gamma1'],r['gamma2']) != expected or r['dataset'] != name or r['phi'] != 2.
                or not all(0. <= a <= 1. for a in (*r['task_auc'],r['acc'],r['top1'])) or
                len(r['task_auc']) != {'cover':7, 'mnist':10, 'ssd':11}[name] or
                abs(np.mean(r['task_auc']) - r['auc']) > 1e-10 or len(r['layers']) != 3):
            raise ValueError('Incorrect classification protocol')
    return rows


def validate_preset(folder, name):
    """Check the frozen choice against validation data alone."""
    records = read(folder/f'v4_shallow_{name}_dev.csv')
    choices = list(candidates(name))
    if len(records) != len(choices)*6:
        raise ValueError('Incomplete development sweep')
    curve = []
    for key in choices:
        r = check([x for x in records if (x['features_map'], float(x['gamma1']),
                   float(x['gamma2'])) == key], range(7501, 7507))
        if any(x['dataset'] != name or 'nmse' in x or x['converged'] != '1' for x in r):
            raise ValueError('Invalid development fit')
        curve.append((key, values(r, 'val_nmse').mean(), values(r, 'row_zero').mean()))
    limit = 1.005 * min(x[1] for x in curve)
    choice = max((x for x in curve if x[1] <= limit), key=lambda x: x[2])
    if choice[0] != settings(name):
        raise ValueError('Frozen setting differs from the development rule')


def budget_summary(folder):
    """Only the first row of this learning curve belongs in the main results."""
    rows = classification(folder, 'cover')
    result = []
    previous = None
    for n in (1200, 2400, 3600):
        if n != 1200:
            rows = check(read(folder/f'v4_budget_{n}.jsonl'), SEEDS)
        for i, r in enumerate(rows):
            best = max(r['history'], key=lambda x: x['auc'])
            if (r['dataset'] != 'cover' or (r['n_train'],r['n_val'],r['n_test']) != (n,400,400)
                    or (r['gamma1'],r['gamma2'],r['phi']) != (1e-4,1e-4,2.)
                    or (best['epoch'],best['auc']) != (r['best_epoch'],r['val_auc'])
                    or len(r['counts']) != 7 or sum(r['counts']) != n
                    or (previous and np.any(np.subtract(r['counts'],previous[i]['counts']) < 0))
                    or len(r['task_auc']) != 7
                    or not np.isclose(np.mean(r['task_auc']),r['auc'],rtol=0,atol=1e-12)):
                raise ValueError('Invalid COVER learning curve')
        previous = rows
        result.append(dict(n_train=n, n_val=400, n_test=400, runs=len(rows),
                           **{k:values(rows,k).mean() for k in
                              ('acc','auc','top1','raw_auc','feature_seconds','train_seconds')},
                           auc_sd=values(rows,'auc').std(ddof=1),
                           auc_splits_met=int((values(rows,'auc') >= .9566).sum())))
    return result


def summarize(folder):
    metrics, ablations, selection = [], [], []
    groups = {}
    for name in REGRESSION:
        validate_preset(folder, name)
        rows = read(folder/f'v4_shallow_{name}.csv')
        if len(rows) != (len(MODES)+1)*len(SEEDS):
            raise ValueError('Expected seven controls and the main model')
        for key in (*MODES,'compact'):
            r = check([x for x in rows if x['variant'] == key], SEEDS)
            kind, a, b = settings(name, compact=key=='compact')
            for row in r:
                if ((row['features_map'],float(row['gamma1']),float(row['gamma2'])) != (kind,a,b)
                        or row['dataset'] != name or row['converged'] != '1' or float(row['phi']) != 2.
                        or row['solver'] != ('hybrid' if name == 'parkinsons' else 'admm')
                        or int(row['h']) != {'h1':1,'h3':3}.get(key,2)
                        or row['mode'] != ('full' if key in ('h1','h3','compact') else key)):
                    raise ValueError('Invalid regression record')
            if key == 'full':
                groups[name] = r
            delta = values(r,'nmse')-values(groups[name],'nmse')
            ablations.append(dict(dataset=name, variant=key,
                                  **{k:values(r,k).mean() for k in
                                     ('nmse','mae','ev','row_zero','entry_zero','seconds')},
                                  full_wins=int((delta > 1e-5).sum()),
                                  full_losses=int((delta < -1e-5).sum()),
                                  ties=int((np.abs(delta) <= 1e-5).sum())))
    deep = []
    for name in CLASSIFICATION:
        full = groups[name] = classification(folder, name)
        control = classification(folder, name, True)
        for label, rows in (('full', full), ('none', control)):
            out = dict(dataset=name, variant=label, runs=len(rows))
            for key in ('acc','auc','top1'):
                score = values(rows, key)
                out[key] = score.mean()
                out[key+'_sd'] = score.std(ddof=1)
                out['full_wins_'+key] = int((values(full,key) > score+1e-12).sum())
            raw_auc = [r['raw_auc'] if name=='cover' else r['raw']['auc'] for r in rows]
            out['raw_auc'] = np.mean(raw_auc)
            out['weights_scope'] = 'hidden' if name=='cover' else 'all'
            for key, counts in [('neuron_zero',(50,50,25)),('weight_zero',(2700,2500,1250))]:
                if name == 'cover':
                    out[key] = np.mean([np.average([l[key] for l in r['layers']], weights=counts)
                                        for r in rows])
                else:
                    out[key] = values(rows, key).mean()
            deep.append(out)
    targets = read(ROOT/'results/comparison.csv')
    want = {(n,k) for n in groups for k in (('nmse','mae','ev') if n in REGRESSION else ('acc','auc'))}
    if len(targets) != 18 or {(r['dataset'], r['metric']) for r in targets} != want:
        raise ValueError('Incomplete target table')
    for ref in targets:
        name, k = ref['dataset'], ref['metric']
        x = values(groups[name], k)
        sign = -1 if k in ('nmse','mae') else 1
        paper = float(ref['paper'])
        margin = sign*(x.mean()-paper)
        metrics.append(dict(dataset=name, metric=k, direction=ref['direction'], paper=paper,
                            mean=x.mean(), sd=x.std(ddof=1), margin=margin, meets=int(margin>=0),
                            splits_met=int((sign*(x-paper)>=0).sum()), runs=len(x)))
    controls = read(folder/'v4_baselines.csv')
    if len(controls) != 4*4*len(SEEDS):
        raise ValueError('Require all three-strength control fits')
    for name in REGRESSION:
        for family in ('full', 'lasso', 'gl', 'rmtfl'):
            r = check([x for x in controls if x['dataset']==name and x['family']==family], SEEDS)
            for row in r:
                path = [float(v) for v in row['path'].split()]
                if (len(path) != 3 or min(path) != float(row['val_nmse'])
                        or (.25,1.,4.)[np.argmin(path)] != float(row['multiplier'])):
                    raise ValueError('Wrong validation path')
            if family == 'full':
                base = values(r, 'nmse')
            delta = values(r, 'nmse')-base
            selection.append(dict(dataset=name, family=family, **{k:values(r,k).mean()
                                  for k in ('nmse','mae','ev')},
                                  full_wins=int((delta>1e-5).sum()), full_losses=int((delta< -1e-5).sum()),
                                  path_converged=int(values(r,'path_converged').sum()),
                                  selected_converged=int(values(r,'converged').sum())))
    return metrics, ablations, selection, budget_summary(folder), deep


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    out = p.parse_args().out
    tables = summarize(out)
    keys = ('comparison','ablation_summary','baseline_summary','budget_summary','deep_summary')
    for name, records in zip(keys, tables):
        save(out/f'v4_{name}.csv', records)
    print(sum(r['meets'] for r in tables[0]), '/ 18')
