"""Fresh V7-preset replays with training-only matrix reuse and matched timing."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.spatial.distance import pdist, squareform, cdist
from threadpoolctl import threadpool_limits
import torch

from ssmtl import Problem, fit_hybrid
from . import v7_base as prior
from .shallow import split, standardize, score, load_pool
from .v2_shallow import parameters, structural, dynamics
from .v2_summary import read, save, check, values
from .v5_shallow import RIDGE, evidence, calibrated, geometry

SEEDS = tuple(range(13101, 13121))
PAIRED = SEEDS[:5]
REGRESSION, DEEP = prior.REGRESSION, prior.DEEP
DATASETS = REGRESSION + DEEP


def path(out, name):
    return Path(out) / f'v8_base_{name}.jsonl'


class SharedProblem(Problem):
    """Use a single factor for identical tall centered designs in ADMM."""
    def _prepare(self, rho):
        if self._rho == rho:
            return
        xs, ys = zip(*self.data)
        x = xs[0]
        if len(x) < self.p or not all(np.array_equal(x, other) for other in xs[1:]):
            return super()._prepare(rho)
        eye = np.eye(self.p)
        factor = cho_factor(x.T @ x + rho*eye)
        matrix = rho*cho_solve(factor, eye)
        offset = cho_solve(factor, x.T @ np.column_stack(ys))
        self._prox = lambda w: matrix @ w + offset
        self._rho = rho


def isolet(raw, width=.6):
    """Re-use the training distances and centered Gram of transforms.rbf_isolet."""
    x = np.concatenate(raw[0][0])
    d = pdist(x, 'sqeuclidean')
    scale = width*np.median(d)
    k = np.exp(-squareform(d)/scale)
    mean = k.mean(0)
    k -= mean
    k -= k.mean(1, keepdims=True)
    vals, vecs = eigh(k)
    keep = vals > 1.e-9
    basis = vecs[:, keep]*np.sqrt(len(x)/vals[keep])
    z = k @ basis
    tr = np.split(z, np.cumsum(list(map(len, raw[0][0])))[:-1])

    def transform(q):
        u = np.exp(-cdist(q, x, 'sqeuclidean')/scale) - mean
        return (u-u.mean(1, keepdims=True)) @ basis

    parts = [(tr if i == 0 else [transform(q) for q in xs], ys)
             for i, ((xs,_),(_,ys)) in enumerate(zip(raw, standardize(raw)))]
    y = np.concatenate(parts[0][1])[:,None]
    return parts, evidence(z, y, RIDGE['isolet'])


def matrix_data(pool, name, seed, config):
    """Fit identical shared-input transforms once, retaining distinct responses."""
    if name == 'parkinsons':
        return prior.matrix_data(pool, name, seed, config)
    raw = split(pool, name, seed)
    start = perf_counter()
    if name == 'isolet':
        mapped = calibrated(*isolet(raw), config.level)
    elif name in ('rf1', 'sarcos'):
        for xs,_ in raw:
            if any(x is not xs[0] and not np.array_equal(x, xs[0]) for x in xs[1:]):
                raise ValueError('Expected one shared design per split')
        one = [([xs[0]], ys) for xs,ys in raw]
        # Both ridge evidence and response scaling retain all task columns.
        if name == 'rf1':
            small, signal = geometry(name, one)
        else:
            center = one[0][0][0][:, :7].mean(0)
            mapped = []
            for xs,ys in one:
                x = xs[0].copy()
                x[:, :7] -= center
                mapped.append(([dynamics(x)], ys))
            small = standardize(mapped)
            signal = evidence(small[0][0][0], np.column_stack(small[0][1]), RIDGE[name])
        mapped = [([xs[0]]*len(ys), ys)
                  for xs,ys in calibrated(small, signal, config.level)]
    else:
        raise ValueError('Unknown regression panel')
    return mapped, perf_counter()-start


def fit(name, config, parts, fast, h=2):
    train = parts[0]
    if name == 'parkinsons':
        return fit_hybrid(Problem(*train), config.gamma1, config.gamma2, mode='full',
                          phi=2., h=h, radius=.06, tol=1.e-6, max_iter=20000,
                          batched=fast)
    opts = parameters(name, 'full')
    opts.update(h=h, gamma1=config.gamma1, gamma2=config.gamma2, max_iter=30000)
    return (SharedProblem if fast else Problem)(*train).fit(**opts), None


def timed(pool, name, seed, config, fast):
    wall, cpu = perf_counter(), process_time()
    parts, setup = (matrix_data if fast else prior.matrix_data)(pool, name, seed, config)
    t, u = perf_counter(), process_time()
    model, info = fit(name, config, parts, fast)
    stop, end = perf_counter(), process_time()
    times = dict(setup_seconds=setup, fit_seconds=stop-t, fit_cpu=end-u,
                 total_wall=stop-wall, total_cpu=end-cpu)
    return parts, model, info, times


def row(name, seed, config, parts, model, log, h):
    train, val, test = parts
    counts = [sum(map(len, ys)) if name in ('isolet','parkinsons') else len(ys[0])
              for _, ys in parts]
    if name == 'parkinsons':
        settings = dict(solver='hybrid', preset=config.name, blend=config.blend,
                        smooth_pairs=log.smooth_pairs, tol=1.e-6)
    else:
        settings = dict(solver='admm', mapping=config.mapping, level=config.level, tol=2.e-5)
    return dict(dataset=name, seed=seed, variant='full' if h==2 else f'h{h}', mode='full',
                h=h, phi=2., gamma1=config.gamma1, gamma2=config.gamma2, common_start=False,
                n_train=counts[0], n_val=counts[1], n_test=counts[2],
                **settings, **structural(model, train[0][0].shape[1]),
                steps=model.n_iter_, converged=int(model.converged_), residual=model.residual_,
                **{'val_'+k:v for k,v in score(model,val).items()}, **score(model,test))


def paired(pool, name, seed, config):
    """Cold fits of both implementations. Timers exclude parity checks and scoring."""
    fast_first = (seed % 2 == 0)
    runs = {fast: timed(pool, name, seed, config, fast) for fast in (fast_first, not fast_first)}
    ref, old, _, old_time = runs[False]
    parts, model, log, new_time = runs[True]
    err_map = max(np.max(np.abs(x-y)) for (xs,_),(ys,_) in zip(parts,ref)
                  for x,y in zip(xs,ys))
    err_prediction = max(np.max(np.abs(a-b)) for (xs,_),(ys,_) in zip(parts,ref)
                         for a,b in zip(model.predict(xs),old.predict(ys)))
    record = row(name, seed, config, parts, model, log, 2)
    record.update(**new_time, reference=old_time, fast_first=fast_first,
                  reference_steps=old.n_iter_, reference_residual=old.residual_,
                  reference_converged=int(old.converged_), feature_error=float(err_map),
                  component_error=float(np.max(np.abs(model.components_-old.components_))),
                  prediction_error=float(err_prediction),
                  changed_support=int(np.sum((model.coef_!=0)!=(old.coef_!=0))))
    yield record
    if seed in PAIRED:
        for h in (1,3):
            alt, diag = fit(name, config, parts, True, h)
            yield row(name, seed, config, parts, alt, diag, h)


def matrix_runs(data_dir, name, seeds=SEEDS):
    pool = load_pool(data_dir, name)
    config = prior.preset(name)
    # Both kernels are warmed on an unscored training draw.
    for fast in (False,True):
        timed(pool, name, 12190, config, fast)
    for seed in seeds:
        yield from paired(pool, name, seed, config)


def deep_runs(data_dir, name):
    for record in prior.base.evaluate(data_dir, name, SEEDS):
        record['variant'] = 'full'
        yield record


def run(data_dir, out, datasets=DATASETS):
    for name in datasets:
        rows = deep_runs(data_dir, name) if name in DEEP else matrix_runs(data_dir, name)
        with path(out,name).open('w') as stream:
            for record in rows:
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                print(name, record['seed'], record['variant'], flush=True)


def validate_pair(record):
    if (record['fast_first'] != (record['seed'] % 2 == 0)
            or record['reference_converged'] != 1 or record['reference_steps'] != record['steps']
            or not 0 <= record['reference_residual'] <= record['tol']
            or record['changed_support'] != 0
            or any(not 0 <= record[k] <= 1.e-8 for k in
                   ('feature_error','component_error','prediction_error'))):
        raise ValueError('Unexpected execution order, convergence or parity')
    for run in (record,record['reference']):
        for total,inner in [('total_cpu','fit_cpu'),('total_wall','fit_seconds')]:
            if not (0 < run[inner] <= run[total] < np.inf):
                raise ValueError('Invalid elapsed time')


def validate_control(r,base):
    settings = ['dataset','mode','phi','gamma1','gamma2','common_start','n_train','n_val',
                'n_test','solver','tol','features']
    settings += ['preset','blend'] if r['dataset']=='parkinsons' else ['mapping','level']
    if (any(r[k]!=base[k] for k in settings) or not r['steps']>0 or r['converged']!=1
            or not 0 <= r['residual'] <= r['tol']
            or not 0 <= r['row_zero'] <= r['entry_zero'] + 1.e-12
            or not 0 <= r['entry_zero'] <= 1
            or not np.isclose(1-r['active_rows']/r['features'],r['row_zero'])
            or not np.isfinite([r[k] for k in ('nmse','mae','ev')]).all()):
        raise ValueError('Inconsistent component control')


def full_models(out):
    """Return the six full-model panels, validating all timings and controls."""
    models = {}
    for name in DATASETS:
        archive = read(path(out,name))
        if name in DEEP:
            for r in archive:
                prior.validate_deep(r,name)
            models[name] = check(archive, SEEDS)
            continue
        if len(archive) != len(SEEDS) + 2*len(PAIRED):
            raise ValueError('Unexpected matrix panel size')
        choice = prior.preset(name)
        for h in (2,1,3):
            label = 'full' if h==2 else f'h{h}'
            part = check([x for x in archive if x['variant']==label],
                         SEEDS if h==2 else PAIRED)
            for r in part:
                if (r['h']!=h or len(r['relative_component_norms'].split())!=h):
                    raise ValueError('Wrong component count')
                if h==2:
                    prior.validate_matrix(r,name,choice,'full')
                    validate_pair(r)
                else:
                    validate_control(r,matched[r['seed']])
            if h==2:
                models[name] = part
                matched = {r['seed']:r for r in part}
    return models


def speed(name, rows):
    report = dict(dataset=name, pairs=len(rows))
    for key in ('total_cpu','total_wall','fit_cpu'):
        before = values([r['reference'] for r in rows],key)
        after = values(rows,key)
        report['v7_'+key] = np.median(before)
        report['v8_'+key] = np.median(after)
        report[key+'_ratio'] = np.median(before/after)
        report[key+'_wins'] = int((after<before).sum())
    for key in ('feature_error','component_error','prediction_error'):
        report['max_'+key] = values(rows,key).max()
    report['changed_support'] = int(values(rows,'changed_support').sum())
    return report


def summarize(out):
    summary, times, levels = [], [], []
    for name, rows in full_models(out).items():
        keys = (('acc','auc','top1','neuron_zero','weight_zero') if name in DEEP
                else ('nmse','mae','ev','row_zero','entry_zero'))
        for cohort, part in (('first',rows[:10]),('second',rows[10:]),('combined',rows)):
            for metric in keys:
                x = values(part, metric)
                summary.append(dict(dataset=name, cohort=cohort, metric=metric, runs=len(x),
                                    mean=x.mean(), sd=x.std(ddof=1)))
        if name in REGRESSION:
            times.append(speed(name,rows))
            archive = read(path(out,name))
            for h in (1,2,3):
                block = check([r for r in archive if r['h']==h and r['seed'] in PAIRED],PAIRED)
                study = dict(dataset=name,h=h,runs=len(block))
                for key in keys:
                    x = values(block,key)
                    study[key],study[key+'_sd'] = x.mean(),x.std(ddof=1)
                delta = values(block,'nmse') - values(rows[:len(PAIRED)],'nmse')
                study['delta_nmse'] = delta.mean()
                study['paired_sd'] = delta.std(ddof=1)
                levels.append(study)
    return summary,times,levels


VOICE_DEV = tuple(range(12231,12239))
VOICE_TEST = tuple(range(13201,13221))
# (task strength, feature strength, reliability slope), crossed with local and shared metrics.
GRID = ((6.e-5,.0045,1.6),(7.e-5,.003,1.6),(3.e-5,.003,2.5),
        (6.e-5,.003,4.),(8.e-5,.003,2.5),(4.e-5,.002,3.))
BLENDS = (.55,0.)
ORIGINAL = (.55,0)


def voice_fit(prepared, blend, index, mapped=None):
    gamma1,gamma2,slope = GRID[index]
    if mapped is None:
        mapped = prior.voice.mapping(prepared,blend)
    # The frozen map already includes slope 1.6. Adjust only that multiplier.
    def gain(s):
        return np.exp(np.clip(s*(.85-prepared[-1]),np.log(.7),np.log(1.65)))
    scale = gain(slope)/gain(1.6)
    parts = [([x*f for x,f in zip(xs,scale)],ys) for xs,ys in mapped]
    config = prior.voice.Preset('reliability',blend,gamma1,gamma2)
    model,log = fit('parkinsons',config,parts,True)
    if not model.converged_:
        raise RuntimeError('Patient model failed to converge')
    return config,parts,model,log


def develop(pool):
    for seed in VOICE_DEV:
        raw = split(pool,'parkinsons',seed)[:2]
        prepared = prior.voice.geometry(raw)
        for blend in BLENDS:
            mapped = prior.voice.mapping(prepared,blend)
            for i in range(len(GRID)):
                _,parts,model,_ = voice_fit(prepared,blend,i,mapped)
                yield dict(seed=seed,blend=blend,index=i,val_nmse=score(model,parts[1])['nmse'],
                           row_zero=structural(model,128)['row_zero'],steps=model.n_iter_)


def select_voice(dev):
    if len(dev)!=len(VOICE_DEV)*len(BLENDS)*len(GRID):
        raise ValueError('Incomplete development panel')
    candidates = []
    for blend in BLENDS:
        for i in range(len(GRID)):
            block = check([r for r in dev if float(r['blend'])==blend and int(r['index'])==i],
                          VOICE_DEV)
            if any(set(r)!={'seed','blend','index','val_nmse','row_zero','steps'}
                   or not 0 < int(r['steps']) <= 20000 or not 0 <= float(r['row_zero']) <= 1
                   or not 0 <= float(r['val_nmse']) < np.inf for r in block):
                raise ValueError('Invalid development measurements')
            candidates.append((values(block,'val_nmse').mean(),-values(block,'row_zero').mean(),blend,i))
    # Prefer more exact zero rows among choices within .0005 of the best validation nMSE.
    threshold = min(candidates)[0]+.0005
    choice = min((a for a in candidates if a[0]<=threshold),key=lambda a:(a[1],a[0]))
    return choice[2:]


def run_voice(data_dir,out):
    pool = load_pool(data_dir,'parkinsons')
    dev = list(develop(pool))
    save(out/'v8_voice_dev.csv',dev)
    evaluate_voice(pool,out,select_voice(dev))


def evaluate_voice(pool,out,choice):
    with (out/'v8_voice.jsonl').open('w') as stream:
        for seed in VOICE_TEST:
            prepared = prior.voice.geometry(split(pool,'parkinsons',seed))
            for tag,(blend,index) in [('reference',ORIGINAL),('selected',choice)]:
                cfg,parts,model,log = voice_fit(prepared,blend,index)
                r = row('parkinsons',seed,cfg,parts,model,log,2)
                r.update(panel=tag,index=index,slope=GRID[index][2])
                print(json.dumps(r,allow_nan=False),file=stream,flush=True)
            print('voice',seed,flush=True)


def voice_panel(out):
    choice = select_voice(read(out/'v8_voice_dev.csv'))
    source = read(out/'v8_voice.jsonl')
    if len(source)!=2*len(VOICE_TEST):
        raise ValueError('Expected two complete patient panels')
    panel = {}
    for tag,(blend,index) in [('reference',ORIGINAL),('selected',choice)]:
        a,b,slope = GRID[index]
        cfg = prior.voice.Preset('reliability',blend,a,b)
        panel[tag] = check([r for r in source if r['panel']==tag],VOICE_TEST)
        for r in panel[tag]:
            prior.validate_matrix(r,'parkinsons',cfg,'full')
            if r['index']!=index or r['slope']!=slope:
                raise ValueError('Wrong patient map')
    return panel


def voice_models(out):
    """Independently selected Parkinsons series. Separate seeds from full_models."""
    return voice_panel(out)['selected']


def voice_summary(out):
    panel = voice_panel(out)
    rows = []
    for tag,group in panel.items():
        for cohort,sl in [('first',slice(10)),('second',slice(10,None)),('combined',slice(None))]:
            part = group[sl]
            r = dict(panel=tag,cohort=cohort,runs=len(part),index=part[0]['index'],
                     blend=part[0]['blend'],slope=part[0]['slope'])
            for key in ('nmse','mae','ev','row_zero','entry_zero'):
                a = values(part,key)
                r[key],r[key+'_sd'] = a.mean(),a.std(ddof=1)
            d = values(part,'nmse')-values(panel['reference'][sl],'nmse')
            r['delta_nmse'],r['paired_sd'],r['wins'] = d.mean(),d.std(ddof=1),int((d<0).sum())
            rows.append(r)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/v8'))
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if not args.summary:
            run(args.data_dir,args.out)
            run_voice(args.data_dir,args.out)
        save(args.out/'v8_voice_summary.csv',voice_summary(args.out))
        for tag,table in zip(('summary','timing','components'),summarize(args.out)):
            save(args.out/f'v8_base_{tag}.csv',table)
