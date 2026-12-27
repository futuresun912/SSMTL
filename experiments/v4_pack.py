"""Refit preset checkpoints, verify batched compression, and time prediction."""
import argparse
from pathlib import Path
import csv
import json
from statistics import median
from time import perf_counter, process_time

import numpy as np
import torch

from ssmtl.compact import pack
from ssmtl.deep import Penalty, scores
from . import v4_deep


@torch.inference_mode()
def measure(model, x, repeats=9, steps=24):
    packed = pack(model)
    ref, test = model(x), packed(x)
    torch.testing.assert_close(test, ref, rtol=1e-4, atol=5e-5)
    data = {'original': model, 'packed': packed}
    timings = {key: [] for key in data}
    cpu = {key: [] for key in data}
    for i in range(repeats):
        for key in (list(data) if i % 2 else list(reversed(data))):
            fn = data[key]
            start, t0 = perf_counter(), process_time()
            for _ in range(steps):
                fn(x)
            cpu[key].append(1000*(process_time()-t0)/steps)
            timings[key].append(1000*(perf_counter()-start)/steps)
    return dict(original_params=sum(p.numel() for p in model.parameters()),
                packed_params=sum(p.numel() for p in packed.buffers()),
                error=float((ref-test).abs().max()), samples=x.shape[-2],
                original_ms=median(timings['original']), packed_ms=median(timings['packed']),
                original_cpu_ms=median(cpu['original']), packed_cpu_ms=median(cpu['packed']))


def repeat(name, data_dir, results, limit):
    with np.load(data_dir/f'{name}.npz') as pool:
        x, y = pool['X'], pool['y']
    tag = 'cover' if name == 'cover' else 'deep_'+name
    with (results/f'v4_{tag}.jsonl').open() as f:
        archive = {r['seed']: r for r in map(json.loads, f) if r.get('variant', 'full') == 'full'}
    for seed in v4_deep.SEEDS[:limit]:
        r = archive[seed]
        reg = Penalty(r['gamma1'], r['gamma2'], r['phi'])
        if name == 'cover':
            from . import v4_cover
            tr, va, te = v4_cover.split_indices(y, 2000, seed)
            (train, val, test), _ = v4_cover.transform([x[tr], x[va], x[te]], y[tr])
            model, weight, log = v4_cover.fit(train, y[tr], val, y[va], seed, reg)
            test = sample = torch.as_tensor(test)
            sy = y[te]
            with torch.inference_mode():
                output = v4_cover.normalized(model(test), weight)
            epoch = log['best_epoch']
        else:
            (train, val, test), (ty, vy, sy), aug = v4_deep.prepare(name, x, y, seed)
            model, log = v4_deep.fit(name, train, ty, val, vy, seed, reg, aug)
            output = v4_deep.conditional(v4_deep.predict(model, test))
            sample = test[0] if name == 'mnist' else test
            epoch = log['epoch']
        met = scores(sy, output.numpy())
        for key in ('acc', 'auc', 'task_auc', 'top1'):
            np.testing.assert_allclose(met[key], r[key], atol=1e-10, rtol=0.)
        if epoch != r.get('epoch', r.get('best_epoch')):
            raise ValueError('Validation checkpoint mismatch')
        yield dict(dataset=name, seed=seed, epoch=epoch, **measure(model, sample))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    p.add_argument('--limit', type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    with (args.out/'v4_pack.csv').open('w', newline='') as f:
        writer = None
        for name in ('mnist', 'ssd', 'cover'):
            for row in repeat(name, args.data_dir, args.out, args.limit):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row, flush=True)
