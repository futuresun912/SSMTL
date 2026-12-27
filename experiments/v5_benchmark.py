"""Time the two task-gradient implementations and full gradient computation, one CPU thread."""
import argparse
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
import torch
from torch.nn import functional as F

from ssmtl.deep import SoftSharingMLP
from ssmtl.gengl_torch import deep_penalty, add_task_grad_
from .v2_summary import save
from .deep import SETTINGS


def benchmark(name, blocks=9, steps=12):
    _, tasks, hidden, batch = SETTINGS[name]
    inputs = dict(mnist=154, cover=54, ssd=48)[name]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(8101)
        model = SoftSharingMLP(inputs, tasks, hidden)
        x = torch.randn(batch, inputs)
        target = F.one_hot(torch.arange(batch) % tasks, tasks).float()
    w = tuple(model.weights)
    for combined in (False, True):
        def compute(accumulate):
            if combined:
                model.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x), target)
                if accumulate:
                    loss.backward()
                    add_task_grad_(w, 1e-4)
                else:
                    (loss+deep_penalty(w, 1e-4, 0., analytic=True)).backward()
            else:
                for p in w:
                    p.grad = torch.zeros_like(p)
                if accumulate:
                    add_task_grad_(w, 1e-4)
                else:
                    deep_penalty(w, 1e-4, 0., analytic=True).backward()

        compute(False)
        ref = [p.grad.clone() for p in w]
        compute(True)
        diff = max(float((p.grad-a).abs().max()) for p,a in zip(w,ref))
        for p, a in zip(w,ref):
            torch.testing.assert_close(p.grad, a, atol=1e-7, rtol=1e-5)
        rows = []
        for i in range(blocks):
            row = dict(dataset=name, scope='combined' if combined else 'task',
                       block=i, steps=steps, max_error=diff)
            for mode in (i%2, 1-i%2):
                key = 'direct' if mode else 'analytic'
                t, u = perf_counter(), process_time()
                for _ in range(steps):
                    compute(mode)
                row[key+'_cpu_ms'] = 1000*(process_time()-u)/steps
                row[key+'_wall_ms'] = 1000*(perf_counter()-t)/steps
            rows.append(row)
        yield from rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/v5'))
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    rows = [r for name in SETTINGS for r in benchmark(name)]
    save(out/'v5_benchmark.csv', rows)
    for name in SETTINGS:
        for scope in ('task','combined'):
            r = [a for a in rows if a['dataset']==name and a['scope']==scope]
            print(name,scope,r[0]['max_error'],*[np.median([a['analytic_'+k]/a['direct_'+k]
                  for a in r]) for k in ('wall_ms','cpu_ms')])
