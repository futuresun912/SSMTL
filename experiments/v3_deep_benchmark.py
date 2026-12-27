"""Compare the same regularizer's forward and backward time on CPU."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import torch

from ssmtl.deep import Penalty, SoftSharingMLP
from ssmtl.gengl import ssmtl_terms
from ssmtl.gengl_torch import deep_penalty, tensor_penalty
from .deep import SETTINGS

INPUTS = dict(cover=54, mnist=154, ssd=48)


def benchmark(name, repeats=9, steps=12):
    """Measure identical fixed float32 weight tensors, with no optimizer update."""
    _, tasks, hidden, _ = SETTINGS[name]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4101)
        model = SoftSharingMLP(INPUTS[name], tasks, hidden).float()
    reg = Penalty()
    terms = [ssmtl_terms(3, reg.gamma1, reg.gamma2, reg.phi, level)
             for level in range(1, len(model.weights)+1)]
    operations = dict(
        generic=lambda: sum(tensor_penalty(w.permute(2, 1, 0), layer)
                            for w, layer in zip(model.weights, terms)),
        previous=lambda: model.penalty(reg),
        fused=lambda: deep_penalty(model.weights, reg.gamma1, reg.gamma2, reg.phi),
        analytic=lambda: deep_penalty(model.weights, reg.gamma1, reg.gamma2, reg.phi, analytic=True),
    )

    def step(key):
        loss = operations[key]()
        grads = torch.autograd.grad(loss, tuple(model.weights))
        return loss.detach(), grads

    loss, grads = step('generic')
    differences = {}
    for key in operations:
        value, other = step(key)
        torch.testing.assert_close(value, loss, rtol=1e-5, atol=1e-9)
        torch.testing.assert_close(other, grads, rtol=1e-5, atol=1e-9)
        differences[key] = dict(loss=float(abs(loss-value)), max_grad=max(
            float((g-h).abs().max()) for g, h in zip(grads, other)))

    wall = {key: [] for key in operations}
    cpu = {key: [] for key in operations}
    order = list(operations)
    for _ in range(repeats):
        for key in order:
            start, cpu0 = perf_counter(), process_time()
            for _ in range(steps):
                step(key)
            cpu[key].append(1000*(process_time()-cpu0)/steps)
            wall[key].append(1000*(perf_counter()-start)/steps)
        order = order[1:] + order[:1]
    timing = {}
    for mode, table in [('wall', wall), ('cpu', cpu)]:
        values = {key: median(times) for key, times in table.items()}
        timing[mode] = dict(block_ms=table, median_ms=values,
                            generic_over_fused=values['generic']/values['fused'],
                            previous_over_fused=values['previous']/values['fused'],
                            previous_over_analytic=values['previous']/values['analytic'],
                            generic_over_analytic=values['generic']/values['analytic'])
    return dict(dataset=name, torch=str(torch.__version__), threads=torch.get_num_threads(),
                repeats=repeats, steps=steps, differences=differences, **timing)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with (args.out / 'v3_deep_benchmark.jsonl').open('w') as fp:
        for name in INPUTS:
            print(json.dumps(benchmark(name), allow_nan=False), file=fp, flush=True)
