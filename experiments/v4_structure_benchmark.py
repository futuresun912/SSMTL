"""Compare the two diagonal sparse-group solvers on identical CPU inputs."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import torch

from .v2_deep_structure import diagonal_group_prox
from ssmtl.proximal import diagonal_prox


def benchmark(blocks=10, repeated=12):
    # Synthetic weights span both sides of the support test. No training runs
    # or resampling decisions enter the timing comparison.
    generator = torch.Generator().manual_seed(7201)
    inputs = []
    for level, (o, i) in enumerate(((50, 54), (50, 50), (25, 50), (1, 25)), 1):
        w = torch.randn((7, o, i), generator=generator, dtype=torch.float32)
        scale = torch.rand((7, o, 1), generator=generator, dtype=torch.float32)
        h = torch.rand(w.shape, generator=generator, dtype=torch.float32)
        s = 2**level
        inputs.append((w * (scale*12-14).exp(), (h*7-5).exp(), 1.e-5/s, 1.e-5*s))
    solvers = {'bisection': diagonal_group_prox, 'newton': diagonal_prox}
    difference = 0.
    rows_zero = 0
    for args in inputs:
        slow, fast = (fn(*args) for fn in solvers.values())
        torch.testing.assert_close(slow, fast, atol=1.e-6, rtol=1.e-5)
        if not torch.equal(slow.eq(0.), fast.eq(0.)):
            raise AssertionError('Support discrepancy')
        difference = max(difference, float((slow-fast).abs().max()))
        rows_zero += int(fast.eq(0.).all(-1).sum())
    table = {k: {method: [] for method in solvers} for k in ('wall', 'cpu')}
    order = list(solvers)
    for _ in range(blocks):
        for key in order:
            fn = solvers[key]
            start, cpu = perf_counter(), process_time()
            for _ in range(repeated):
                for args in inputs:
                    fn(*args)
            table['cpu'][key].append(1000.*(process_time()-cpu)/repeated)
            table['wall'][key].append(1000.*(perf_counter()-start)/repeated)
        order.reverse()
    stats = {}
    for key, times in table.items():
        ms = {method: median(vals) for method, vals in times.items()}
        stats[key] = dict(block_ms=times, median_ms=ms, speedup=ms['bisection']/ms['newton'])
    return dict(threads=torch.get_num_threads(), torch=str(torch.__version__), blocks=blocks,
                repeats=repeated, max_abs_error=difference, rows_zero=rows_zero, **stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    result = benchmark()
    with (out/'v4_structure_benchmark.json').open('w') as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
