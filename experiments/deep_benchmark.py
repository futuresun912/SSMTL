"""Same-objective CPU microbenchmark, covering the forward and backward passes."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import torch
from torch.nn import functional as F

from ssmtl.deep import Penalty, SoftSharingMLP


def loop_penalty(model, reg):
    """Literal Table 1 sum with the original triple-loop strategy, fixed axes/norm."""
    out = model.weights[0].new_zeros(())
    for layer, w in enumerate(model.weights, 1):
        s = reg.phi ** layer
        net = sum((w[i] - w[j]).norm() for i, j in combinations(range(len(w)), 2))
        unit = sum((w[i, k] - w[j, k]).norm() for k in range(w.size(1))
                   for i, j in combinations(range(len(w)), 2))
        group = w.norm(dim=2).sum()
        out = out + reg.gamma1 * (net / s + unit * s) + reg.gamma2 * (group * s + w.abs().sum() / s)
    return out


def benchmark(repeats=7):
    torch.set_num_threads(1)
    torch.manual_seed(2023)
    model = SoftSharingMLP(54, 7)
    reg = Penalty()
    x = torch.randn(128, 54)
    y = F.one_hot(torch.randint(7, (128,)), 7).float()

    def step(penalty):
        model.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x), y) + penalty(model, reg)
        loss.backward()
        return loss.item()

    functions = dict(loop=loop_penalty, batched=SoftSharingMLP.penalty)
    reference = step(loop_penalty)
    grads = [p.grad.clone() for p in model.parameters()]
    value = step(SoftSharingMLP.penalty)
    delta = max((g-p.grad).abs().max().item() for g, p in zip(grads, model.parameters()))
    if abs(reference-value) > 1e-5 or delta > 1e-6:
        raise AssertionError("Mismatched objectives or gradients")
    times = {tag: [] for tag in functions}
    cpu = {tag: [] for tag in functions}
    steps = {"loop": 1, "batched": 64}
    for i in range(repeats):
        for tag in list(functions)[::(-1 if i % 2 else 1)]:
            start = perf_counter()
            cpu0 = process_time()
            for _ in range(steps[tag]):
                step(functions[tag])
            cpu[tag].append(1000 * (process_time()-cpu0) / steps[tag])
            times[tag].append(1000 * (perf_counter()-start) / steps[tag])
    return dict(torch=str(torch.__version__), cpu_threads=1, repeats=repeats,
                steps_per_block=steps, process_ms=cpu,
                cpu_speedup=median(cpu["loop"]) / median(cpu["batched"]),
                max_gradient_difference=delta, loss_difference=abs(reference-value),
                timings_ms=times, loop_ms=median(times["loop"]), batched_ms=median(times["batched"]),
                speedup=median(times["loop"]) / median(times["batched"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    result = json.dumps(benchmark(), indent=2)
    print(result)
    (args.out / "deep_benchmark.json").write_text(result + "\n")
