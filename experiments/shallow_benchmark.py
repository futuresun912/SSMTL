"""Time the exact same smoothed penalty and gradient on RF1-sized arrays."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from ssmtl.shallow import weights
from ssmtl.spg import smooth_penalty_grad


def operators(p, m):
    # Explicit Kronecker operators with feature-major vectorization.
    eye = np.eye(m)
    vec = sparse.eye(p, format="csr")
    ids = np.triu_indices(m, 1)
    for i, j in zip(*ids):
        yield 0, sparse.kron(vec, (eye[i] - eye[j])[None, :], format="csr")
    for i in range(p):
        yield 2, sparse.kron(vec[i], sparse.eye(m), format="csr")
    for i in range(p*m):
        yield 3, sparse.csr_matrix(([1.], ([0], [i])), shape=(1, p*m))


def reference(w, ops, params, mu):
    """Looped dual projection with squared pair elements handled analytically."""
    f, grad = 0., np.zeros_like(w)
    for l, component in enumerate(w):
        for tag, op in ops:
            u = op @ component.ravel()
            s = params[tag][l, 0, 0]
            b = s * u / max(mu, s*np.linalg.norm(u))
            f += (s*u - .5*mu*b) @ b
            g = s*b
            if tag == 0:
                a = params[1][l, 0, 0]
                f += a * (u @ u)
                g += 2*a*u
            grad[l] += (op.T @ g).reshape(component.shape)
    return f, grad


def benchmark(repeats=9):
    p, m, h = 64, 8, 2
    w = np.random.default_rng(2023).normal(0., .1, size=(h, p, m))
    params, mu = weights(1e-3, .01, 2., h, "full"), 1e-4
    i, j = np.triu_indices(m, 1)
    edges = (np.eye(m)[i] - np.eye(m)[j]) / np.sqrt(m)
    ops = list(operators(p, m))
    slow = lambda: reference(w, ops, params, mu)
    fast = lambda: smooth_penalty_grad(w, edges, params, mu)
    f0, g0 = slow()
    f1, g1 = fast()
    np.testing.assert_allclose(f0, f1, atol=1e-10)
    np.testing.assert_allclose(g0, g1, atol=1e-12)
    times = {"loop": [], "vectorized": []}
    routines = [("loop", slow, 1), ("vectorized", fast, 100)]
    for r in range(repeats):
        for name, fn, count in (routines if r % 2 == 0 else routines[::-1]):
            start = perf_counter()
            for _ in range(count):
                fn()
            times[name].append((perf_counter() - start) * 1000 / count)
    ref, batched = map(lambda a: float(np.median(a)), times.values())
    return dict(shape=list(w.shape), cpu_threads=1, timings_ms=times, loop_ms=ref,
                vectorized_ms=batched, speedup=ref/batched,
                max_gradient_difference=float(np.max(abs(g0-g1))), loss_difference=abs(f0-f1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        result = benchmark()
    (args.out / "shallow_benchmark.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)
