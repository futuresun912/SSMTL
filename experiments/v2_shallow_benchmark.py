"""Compare identical linear predictions, with and without cached column selection."""
import argparse
import csv
from pathlib import Path
from timeit import repeat
import numpy as np
from threadpoolctl import threadpool_limits
from ssmtl.deploy import CompactPredictor
from .v2_shallow import CONFIG, design, select, restrict, load_pool, split, parameters


def time_us(fn):
    fn()
    return float(np.median(repeat(fn, number=200, repeat=9))*1.e6/200)


def benchmark(pool, name, seed):
    train, val, test = design(name, split(pool, name, seed))
    _, (model, mask, *_) = select(train, val, parameters(name, "full"), refit=name != "parkinsons")
    compact = CompactPredictor.from_model(model, mask)
    xs = test[0]
    reference = lambda: model.predict(restrict(test, mask)[0])
    prepared = restrict(test, mask)[0]
    reference_cached = lambda: model.predict(prepared)
    shared = name in ("sarcos", "rf1")
    if shared:
        assert all(np.array_equal(x, xs[0]) for x in xs)
        selected = compact.select(xs[0])
        predict = lambda: compact.shared(xs[0])
        predict_cached = lambda: compact.shared(selected, compact=True)
    else:
        selected = [compact.select(x) for x in xs]
        predict = lambda: compact.predict(xs)
        predict_cached = lambda: compact.predict(selected, compact=True)
    error = 0.
    ref = reference()
    for values in (predict(), predict_cached()):
        for y, v in zip(ref, values.T if shared else values):
            np.testing.assert_allclose(y, v, atol=1.e-10, rtol=1.e-10)
            error = max(error, float(np.max(np.abs(y-v))))
    raw, fused, cached, fused_cached = map(time_us, (reference, predict, reference_cached, predict_cached))
    return dict(dataset=name, seed=seed, shared=shared, examples=sum(map(len, xs)),
                input_features=len(mask), active_rows=len(compact.columns),
                reference_us=raw, compiled_us=fused, speedup=raw/fused,
                cached_reference_us=cached, cached_compiled_us=fused_cached,
                cached_speedup=cached/fused_cached, max_abs_error=error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/v2"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), (args.out / "v2_shallow_benchmark.csv").open("w", newline="") as f:
        writer = None
        for dataset in CONFIG:
            raw = load_pool(args.data_dir, dataset)
            for seed in (2023, 3101):
                result = benchmark(raw, dataset, seed)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=result, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
                f.flush()
