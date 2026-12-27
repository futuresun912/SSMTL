# Cached V8 prediction for COVER

[FastPredictor](v8_fast.py) uses the same V8 training procedure, fitted weights, terrain map and prior adjustment as [Predictor](v8_cover.py). Use it for repeated CPU queries on 54 raw columns. Training requires integer labels 0 through 6 with at least two examples per class. For small batches, keep BLAS and PyTorch on one thread.

```python
from experiments.v8_fast import FastPredictor

model = FastPredictor.train(x_train, y_train, seed=13101)
probabilities = model.predict_proba(x_query)
```

To reuse an existing V8 fit call `FastPredictor.from_predictor(fitted_v8)`. The adapter shares the packed network and fitted reference arrays. Treat both predictors as read-only.

## What is cached

The cache precomputes the seven Student t log-density intercepts for each wilderness and soil combination, the global prior, and unscaled regional reference coordinates. The latter require ten additional double-precision values per reference. The map keeps the original training references and stores no queries.

For an individual row the cache computes differences to its region once. The squared differences project to four sets of weighted Euclidean distances. The absolute differences yield the Manhattan distance. The soil mismatch costs, local voting rules and regional ridge predictions are unchanged. Small matrix products use NumPy views of the packed network buffers with the same leaky ReLU and log-sigmoid correction. Larger batches use batched PyTorch inference with shared terrain transformations computed before partitioning queries by wilderness. A previously unseen region receives the global prior as its votes and zero ridge response. All paths validate input distances and categorical indicators.

## Matched comparison with cached V7

The [paired benchmark](v8_speed.py) uses the same 1,200 training rows and 400 test rows per seed, on three natural draws (13101–13103). Training includes both mapping and cache setup. It excludes downloading, splitting and verification. Each batch size is warmed once per version before five paired calls per draw. Execution order alternates. CPU and wall times in the table are marginal medians in milliseconds. Speedups are medians of **within-pair** V7/V8 ratios, which can differ from the ratios of the medians.

| Operation | Pairs | V7 CPU | V8 CPU | Speedup | V7 wall | V8 wall | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fit 1,200 | 3 | 772.836 | 548.320 | 1.41× | 772.880 | 560.695 | 1.38× |
| Predict 1 | 15 | .933 | .472 | 2.09× | .964 | .474 | 2.08× |
| Predict 32 | 15 | 5.242 | 3.363 | 1.57× | 5.245 | 3.366 | 1.57× |
| Predict 400 | 15 | 54.760 | 21.153 | 2.76× | 54.764 | 21.162 | 2.76× |

The [48 timing pairs](../results/v8_fast.csv) record seconds and absolute prediction errors. Differences from independently refitted dense V8 predictions stayed below 2.39 × 10⁻⁷. The largest variation between the full batch, its prefixes and 37-row chunks was below 1.20 × 10⁻⁷. Separately, feeding all 1,200 held-out queries individually gave a maximum difference below 1.79 × 10⁻⁷ relative to the ordinary packed V8 predictor on full batches.

These are whole-pipeline comparisons on a shared host. They include the V8 map, neural training and inference changes. The [ordinary V8 timing study](../results/v8_speed.csv) ran separately. Cross-run differences in absolute times can reflect host load. Recheck on the target CPU before making deployment estimates.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v8_fast --data-dir data --out runs/v8
python -m experiments.v8_fast --summary --out results
python -m unittest tests.test_v8_fast -v
```

The final two commands use the archive and synthetic checks only.
