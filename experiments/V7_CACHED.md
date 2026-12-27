# Faster V7 prediction on COVER

[CachedPredictor](v7_cached.py) applies the fitted V7 model to new 54-column rows. It reuses the trained network and calibration, precomputes the seven Gaussian whitening matrices and categorical log odds, and reduces regional soil-code distances to a single mismatch check. It computes the six groups of evidence channels together. The cache only contains training information and keeps no query predictions.

```python
from experiments.v7_cached import CachedPredictor

predictor = CachedPredictor.from_predictor(fitted_v7)
probabilities = predictor.predict_proba(query)
```

The adapter shares the original model's fitted arrays and packed network. Keep them read-only. For a new fit, use `CachedPredictor.train(x_train, y_train, seed)`. The optional `target_counts` parameter and the `chunk` prediction argument work as in [V7](v7_cover.py). The fitted terrain map and reference rows are still required.

## Matched benchmark

One CPU thread, three natural COVER draws (11101–11103), 1,200 training cases per draw. On each split the two predictors use exactly the same fitted network. Cache setup took a median 1.14 ms of CPU time per fit, recorded separately. Each predictor made one warm-up call at each size followed by five paired measurements on identical prefixes of the 400 held-out rows. The first predictor alternated across repetitions and seeds.

| Query rows | Regular CPU, ms | Cached CPU, ms | CPU speedup | Regular wall, ms | Cached wall, ms | Wall speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.50 | 1.30 | 1.94× | 2.59 | 1.30 | 1.94× |
| 32 | 7.37 | 5.72 | 1.48× | 7.53 | 5.72 | 1.48× |
| 400 | 78.65 | 56.27 | 1.22× | 78.65 | 56.27 | 1.23× |

The [raw CSV](../results/v7_cached.csv) stores seconds. Durations in the table are medians per call. Speedups take the median of regular time divided by cached time within each of the 15 pairs per batch size. The same split's setup time and equivalence checks repeat in all its records. System load on the shared host varied across experiments. Compare times within this run only, and benchmark on the target host for deployment.

On all three 400-row test sets and for each timed pair, regular and cached predictions had a maximum absolute probability difference of zero. The largest difference when comparing the cached 400-row result to prefixes and 37-row chunks was 2.99 × 10⁻⁸ or less. The checks require errors at most 2 × 10⁻⁶. The implementation changes arithmetic order, so bitwise identity may depend on the platform and data.

## Direct comparison with V6

A separate [48-pair run](../results/v7_fast.csv) times V6 and cached V7 side by side using the [same three splits, warm-ups and alternating order](V7_BENCHMARK.md). Training includes feature construction, fitting and packing, plus cache setup for V7. V6 uses smoothing and validation selection. V7 uses a fixed 16 epochs. The times reflect all these differences.

| Operation | V6 CPU, ms | Cached V7 CPU, ms | CPU speedup | V6 wall, ms | Cached V7 wall, ms | Wall speedup |
|---|---:|---:|---:|---:|---:|---:|
| Train on 1,200 | 3,628.38 | 854.11 | 4.40× | 3,765.24 | 854.46 | 4.53× |
| Predict 1 | 2.71 | 1.51 | 1.80× | 2.72 | 1.58 | 1.80× |
| Predict 32 | 16.79 | 6.76 | 2.51× | 16.79 | 6.77 | 2.51× |
| Predict 400 | 110.73 | 68.22 | 1.59× | 110.73 | 68.23 | 1.59× |

Speedups are median within-pair V6 / cached V7 ratios over three training pairs and 15 prediction pairs per query size. Against the independently refitted dense V7 reference, the maximum probability difference was below 1.20 × 10⁻⁷.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v7_cached --data-dir data --out rerun
python -m experiments.v7_cached --summary --out results
python -m experiments.v7_benchmark --cached --data-dir data --out rerun
python -m experiments.v7_benchmark --cached --summary --out results
python -m unittest tests.test_v7_cached -v
```

The summary checks pair coverage, execution order, finite positive times and recorded errors. The tests compare feature maps, probabilities, prior adjustments and predictions for unseen wilderness regions on synthetic rows.
