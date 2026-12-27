# Paired V8 and cached V7 performance on COVER

The [benchmark](v8_speed.py) compares the natural-sampling [V8 Predictor](v8_cover.py) with the optimized [V7 CachedPredictor](v7_cached.py). On three matched splits, V8 trains faster and improves batched prediction throughput. Single-row latency is slightly worse by the paired CPU ratio.

| Operation | Pairs | V7 CPU ms | V8 CPU ms | CPU speedup | V7 wall ms | V8 wall ms | Wall speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train 1,200 rows | 3 | 2,293.18 | 814.58 | 2.73× | 2,305.57 | 814.77 | 2.68× |
| Predict 1 row | 15 | 1.584 | 1.496 | 0.97× | 1.588 | 1.499 | 0.97× |
| Predict 32 rows | 15 | 12.55 | 9.45 | 1.32× | 12.55 | 9.45 | 1.32× |
| Predict 400 rows | 15 | 171.80 | 56.09 | 2.75× | 171.80 | 56.09 | 2.72× |

Durations are medians per call. Speedups are the medians of V7 time divided by V8 time **within each pair**. Separate medians can reverse the ordering, as for the single-row measurements. Training CPU ratios on seeds 13101 through 13103 are 1.045, 4.412 and 2.728. Both host load and the small number of training pairs limit the precision of the estimates. The [48 raw pairs](../results/v8_speed.csv) use seconds.

## Protocol and checks

- Use one CPU thread and the same 1,200 natural-prevalence training examples for each pair. Both models accept raw 54-column features. Neither requires validation rows for training. Fit each version once before timing to exclude one-time setup costs. Time feature fitting, optimization, packing, and any predictor preparation, excluding data loading and splitting.
- Query the same prefixes of each 400-row test sample. Warm each predictor once at each size, then time five pairs, alternating order across splits and repetitions. These are repeated timings of the same inputs. They yield three splits, with possible overlap between draws.
- Separately refit the V8 feature map and network with each seed. Compare uncompressed predictions on the 400 rows against the packed V8 API. The maximum absolute probability error was 2.385 × 10⁻⁷ or less. Comparing the full batch against chunks of 37 and prefixes of 1 and 32 gave differences of at most 5.961 × 10⁻⁸. The checks require probabilities in [0, 1], row sums within 2 × 10⁻⁶ of one, and errors at most 2 × 10⁻⁶.
- These timings measure the whole training and inference pipelines. The changes include local neighborhood construction, the discriminant model, kernel computations, initialization and training length. The ratios cannot isolate the effect of sparsity. They apply to the standard V8 predictor under this measurement protocol.

## Reproduction

The summary and tests run without downloaded data. To measure the same protocol locally, fetch the public pool and write the outputs to a separate directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.v8_speed --out results --summary
python -m unittest tests.test_v8_speed -v
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v8_speed --data-dir data --out runs/v8
```
