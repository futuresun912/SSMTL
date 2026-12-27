# COVER training and prediction times

The [benchmark](v7_benchmark.py) measures the public V6 and V7 APIs on the same untransformed 54-column rows. On three natural-prevalence draws, V7 used less CPU time for training and for 32- and 400-row predictions. V6 had lower single-row latency.

| Operation | Pairs | V6 CPU, ms | V7 CPU, ms | CPU ratio | V6 wall, ms | V7 wall, ms | Wall ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train on 1,200 | 3 | 11,914.69 | 2,616.43 | 4.53× | 12,469.45 | 2,665.99 | 4.68× |
| Predict 1 | 15 | 9.75 | 11.35 | 0.81× | 10.08 | 11.36 | 0.89× |
| Predict 32 | 15 | 62.26 | 31.62 | 2.04× | 90.34 | 36.19 | 2.07× |
| Predict 400 | 15 | 406.39 | 257.63 | 1.50× | 599.03 | 581.39 | 1.50× |

Elapsed times are medians per call. Each ratio is the median of V6 time divided by V7 time **within each pair**. This can differ substantially from dividing the marginal medians, especially for 400-row wall times on the shared host. The [48 pairs](../results/v7_benchmark.csv) record seconds. Five repeated predictions on the same batch measure timing variation. The benchmark uses three splits of COVER, and rows may recur across seeds.

## Protocol

- Seeds 11101, 11102 and 11103 determine the natural splits. Training starts after drawing rows and includes the feature map, fit and packing. Both APIs train on the same 1,200 cases. [V6](v6_inference.py) uses smoothing and the joint validation policy on 400 further rows. [V7](v7_cover.py) uses its fixed 16 epochs without validation. Both use the natural class prior. These whole-pipeline times include different features and training policies, so they cannot isolate the effect of sparsity.
- Run both training paths once before measuring them. For inference, warm each predictor once at each batch size. Use the first 1, 32 or 400 held-out rows with the default optimized prediction APIs. Alternate which version goes first across seeds and repetitions. Exclude data loading, splitting and correctness checks from the timers.
- Independently refit the V7 map and unpacked network with the same seed. For all 400 queries per seed, the maximum absolute probability difference between this reference and packed V7 was 1.20 × 10⁻⁷ or less. Repeating predictions with 37-row chunks or with 1- and 32-row prefixes changed probabilities by at most 2.99 × 10⁻⁸. Require finite values in [0, 1] with row sums within 2 × 10⁻⁶ of one. Apply that same tolerance to both differences.
- Use one CPU thread. The run used a shared Intel Xeon Platinum 8573C host with Python 3.12.16, CPU PyTorch 2.7.1, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Durations depend on host load and processor. Recheck locally before estimating deployment latency.

## Reproduce

The summary and tests can run using the archived CSV alone. Fitting from scratch requires COVER.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v7_benchmark --data-dir data --out rerun
python -m experiments.v7_benchmark --summary --out results
python -m unittest tests.test_v7_benchmark -v
```
