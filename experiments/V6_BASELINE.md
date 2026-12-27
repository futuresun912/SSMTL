# Matched V5 replays for V6

[Replay code](v6_baseline.py) applies the frozen V5 full models to seeds 9001–9020. Every JSON Lines file has one record per seed. The first ten and second ten can be summarized separately. Training uses 60% of each draw, with 20% each for validation and testing. No refit uses the validation rows. The public pools can overlap across draws, so dispersion measures sensitivity to resampling.

| Dataset | Train / validation / test | Settings |
|---|---:|---|
| [RF1](../results/v6_baseline_rf1.jsonl) | 600 / 200 / 200 | V5 ridge gains at level 2 |
| [SARCOS](../results/v6_baseline_sarcos.jsonl) | 600 / 200 / 200 | V5 centered dynamics and gains at level 2 |
| [Isolet](../results/v6_baseline_isolet.jsonl) | 600 / 200 / 200 | V5 kernel basis and gains at level 6 |
| [MNIST](../results/v6_baseline_mnist.jsonl) | 600 / 200 / 200 | Image translations and training PCA |
| [SSD](../results/v6_baseline_ssd.jsonl) | 1,200 / 400 / 400 | Training standardization |
| [COVER natural](../results/v6_baseline_cover_natural.jsonl) | 1,200 / 400 / 400 | V5 terrain and tree features |
| [COVER square-root allocation](../results/v6_baseline_cover_sqrt.jsonl) | 1,200 / 400 / 400 | V5 alternative training allocation and prior adjustment |

[Matrix settings](V5_SHALLOW.md) are selected by the V5 rule on the archived V5 development scores. All three use the same two-component ADMM implementation with the four GenGL terms. Regression sample counts refer to distinct sampled rows. The tasks share each RF1 or SARCOS row. Isolet uses five disjoint groups. MAE is in training response standard deviations. A zero row on a transformed design does not imply elimination of a raw input.

MNIST and SSD use the [direct subgradient path](../ssmtl/gengl_torch.py) checked against analytic differentiation in V5. They retain the earliest checkpoint maximizing validation ACC + AUC. The two [COVER arms](V5_COVER.md) use the earliest validation macro AUC maximum. They share validation and test indices. The square-root design needs class labels for the sampling pool and validation class frequencies for the final score adjustment. It changes the training distribution, so report it separately. All three classification datasets use arithmetic means of one-vs-rest binary accuracies and per-task AUCs. Multiclass top-1 is stored separately.

Run from the repository root. The committed V5 development CSVs are needed for the matrix presets. The command accepts a subset of names via `--dataset`. Elapsed times include shared-host variability and are descriptive only.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data rf1 sarcos isolet mnist ssd cover
python -m experiments.v6_baseline --data-dir data --out rerun
python -m unittest tests.test_v6_baseline -v
```
