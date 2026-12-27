# Sparse prediction on four regression datasets

The [original implementation](SHALLOW.md) describes the objective, label definitions, sampling, preprocessing and scoring. We use the same per-task macro nMSE, MAE in training-response SD units and EV. The original MAT files are still unavailable. The 2023–2032 split seeds match our first reconstruction. The second block uses 3101–3110. The splits come from the same public pools, so observations can overlap across repetitions. The different seeds do not constitute a second population.

## Changes to the design matrices

All models retain the two-component Table A1 objective with all four terms unless explicitly ablated. Features, regularization strengths and tolerances are identical between blocks. They are engineering choices guided by exploratory validation on other splits. This is an extension of the paper.

| Dataset | Columns | Design | γ₁ | γ₂ | ADMM ρ |
|---|---:|---|---:|---:|---:|
| RF1 | 64 | Clip predictors to training Q1 − 5 IQR and Q3 + 5 IQR before standardization. All sampled rows and original targets remain. | 0.00006 | 0.0012 | 0.07 |
| SARCOS | 133 | Augment 21 joint variables by 7 smooth friction terms, 28 velocity products, 49 position–acceleration products and 28 position products. Standardize after expansion. | 0.00018 | 0.0016 | 0.10 |
| Parkinsons | 128 | Nine acoustic contrasts followed by a shared training-only Nyström basis. Total UPDRS is the target. | 0.0001 | 0.0007 | 0.018 |
| Isolet | 599 | Center and diagonalize a pooled training RBF Gram matrix. Use positive modes above 1e−9 with bandwidth 0.6 times the median squared distance. | 0.075 | 0.0016 | 0.5 |

For Parkinsons, use only the 16 voice columns. The contrasts include log relative-to-absolute jitter, a pitch proxy, and ratios of jitter, shimmer and nonlinear voice measurements. Each patient supplies separate training mean and SD values. Clip standardized values at ±2.6. Multiply by the nine gains in [v2_voice.py](v2_voice.py) and normalize each patient's mean squared training norm to one. With squared Euclidean distance d, the kernel is 0.2 times the dot product plus 0.5 exp(−d/0.6) plus 0.3 exp(−d/2). The first eight randomly shuffled training rows per task form 336 shared landmarks. Take the 128 leading positive eigenmodes. No date, row position in the original file, patient number, demographics or motor score enters the predictor. Results measure interpolation within patients.

The indicators in the last three rows below describe transformed coordinates. A zero kernel coefficient does not identify an unused raw acoustic channel.

## Selecting the support

Fit the full design, then compute a score for each row by summing the squared product of its coefficient and training feature SD over tasks. Retain the smallest prefixes accounting for 80, 90, 95, 98, 99, 99.5 and 99.9 percent of this sum. Include all ties. Identical masks enter the path only once. Project all component matrices onto this common mask and recompute intercepts on training data. For prefixes first generated at 90 and 98 percent, also solve the restricted objective from scratch, except on Parkinsons to limit pairwise cost.

Keep the fit with the fewest nonzero rows within 1% relative validation nMSE of the best candidate. Break ties by nonzero count, then validation loss. Every test metric uses this single model. The initial fit is included separately for diagnostics. Solver diagnostics for a projected fit refer to its unprojected source. Zero counts use exact zeros in the sum of the component matrices. A zero contribution from a whole row is distinct from a single zero coefficient.

| Dataset | Zero rows, paired / fresh | Zero entries, paired / fresh |
|---|---|---|
| RF1 | 51.25% / 52.66% | 58.87% / 59.82% |
| SARCOS | 9.25% / 12.63% | 23.00% / 25.99% |
| Parkinsons | 78.91% / 80.62% | 79.17% / 80.82% |
| Isolet | 46.61% / 41.55% | 46.61% / 41.72% |

[All shallow results](../results/v2_shallow_summary.csv) include paired fixed-strength controls on RF1 and Isolet. Each control drops penalties outside its named family, or varies h with all four penalties retained. For RF1 task-only fits, a smaller ρ and larger cap address slower convergence. The full model's mean nMSE is lower than feature-only on Isolet but higher on RF1.

## Additional matched search

On seeds 3101–3110 each of the seven variants receives the same three global penalty multipliers (0.25, 1, 4) and projection path, without restricted refits. Select each variant's multiplier by validation nMSE. This is a separate ablation, excluded from the prediction tables. Paired wins use the lower test nMSE with absolute differences ≤ 1e−5 counted as ties.

| Dataset | Full | Feature | Task | Vector | Element | One component | Three components |
|---|---:|---:|---:|---:|---:|---:|---:|
| [RF1](../results/v2_ablation_rf1_summary.csv) | .09124 | .09106 | .09490 | .09144 | .09172 | .09127 | .09124 |
| [Isolet](../results/v2_ablation_isolet_summary.csv) | .31483 | .50235 | .30937 | .31366 | .31388 | .31250 | .31618 |

On RF1 the full fit beats the task-only fit on 9/10 draws and beats one component on 8/10 with two ties. On Isolet it wins against feature-only on 10/10 but loses to task-only and one component on 9/10. The evidence for a universal advantage of the full decomposition is mixed. Table A4 cannot be retested without the original paired predictions from MeTaG and GBDSP.

## Deployment

The [compact linear predictor](../ssmtl/deploy.py) sums component weights once and drops rows that vanish across every task. For a shared design it evaluates every task with a single matrix product. For unequal task sizes it stores weights by column. The following code uses the same fit and validation selection as the results.

```python
from experiments.v2_shallow import design, load_pool, split, parameters, select
from ssmtl.deploy import CompactPredictor

name = "rf1"
parts = split(load_pool("data", name), name, 2023)
train, val, test = design(name, parts)
_, (model, mask, *_) = select(train, val, parameters(name, "full"))
predictor = CompactPredictor.from_model(model, mask)
predictions = predictor.shared(test[0][0])
```

Use `predictor.predict(xs)` for distinct task inputs. The [CPU benchmark](../results/v2_shallow_benchmark.csv) times 9 × 200 repeats per test batch, median time, one BLAS thread. The reference is the same selected model with column indexing and `Model.predict`. The cached comparison prepares selected columns for both implementations outside the timed region. It excludes feature transforms, validation and training. Per-run timing varies with shared load. The maximum prediction discrepancy is below 4e−15. One Parkinsons run slowed down with indexing included. See both timing columns before drawing throughput conclusions.
