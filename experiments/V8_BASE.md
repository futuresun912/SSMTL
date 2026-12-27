# V8 • Fresh split replays and matrix reuse

The [runner](v8_base.py) uses the [V7 presets](V7_BASE.md) unchanged on seeds 13101–13120, with two consecutive blocks of ten. All six datasets use the original training fractions. These splits reconstruct public data without the original MAT indices. Repeated draws may overlap. No model is refitted on validation examples.

## What changed

The full matrix models use all four penalties, two components and φ = 2. We compared two independent fits per draw, starting at zero.

- RF1 and SARCOS have identical inputs across tasks. [SharedProblem](v8_base.py) computes one common Cholesky factor for tall, exactly equal centered designs. It updates all outputs together using a matrix product in the ADMM loss step. Wide or unequal designs fall back to the original operator. We form the predictor features once per partition. Per-response standardization and the ridge evidence calculation still use all task outcomes.
- Isolet uses a shared RBF kernel PCA basis, retaining all eigenvalues above 10⁻⁹. We reconstruct the square training distance matrix from the upper triangle already needed for the median distance, then reuse the centered kernel for training projections. Validation and test points project against the same training basis. ADMM uses the existing dual operator for the 599-column basis.
- Parkinsons uses 42 patient-specific designs. The opt-in [batched loss gradient](../ssmtl/hybrid.py) pads centered and normalized training designs with zeros and multiplies them in batches. Padding leaves the task Grams unchanged. The Lipschitz bound still uses the unpadded matrices. If the padded design needs more than 1.5 times the original row count, the solver falls back to the original loop. GenGL smoothing radius .06, gradient restarts and exact sparse-group updates are unchanged.
- MNIST and SSD use the original V7 paths with the validation checkpoint maximizing binary accuracy plus macro AUC. Neither classifier contributes to the timing comparison.

## Matched training costs

Use a single numerical thread. Warm both paths on an unscored split (12190) per dataset. Alternate execution order by seed. Time data splitting, feature construction for all three partitions and training, excluding pool loading, scoring and parity checks. Report the median of V7 time divided by V8 time within each pair. The [timing summary](../results/v8_base_timing.csv) includes process CPU time and wall time in seconds. The shared host had variable load. Neither the small Parkinsons difference nor the Isolet fit-only difference establishes a reproducible speedup in isolation.

| Dataset | Process CPU ratio | Wall ratio | CPU wins, V8 | Fit-only CPU ratio |
|---|---:|---:|---:|---:|
| RF1 | 1.44× | 1.45× | 20/20 | 1.19× |
| SARCOS | 1.65× | 1.61× | 18/20 | 1.45× |
| Isolet | 1.32× | 1.32× | 19/20 | 1.01× |
| Parkinsons | 1.03× | 1.02× | 13/20 | 1.01× |

All 80 pairs produced identical mapped features on these draws, identical iteration counts and the same exact zero entries in the summed coefficient matrix. The largest absolute component difference was below 6.16 × 10⁻¹³. The largest absolute prediction difference across training, validation and testing was below 3.60 × 10⁻¹³. Reordered floating-point operations can vary with input or platform.

## Predictive results

[Mean and sample SD by block](../results/v8_base_summary.csv). Regression MAE uses units of training response SD. Score each task separately, then take the unweighted mean. A zero feature row has only zero coefficients after summing both components. For transformed inputs, it describes a coordinate of the fitted representation.

| Dataset | nMSE | MAE | EV | Zero rows | Zero entries |
|---|---:|---:|---:|---:|---:|
| [RF1](../results/v8_base_rf1.jsonl) | .11652 | .17836 | .88444 | 61.41% | 66.93% |
| [SARCOS](../results/v8_base_sarcos.jsonl) | .04555 | .14818 | .95475 | 15.04% | 20.61% |
| [Isolet](../results/v8_base_isolet.jsonl) | .30328 | .40545 | .70830 | 44.50% | 44.52% |
| [Parkinsons](../results/v8_base_parkinsons.jsonl) | .89627 | .75830 | .14998 | 61.84% | 71.63% |

The first block reaches all 12 regression means. The second reaches 11. Parkinsons nMSE (.88597 and .90656) averages .89627 with sample SD .02350, above the .8958 paper target. The same discrepancy occurs in the V7 reference path on these splits. This experiment tests interpolation within patients.

| Dataset | Binary ACC | Macro AUC | Top-1 | Zero neurons | Zero weights |
|---|---:|---:|---:|---:|---:|
| [MNIST](../results/v8_base_mnist.jsonl) | .989225 | .99628 | .94400 | 31.00% | 32.64% |
| [SSD](../results/v8_base_ssd.jsonl) | .977511 | .98975 | .875125 | 42.04% | 44.36% |

ACC averages one-vs-rest binary accuracies. Macro AUC is the arithmetic mean across classes. The first and second blocks each meet all four classifier means. Across these six datasets the original 20-draw panel meets 15 of the 16 means.

## Separate Parkinsons recalibration

After observing the V8 discrepancy we ran a new [validation study](../results/v8_voice_dev.csv) on seeds 12231–12238, using only the training and validation portions. We crossed the shared and patient-adaptive metric choices with six settings for γ₁, γ₂ and the [reliability slope](V6_VOICE.md). Among candidates within .0005 absolute mean validation nMSE of the best, we chose the largest mean exact row sparsity. The shared metric, γ₁ = .00007, γ₂ = .003 and slope 1.6 had mean validation nMSE .87603 and 39.55% exact zero rows. The same hybrid solver and two-component objective apply throughout.

The [paired test](../results/v8_voice.jsonl) uses new seeds 13201–13220. We keep this panel separate from the 13101–13120 [frozen-preset comparison](../results/v8_base_parkinsons.jsonl). Both versions score the same patients and rows within each pair. A seed change does not guarantee disjoint cases across draws.

| Version | nMSE ± SD | MAE | EV | Zero rows | Zero entries |
|---|---:|---:|---:|---:|---:|
| Frozen V7 settings | .88008 ± .02026 | .76107 | .16272 | 62.27% | 72.14% |
| Recalibrated | .87888 ± .02070 | .76074 | .16347 | 40.16% | 55.46% |

Both versions reach all three paper means in both new ten-draw blocks. The selected preset lowers mean paired nMSE by .00120, with paired SD .00351 and 13/20 wins, at the cost of fewer exact zeros. Most of the numerical difference from .89627 reflects the changed split panel. The [summary](../results/v8_voice_summary.csv) includes all 20 pairs and both halves.

## Component count

[Matched comparison](../results/v8_base_components.csv) on the same first five seeds per dataset. The one- and three-component controls use the same training features, full mode, φ and γ strengths, with geometric weighting over the available components. We keep the regularization and accuracy tolerances fixed. The table gives mean nMSE. The differences are small and the two-component fit does not consistently outperform the alternatives.

| Dataset | One | Two | Three |
|---|---:|---:|---:|
| RF1 | .095806 | .095793 | .095793 |
| SARCOS | .050396 | .049958 | .049913 |
| Isolet | .315522 | .315544 | .315824 |
| Parkinsons | .879615 | .879898 | .879992 |

## Reproduction

From the repository root, the first two commands read the archive only. The last two perform new training and preserve the archived measurements.

```bash
python -m experiments.v8_base --summary --out results
python -m unittest tests.test_v8_base -v
python -m experiments.fetch_large --data-dir data rf1 sarcos isolet parkinsons mnist ssd
python -m experiments.v8_base --data-dir data --out runs/v8
```
