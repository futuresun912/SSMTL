# Recovering structure in the three synthetic scenarios

From the repository root, run the following command. The plot is optional and requires Matplotlib.

```bash
python -m experiments.synthetic --output results --plot recovery.png
```

The command writes one row per run to `synthetic.csv` and means and sample standard deviations to `synthetic_summary.csv`. It always plots the first seed, with the same absolute-coefficient scale for each panel. For a quick check without replacing the full results, use `python -m experiments.synthetic --repeats 1 --output quick-check`.

## Data and validation

Section 6.1 and Figure 2 of Fei et al. (ECAI 2023) specify three generative models. The figure is qualitative. The quantitative diagnostics below are additions to the paper.

| Scenario | Features × tasks | Coefficient matrix |
|---|---:|---|
| GL | 80 × 10 | Ten randomly chosen rows with independent zero-mean Gaussian entries of variance 3. |
| MeTaG | 100 × 32 | Ten shared rows of value 3. Tasks 17–24 and 25–32 each add 1 on 20 randomly chosen rows. We sample these supports independently, allowing overlap and additive values. |
| rMTFL | 200 × 30 | Twenty rows as in GL. The last ten tasks add an independent standard Gaussian vector of length 200 each. |

Each task has 50 independent standard Gaussian design vectors and response noise with standard deviation 0.1. We interpret the second parameter of the paper's Gaussian distributions as variance. Model intercepts are zero. The 10 seeds are 2023 through 2032.

Within each task, the first 40 observations train candidates and the remaining 10 select hyperparameters. Selection minimizes the task average of squared validation error divided by squared validation response norm. The chosen configuration is refit on all 50 observations. Selection never uses the true coefficients, memberships, support sizes, or fresh diagnostic samples. The same two-component SSMTLm family with all four operators and the same grid are used in all three settings. The scenario name only determines the comparator and the relevant scoring rules.

- SSMTLm uses `h=2`, `phi=2`, task coefficients from {0.00001, 0.001, 0.01} and feature coefficients from {0.01, 0.03, 0.1, 0.3, 1}. Strengths refer to a sum of half mean-squared task losses. The synthetic grid is separate from the real-data protocol.
- MinNorm is the per-task minimum-norm least-squares solution. GL uses a row penalty with strength from {0.01, 0.03, 0.1, 0.3, 1}. The rMTFL control uses row and column penalties on separate additive components. Row strengths are {0.01, 0.1, 1} and column strengths multiply the row strength by {0.5, 1, 2} times the square root of the feature-to-task ratio.
- Pair-L2 uses the sum of Euclidean distances over distinct pairs of task coefficients, with strength from {0.001, 0.01, 0.1, 1, 10}. This is the unconstrained pair penalty shown for MeTaG in supplementary Table A1. For that expression alone, any sum of component penalties is bounded below by the smallest strength times the penalty of the sum, by the triangle inequality. Placing the entire matrix in the cheapest component achieves the bound. This control makes no claim to reproduce additional constraints or the full published MeTaG software.
- Grid screening allows at most 200 iterations per fit and the refit cap is 1,000. The CSV records the refit iteration count. A cap can be reached before convergence. Per-run elapsed time includes validation and refitting, excludes data generation and external scoring, and is unsuitable for comparing solver speed across methods with different search spaces.

## Reading the metrics

AP is average precision, a threshold-free ranking score. A value of 1 denotes perfect ordering of positives before negatives. Recall at *k* uses the true number of positives **only in scoring** and allocates ties at the cutoff fractionally. These metrics measure the recovered ranking, so even a dense matrix can score perfectly. They cannot establish exact sparsity.

| Metric | Positives | Score used to rank |
|---|---|---|
| GL and MeTaG row AP | Any active row of the true matrix | Euclidean row norm |
| rMTFL row AP | The 20 rows before adding outliers | Median absolute coefficient across all tasks |
| MeTaG task AP | Same-group task pairs, with group sizes 16, 8 and 8 | Negative Euclidean distance between fitted task columns |
| rMTFL task AP | The 10 outlier tasks | Median absolute coefficient across all rows |

`relative_coef_error` is the Frobenius norm of the error divided by the norm of the truth. `fresh_nmse` uses 256 additional independent diagnostic observations per task and averages the ratio of mean squared error to response variance across tasks. For rMTFL, the CSV also separates the 20 ordinary and 10 outlier tasks. These samples are generated only for scoring. Under rMTFL, a dense 200-dimensional outlier vector is observed through just 50 training examples. Recognizing an outlier and accurately estimating its coefficients therefore require different evidence.

## Auditing exact support

Run `python -m experiments.synthetic_audit --output results` after the main experiment. This replays only the selected SSMTLm refits using the recorded hyperparameters and iteration counts. It checks the coefficient error against each source row and writes `synthetic_audit.csv`.

`full_matrix_zero_fraction` counts exact zeros in the fitted matrix summed across components. Support precision, recall, and the share of fitted squared coefficient mass outside the true entry support use no cutoff or post-fit pruning. These latter metrics use all GL and MeTaG tasks and the 20 ordinary tasks in rMTFL, since every outlier entry is active almost surely. This restriction applies only to scoring. A row counts as active if it has at least one nonzero entry among the evaluated tasks. The audit also records the optimizer residual and convergence flag.

## Results from the checked-in runs

Each entry is a mean over 10 seeds. AP is higher when the relevant rows, task pairs, or outliers rank first. The CSV includes sample standard deviations.

| Scenario | Fit | Row AP | Task AP | Relative coefficient error | Fresh nMSE |
|---|---|---:|---:|---:|---:|
| GL | MinNorm | 1.00000 | — | 0.60170 | 0.37175 |
| GL | GL | 1.00000 | — | 0.01473 | 0.00065 |
| GL | SSMTLm | 1.00000 | — | 0.01618 | 0.00071 |
| MeTaG | MinNorm | 0.80396 | 0.75638 | 0.70484 | 0.50060 |
| MeTaG | Pair-L2 | 0.99990 | 0.99585 | 0.17852 | 0.02897 |
| MeTaG | SSMTLm | 0.99990 | 0.99433 | 0.18221 | 0.03031 |
| rMTFL | MinNorm | 0.93028 | 1.00000 | 0.86507 | 0.74999 |
| rMTFL | rMTFL | 1.00000 | 1.00000 | 0.69606 | 0.26374 |
| rMTFL | SSMTLm | 0.99929 | 0.99333 | 0.76170 | 0.38064 |

| SSMTLm scenario | Exact zeros, all tasks | Row precision | Row recall | Energy off support | Converged refits |
|---|---:|---:|---:|---:|---:|
| GL | 48.612% | 18.042% | 100.000% | 0.003% | 10/10 |
| MeTaG | 8.950% | 44.600% | 100.000% | 1.002% | 10/10 |
| rMTFL | 53.522% | 11.496% | 100.000% | 5.808% | 10/10 |

The rankings and low off-support energy support the qualitative pattern in Figure 2. Exact support recovery remains weak. In the GL setting, for example, the correct 10 rows rank first in every run, but an average of 55.5 rows contain at least one nonzero value. In the MeTaG setting, no row goes exactly to zero. The controls also show that high AP alone does not identify a uniquely good model. Even MinNorm ranks the GL rows and rMTFL outliers perfectly. Each matched regularizer has lower mean fresh nMSE than SSMTLm on its own scenario.
