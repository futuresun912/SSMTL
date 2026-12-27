# SSMTLm implementation and validation

## Estimator

Write the feature-by-task coefficient matrix as the sum of h components. Let s = φˡ for layers l = 1, …, h. In addition to the sum of half mean squared errors over tasks, Table 1 and supplementary Table A1 give the following four penalties on each component.

| Level | Scalar weight | Sum |
|---|---:|---|
| Task, vector | γ₁/s | Euclidean distance between columns for each unordered task pair |
| Task, element | γ₁s | Squared entry differences over each unordered task pair and all rows |
| Feature, vector | γ₂s | Euclidean norms of rows |
| Feature, element | γ₂/s | Absolute values of all entries |

The squared difference in Table A1 is intentional. The demo's string mismatch disabled the task operators. It also assigned biases to individual training observations and indexed them for test prediction. We use one unpenalized intercept per task through training centering. No test statistics enter training or prediction. For prediction, call `model.predict(list_of_task_matrices)`. Scaling in the experiment scripts is a separate preprocessing step.

## Solvers

The default `Problem.fit` uses consensus ADMM for the unsmoothed objective. Put B = sum of components, Z = W and Q = WDᵀ separately for each component where D is the complete task incidence matrix divided by √m. The data term acts on B, row and entry shrinkage act on Z, and pairwise vector shrinkage acts on Q. The quadratic pair term stays in the W update. Since DᵀD = I − 11ᵀ/m, the linear solve for W splits into the task mean and its orthogonal complement. The sum of components contributes a rank-one term in each space. This gives an exact update by the Sherman–Morrison identity. The data proximal step reuses Cholesky factors or their solved matrices at fixed ρ, in sample space when the feature dimension is larger. Over-relaxation is 1.65. Only the consensus copies are updated by these proximal steps, so the default method does not form a block diagonal design or large Kronecker systems.

Every five iterations, compute the maximum absolute constraint violation and change of auxiliary variables divided by max(1, max |Z|). This is a practical stopping diagnostic, not a certificate of suboptimality. Return Z so group and entry zeros are exact. The reported main runs use ρ = 0.2, a tolerance of 10⁻⁵ and at most 2,000 iterations. This differs from the paper's objective-change stopping rule. `convergence.py` extends only capped final fits to 20,000 iterations at their original settings. It does not change the table.

An alternative `fit_spg` implements smoothed accelerated gradient with adaptive restart. Its envelope uses blockwise projection for each nonsmooth term as in Section 5. Unlike the fixed scalar step schedule in the old demo, the step bound uses the normalized design spectral norm and m, the largest eigenvalue of the complete graph Laplacian. Its gradient stopping residual differs from ADMM. The microbenchmark checks this vectorized envelope and its gradient against explicit sparse operators at identical inputs. It does not time training with ADMM.

## Data and metrics

Repetitions use fresh seeded 60/20/20 splits. Subsets can overlap across repetitions. Train means and population standard deviations scale each task's predictors and response. MAE is in units of the training response SD. The distributed paper did not specify the exact MAE normalization or provide the original MAT partitions.

| Pool | Reconstruction |
|---|---|
| RF1 | OpenML 41483. Exclude 120 incomplete lag rows from 9,125 before drawing 1,000 observations. Validate both time series and the 48-hour horizon. All eight outputs share the same rows. Randomly split overlapping windows measure interpolation across the series. A future-only deployment would require a purged time split. |
| SARCOS | Pool 48,933 examples, keeping the first occurrence of each distinct feature vector. The 4,449 original test inputs also occur in training. Sample 1,000 from 44,484 distinct designs, retaining all seven torques. |
| Parkinsons | Predict total UPDRS from 16 acoustic features. No time, age, sex, subject number or motor UPDRS as predictors. The supplement does not name the UPDRS column. Each of the 42 patients is a task. Split the 5,875 observations within patients. These scores do not measure new-patient generalization. |
| Isolet | Use the 617 predictors in UCI, despite the 671 in Table 3. The five official recording groups supply 200 examples each for 1,000 total. Regress on the letter index. `--per-task` is an optional, different protocol. |

Use the original demo's macro averages of taskwise MSE / variance of test targets, mean absolute error, and 1 − variance of residuals / variance of test targets. The supplementary formulas appear to contain extra factors of sample size. Under the demo definitions nMSE + EV = 1 + mean over tasks of squared mean residual divided by target variance. The Parkinsons pair printed in Table 2 sums to 0.9939, inconsistent with this identity. The table comparisons are numerical targets and cannot establish protocol equivalence.

## Model selection and sensitivity

Use the finite grid in `shallow.candidates`, rescaled by the mean training count for the normalized loss. It covers a subset of the paper's ranges. Rank short runs of up to 80 steps by validation nMSE, then train the best three configurations from zero to the full cap. Use one winner for all test scores. The four ablations remove the complementary terms. The h=1 and h=3 variants retain all four. Paired two-sided Wilcoxon tests on the 10 nMSE values compare full versus controls with Holm correction across the 20 comparisons. Overlapping resamples limit inferential interpretation. The baseline set differs from the paper's supplementary Table A4.

- The enhanced Isolet pipeline uses an RBF kernel PCA basis fitted jointly to the 600 training observations. Its width and penalty strengths use validation data. Feature sparsity in this experiment refers to kernel coordinates.
- The enhanced Parkinsons pipeline compares log, empirical Gaussian rank and pitch-proxy representations of the same voice variables. It uses only training statistics and validation nMSE. The test set is unchanged.
- RF1 has one large error in seed 2029, retained in all main means. An exploratory check clips every input column to training quartiles extended by five interquartile ranges. The same filter is applied to all models, with the original choices frozen and all targets retained. It is separate from both headline counts. Repeat with `python -m experiments.robustness --out rerun` after the main runs.

For the optional legacy timing, run `python -m experiments.legacy_probe /path/to/ECAI2023_SSMTL-main.zip --out rerun`. It recognizes the original shallow demo by SHA-256, supplies the absent RF1 split in memory and limits it to three iterations. The source and corrected solver have different objectives and stopping rules, so no end-to-end speed ratio is inferred from that probe.
