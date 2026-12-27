# Exact support and task recovery on synthetic data

Section 6.1, Figure 2 is a visual comparison. It does not give numerical thresholds for exact support, task-pair F1 or prediction nMSE. We add these tests to the [original reproduction](SYNTHETIC.md). **SSMTLm+refit** is an extension. A four-penalty SSMTLm pilot proposes structure, then a separate validation and least-squares procedure estimates the final coefficients. Results for the unconstrained paper objective remain separate.

## Prediction and recovery

The paired seeds are 2023–2032. A second block uses 3101–3110. Each row gives means over ten independent generated problems. Prediction nMSE is lower when predictions are better. The reported spread is the sample standard deviation for SSMTLm+refit. Each method sees the same 256 newly generated diagnostic observations per task, only after fitting. GL, Pair-L2 and rMTFL are the scenario-specific controls from the original reproduction. Pair-L2 implements the pair regularizer in Table A1.

| Seeds | Data | Grid SSMTLm | Matched control | SSMTLm+refit | Restricted | Exact zeros in SSMTLm+refit |
|---|---|---:|---:|---:|---:|---:|
| Paired | GL | 0.000713 | 0.000650 | 0.000504 ± 0.000149 | 0.000530 | 87.500% |
| Paired | MeTaG | 0.030307 | 0.028971 | 0.0001035 ± 0.0000031 | 0.0001273 | 80.650% |
| Paired | rMTFL | 0.380635 | 0.263742 | 0.230473 ± 0.009631 | 0.230575 | 60.000% |
| Fresh | GL | 0.000822 | 0.000755 | 0.000569 ± 0.000100 | 0.000596 | 87.500% |
| Fresh | MeTaG | 0.027092 | 0.026568 | 0.0001016 ± 0.0000031 | 0.0001241 | 81.225% |
| Fresh | rMTFL | 0.390414 | 0.274738 | 0.237005 ± 0.012282 | 0.237084 | 60.000% |

SSMTLm+refit improved prediction nMSE against each of the two references in all 60 comparisons. All 60 fits matched the complete binary nonzero pattern, including dense tasks. Exact row and entry precision and recall were 1, with zero squared coefficient energy outside the true support. All 20 MeTaG fits recovered the same-group task pairs exactly, and all 20 rMTFL fits identified the dense tasks exactly. Both F1 scores were 1. This is evidence for the structure on these sampled problems. Dense coefficient estimation remains difficult. On fresh rMTFL problems the mean inlier and outlier nMSEs were 0.000312 and 0.710390.

The alternate **Restricted** estimator retains all four penalties through the final optimization. It recovered the active rows in all 60 runs and both task F1s were 1. Shrinkage also removed small true entries. It matched the full entry pattern in 19/20 GL, 20/20 MeTaG and 0/20 rMTFL runs. Every full-training SSMTLm pilot and every restricted fit met the solver tolerance.

![Absolute coefficients for the first paired seed](../results/v2_synthetic_recovery.png)

## Fixed training procedure

All three scenarios use one estimator that takes only the training designs and responses. It receives no generator name, true support, group labels, outlier positions, sparsity count or diagnostic observations. These choices assume the standardized, independent designs, zero intercepts and relatively strong signals of the synthetic protocol. Development used separate seeds. The constants below were kept fixed across the two reported blocks.

1. On the first 40 observations per task, divide each response by its training RMS and solve the original four-term problem with two components, phi 2 and gammas 0.00001 and 0.01. Rescale the fitted columns to response units. This is the **Normalized** pilot when refitted on all observations.
2. Rank rows by their Euclidean norm across unit-length pilot columns. A batched QR computes relative residual sums of squares along the nested support path for all tasks. With m tasks, n rows per design and p features, consider sizes k from zero to the smaller of p and n minus the ceiling of the square root of n. Select the minimum of the mean log relative residual plus the complexity penalty below. Least squares on that support gives **Rows only**.

   $$\frac{k\log n}{n}+\frac{2\log {p\choose k}}{mn}+\frac{2k(k+1)}{n(n-k-1)}.$$

3. For underdetermined designs, consider a robust alternative when a task's relative residual exceeds both 0.005 and eight times the median. Re-estimate the shared support on the remaining tasks, then recompute the residual flags. For flagged tasks use weighted minimum-norm regression. Its variance prior adds the mean squared ordinary active coefficient on selected features to a common background. The background uses the remaining response energy divided by p, floored at half the total response energy divided by p.
4. Also consider equal-column groups inferred by Ward clustering of unit-length pilot columns. Sweep linkage heights up to 1. Assign fragments too small for a pooled full-rank fit to the nearest estimable centroid. Refine memberships by training residuals for up to ten steps. Fit each group jointly by QR, keep coefficients whose magnitude exceeds their estimated standard error times the square root of twice the log of p squared times the number of groups, then refit by least squares.
5. Choose among the pilot and all estimable alternatives by the mean task-relative squared residual on the remaining ten observations per task. If pooling wins, prefer the fewest groups among pooled candidates within one standard error of its loss. Refit on all 50 observations. Preserve the inferred partition when pooling and re-estimate feature supports. Each final coefficient is either an estimated value or an exact zero. Scoring adds no threshold.
6. **Restricted** separately continues the four-term optimizer on the selected mask and equality constraints, starting from the refit. It scales by a common response RMS to preserve equality. The feature proximal update projects onto tied columns and zeroes excluded coordinates before sparse group shrinkage. For flagged tasks the quadratic proximal update restricts the coefficient sum to the range of the diagonal variance matrix times the transposed design. Gammas are 0.000001 and 0.001. Both solvers use rho 0.2, tolerance 0.00001 and an iteration cap of 1000. Validation scores the original structural proposals, before this alternate continuation.

## What accounts for the improvement?

The refit is consequential. With the same validation and refit, a minimum-norm pilot ties SSMTLm on GL and paired rMTFL. On fresh rMTFL it recovers the entire support on 7/10 seeds. It performs poorly on fresh MeTaG with nMSE 0.079908. Forcing a shared row set without pooling or a dense alternative gives fresh nMSE 0.089495 on MeTaG and 0.399749 on rMTFL.

Removing the two task penalties from the pilot while retaining the refit gives the same exact support and prediction results as the full pilot to numerical precision. Removing the two feature penalties instead recovers all entries in 19/20 GL and 20/20 MeTaG problems, but in 0/20 rMTFL problems. The task-only pilot yields mean fresh rMTFL nMSE 0.954594 after selection and refit. These experiments therefore support the utility of feature penalties in this setting without establishing that all four penalties are necessary. The extra structure search, assumptions and refitting must be credited explicitly.

Each penalty ablation holds the remaining penalty strengths fixed and passes through the same validation and refit procedure. The task-only solver uses rho 0.001 because the larger consensus parameter reached the iteration limit after dropping the stronger feature penalties. This numerical adjustment was checked on a separate development problem for convergence, without scoring prediction or support. All 120 full-data ablation pilots then converged.

On one BLAS thread, measured mean validation and refit times across the 20 seeds were 0.164 s on GL, 1.430 s on MeTaG and 1.471 s on rMTFL. The original SSMTLm grid took 2.397 s, 13.115 s and 15.402 s respectively. These are end-to-end wall times under variable shared load and different search budgets. They cannot isolate a solver speedup. The restricted variant includes the additional continuation cost.

## Reproduce

Use the project dependencies plus Matplotlib for the optional figure. Run from the repository root.

```bash
python -m experiments.synthetic --output rerun/paired
python -m experiments.synthetic --start 3101 --output rerun/fresh
python -m experiments.v2_synthetic --out rerun --plot rerun/v2_synthetic_recovery.png
python -m experiments.v2_synthetic_ablation --out rerun
python -m experiments.v2_synthetic_compare --out rerun --paired-ref rerun/paired/synthetic.csv --fresh-ref rerun/fresh/synthetic.csv
python -m unittest tests.test_v2_synthetic
```

Use `--repeats 1 --series paired` on the main V2 command for a smoke test. Comparison requires all seeds. The paired references are in `results/synthetic.csv`. The fresh reference files are the unchanged original command's output with names prefixed by `v2_synthetic_fresh_reference`. The V2 result files carry the prefix `v2_synthetic`.

- The main CSV records per-fit coefficients' diagnostics, selected family, full-data pilot convergence, restricted residuals and timings. Intermediate estimates share work with the refit and have blank standalone timings. The feature and task CSVs record penalty ablations. Their summary is separate.
- The comparison CSV reports paired differences, sample standard deviations, wins, ties and losses. Positive differences favor SSMTLm+refit. Ties allow absolute tolerance 1e-12 and relative tolerance 1e-10.
- The full-matrix zero fraction and exact-entry match always include every task. For rMTFL, the other sparsity measures use the ordinary tasks only at scoring, since dense outliers are active almost surely. Pair F1 uses exactly equal fitted columns. Outlier F1 uses tasks explicitly assigned to the dense branch. Blank metric fields indicate an inapplicable diagnostic.
