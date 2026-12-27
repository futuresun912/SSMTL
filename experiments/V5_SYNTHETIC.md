# Noise-aware adaptive GenGL

The [estimator](../ssmtl/robust.py) learns finite feature and task penalties from a training pilot. It is an extension of [V4](V4_SYNTHETIC.md). The original four-term model is reported separately. All fitting functions receive X and y without the generator name, clean coefficients, support size, task labels or simulation noise SD. All zeros and equal task columns are measured directly on the coefficients used for prediction.

## Findings on fresh tasks

The final variant uses `fit_robust(x, y, refine=True)`. On each of three training noise levels, it recovered **30/30 ordinary row sets and 29/30 complete entry masks** across GL, MeTaG and rMTFL. Each design contributes ten training sets. A training set gets reused with different noise for the stress tests, so these counts do not represent 90 independent draws.

The table reports the [graph refinement experiment](../results/v5_synthetic_graph_summary.csv), seeds 8201–8210. Observations, training noise and evaluation samples match across variants. Fresh nMSE is averaged over tasks on 256 additional examples per task with noise SD .1. The ± values are sample SDs over ten draws.

| Training SD | Scenario | V4 nMSE | V5 refined nMSE ± SD | Refined wins over V4 | Full mask exact, V4 → refined |
|---:|---|---:|---:|---:|---:|
| 0.1 | GL | 0.00053050 | 0.00053050 ± 0.00009244 | 1/10 | 10 → 10 |
| 0.1 | MeTaG | 0.00029760 | 0.00010068 ± 0.00000303 | 9/10 | 9 → 10 |
| 0.1 | rMTFL | 0.23868152 | 0.23744526 ± 0.00789953 | 7/10 | 10 → 9 |
| 0.3 | GL | 0.00135661 | 0.00134796 ± 0.00025496 | 6/10 | 5 → 10 |
| 0.3 | MeTaG | 0.00024166 | 0.00013050 ± 0.00000680 | 7/10 | 9 → 10 |
| 0.3 | rMTFL | 0.23939847 | 0.23811412 ± 0.00781451 | 8/10 | 0 → 9 |
| 0.6 | GL | 0.00676175 | 0.00412639 ± 0.00081789 | 10/10 | 0 → 10 |
| 0.6 | MeTaG | 0.00309458 | 0.00023424 ± 0.00002304 | 8/10 | 3 → 10 |
| 0.6 | rMTFL | 0.24219446 | 0.24040486 ± 0.00782475 | 9/10 | 0 → 9 |

- Full-mask totals were 29 → 29, 14 → 29 and 3 → 29. Each denominator is 30. The refined model's only miss was rMTFL seed 8203 at each level. One feature was zero across the ten diffuse columns, missing ten entries. Row support and ordinary entry scores for rMTFL exclude diffuse columns when scoring, while full-mask equality counts **every** entry. Truth is used solely by the generator and scoring routines.
- MeTaG pairwise F1 for exact equality of fitted columns was 1 across all three levels. At SD .6 V4 averaged 0. F1 for identifying diffuse tasks from median absolute coefficients was 1 on rMTFL at each level. Those tasks remain hard to predict, with mean nMSE .71172, .71177 and .71208, versus .00031, .00128 and .00457 on ordinary tasks. Detection alone is insufficient to estimate 200 coefficients from 50 examples.
- Paired prediction wins / ties / losses against V4 were 17/10/3, 21/1/8 and 27/0/3 respectively. Absolute nMSE differences up to 10⁻⁹ count as ties. GL at SD .1 is essentially unchanged. A few difficult cases influence the MeTaG means. Results describe the tested designs only.
- On the same [270 records](../results/v5_synthetic_graph.csv), compare `v5_graph` with `v5` to isolate the two graph changes below. At SD .1 one isolated task joined a group, improving MeTaG mean nMSE from .00038441 to .00010068. No isolated tasks joined at .3 or .6. The two variants had identical full-mask counts on both stress levels. The noise-aware penalties account for most of the stress improvement.
- Median paired V4 / refined process CPU time ratios were **1.18× GL, 2.20× MeTaG and 1.37× rMTFL** over all three levels per scenario. Wall ratios were 1.15×, 2.25× and 1.37×. Fit order alternated by seed. All timings include the relevant pilot cost even when shared with a control. The new pilot deliberately uses a looser stopping criterion. These measurements compare complete estimators with different weights and tolerances. Individual fits ran with one numerical thread on a shared host.

## Earlier confirmation block and ablations

Development used training behavior on seeds 8701–8706. We examined residuals, cluster distances, fitted sparsity and iteration counts to design noise adaptation and the pilot schedule. We then ran the [first block](../results/v5_synthetic.csv) on seeds 8101–8110. It revealed that both V4 and V5 could leave an isolated MeTaG task outside its group on seed 8106. This motivated the optional graph refinement. We retained this entire block, developed the refinement using training data and checked it on the different seeds above.

Full entry masks recovered out of 30 in the [first block summary](../results/v5_synthetic_summary.csv) are shown below.

| Training SD | Direct | V4 | V5 with V4 pilot | V5 fixed entry level | V5 |
|---:|---:|---:|---:|---:|---:|
| .1 | 8 | 29 | 28 | 29 | 29 |
| .3 | 0 | 12 | 29 | 13 | 29 |
| .6 | 0 | 5 | 29 | 9 | 29 |

- Direct is the [V3 full model](v3_synthetic.py) on the unmodified training inputs, with Table 1 squared contrasts. The other methods use the Eq. (7) pilot and data-dependent second-stage penalties. Fresh nMSE of V5 was lower than direct on all 30 comparisons at each noise level. The comparison against V4 was mixed, especially on the MeTaG case above.
- Replacing the adaptive background entry level by .1 leaves the same V5 pilot, graph, row and ridge weights. Exact masks fell from 29 to 13 at SD .3 and from 29 to 9 at SD .6. Sparse support can improve without improving prediction on every draw.
- V5 with the V4 pilot retains the original ADMM settings on the pilot stage. At SD .3 and .6 the full-mask result remained 29/30. All 450 earlier and 270 later fit records reached the specified stopping criteria.

## Estimator

The [generator](synthetic.py) uses comparable scales and equal-size centered task designs. Let m be the task count, n the observation count per task and p the number of features. We assume a minority of diffuse tasks and roughly homogeneous observation noise on ordinary tasks. Repeated observations, correlated noise and poorly scaled or weak signals can invalidate the heuristics.

### Pilot and residual scale

Fit the two-component Eq. (7) pilot from V4, using the same strengths and scalar absolute contrasts. Set the ADMM residual tolerance to .002, with at most 2,000 updates. Normalize each marginal gradient Xₜᵀyₜ to a unit vector dₜ, mapping a zero vector to zero. Compute

$$
a=m\left\|\frac1m\sum_t d_t\right\|_2^2,\qquad
\rho=0.1/\sqrt{\operatorname{clip}(a,1,16)}.
$$

Aligned marginal gradients reduce the pilot ADMM penalty. This changes the numerical schedule and the approximate pilot coefficients. It leaves the pilot objective unchanged.

Use V4's pilot background scores bᵢₜ in [0,1]. For tasks initially flagged as diffuse, use the minimum background score across unflagged tasks for each feature. With Dₜ diagonal with entries 10⁻⁵ + 1 − bᵢₜ, define

$$
R_t=0.1(X_tD_tX_t^\top+0.1I)^{-1},\qquad
s_t=\frac{\|R_ty_t\|_2}{\|R_t\|_F},\qquad
u_t=10D_tX_t^\top R_ty_t.
$$

The normalization follows from the expected squared residual of independent white noise for a fixed operator. Here the pilot uses the same data and some signal may remain in the residual. This estimate has no unbiasedness or confidence guarantee. It requires O(mn²) storage and is intended for small n. Confirm a diffuse flag only when sₜ exceeds three times the median over all tasks. Estimate σ by the median sₜ on the remaining ordinary tasks.

### Graph and feature evidence

Complete linkage uses unit-normalized pilot columns with diameter .2 + min(.1, σ / r), where r is the median RMS response over ordinary tasks. Diffuse tasks and empty pilot columns start as singletons. With the default `refine=False`, these are the proposed groups. The optional refinement makes two changes.

1. For each nonsingleton cluster with at least 2p total observations, fit one pooled ridge center using its own data and diagonal loading .1 on the summed Gram. Evaluate each such center on each isolated ordinary task. Assign the task only if exactly one center has RMSE below both 2σ and one quarter of the isolated task's RMS response. Compute all candidates before any assignment.
2. For sufficiently large groups, recompute their pooled ridge center after assignment and use its normalized direction for feature evidence. Smaller groups still use the mean of normalized uₜ.

Apply the [V4 evidence formulas](V4_SYNTHETIC.md) to the column-normalized uₜ and updated groups, with the optional center change above. This produces new background scores Bᵢₜ = 1/(1+eᵢₜ¹²). No feature is removed before fitting. Write α = .1 by default and set

$$
L=\max\left(\alpha,\frac{\sigma}{n}\sqrt{2\log(2pm/.05)}\max_{t,i}\|X_{t,:,i}\|_2\right).
$$

This scale mimics a Gaussian maximum noise correlation bound. The .05 constant is a heuristic because σ and weights are learned. The ablation sets L = α. The ordinary entry threshold is 10⁻⁶ α + L Bᵢₜ, while diffuse columns have threshold 10⁻⁶ α. To avoid excessive row shrinkage when diffuse tasks use a feature, define hᵢ as p times the sum of squared normalized pilot entries on diffuse tasks. The row weight is α(10⁻⁴ + .3 minₜ Bᵢₜ/(1+hᵢ)).

### Final solve

Use the [same weighted GenGL objective and solver as V4](../ssmtl/adaptive.py). Keep the complete quadratic contrast 10⁻⁵ and diffuse diagonal ridge .04/(4−3Bᵢₜ). Use a finite graph fusion strength max(.1, 2.5σ√(p/n)/k) for k the smallest nonsingleton group size, or .1 if all are singletons. The contribution of the graph is zero when it has no edges. A user-supplied fusion strength overrides this rule.

The solver checks dual feasibility of the proposed equal columns. It falls back to unconstrained primal-dual optimization when needed. All primary prediction and recovery scores are computed on this final fit, with tolerance 10⁻⁶ and at most 3,000 iterations per phase. No post-fit threshold, support refit or matrix ordering enters the fit.

## Reproduction

Run in the repository root. Both stress levels reuse the same random task permutation and independent extra noise draw scaled to the requested **training** SD. Original order is restored for scoring. Simulation SD is unavailable to every fit. A reduced run can use the same `--seeds` on its training and summary commands.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.v5_synthetic --out rerun
python -m experiments.v5_synthetic_summary --out rerun
python -m experiments.v5_synthetic --refine --out rerun
python -m experiments.v5_synthetic_summary --refine --out rerun
python -m unittest tests.test_v5_synthetic -v
```

```python
from experiments.synthetic import generate
from ssmtl.robust import fit_robust

x, y, *_ = generate('MeTaG', 8201)
model, penalty, log = fit_robust(x, y, refine=True)
print(model.converged_, log['sigma'], log['added'], log['dual_peak'])
```
