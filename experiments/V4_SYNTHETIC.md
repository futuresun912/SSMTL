# Adaptive matrix GenGL on the three synthetic designs

## What is recovered?

The [adaptive estimator](../ssmtl/adaptive.py) recovered the full entry mask in all 30 new problems generated at the paper's nominal noise level. The V3 direct solver recovered 7/30. The improvement uses a new adaptive penalty learned from an SSMTLm pilot. These results do not establish exact recovery by the original four terms at fixed weights. The publication gives qualitative recovery figures, without quantitative support thresholds.

All methods used the same generated training samples for each seed, 6101–6110. Test nMSE averages taskwise MSE divided by target variance on 256 fresh examples per task. Values below are means over ten seeds. The SD column uses the sample standard deviation. The model for all structure metrics is also the model used for prediction.

| Design | V3 direct nMSE | V3 scaled | Pilot | Adaptive | Adaptive SD | Exact entries, direct → adaptive | Adaptive zero fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| GL | .003334 | .001790 | .001018 | .000528 | .000104 | 7/10 → 10/10 | 87.50% |
| MeTaG | .033177 | .030478 | .003868 | .000103 | .0000024 | 0/10 → 10/10 | 80.95% |
| rMTFL | .436617 | .314589 | .350959 | .231418 | .009632 | 0/10 → 10/10 | 60.00% |

- The adaptive predictor improved fresh nMSE over each of the direct, scaled and pilot models in 30/30 paired comparisons. Direct and scaled use the [V3 settings](V3_SYNTHETIC.md) unchanged. The pilot uses different strengths and a different scalar contrast from direct. The adaptive versus pilot comparison isolates the second stage.
- Exact active rows improved from 8/30 for direct to 30/30. Row AP averaged 1 in all three settings for the adaptive predictor. Exact support is evaluated with literal nonzero comparisons. Only the **scoring** of ordinary rMTFL row and entry precision, recall and exact row sets excludes the dense tasks. Exact entry masks and overall weight sparsity count all tasks.
- On MeTaG, removing the learned graph fusion term preserved exact masks but reduced the F1 for exactly equal task columns from 1 to 0 and increased mean nMSE from .000103 to .000168. All ten paired prediction errors rose. The distance-based group diagnostic was already perfect for the pilot, even though the pilot had no exactly equal columns. There were no fusion edges on GL or rMTFL.
- On rMTFL, disabling diffuse-task handling reduced exact entry recovery from 10/10 to 0/10 and increased mean nMSE from .231418 to .712891. This ablation changes both the common row evidence and the penalties for the suspected diffuse columns. GL and MeTaG results were unchanged. With the full estimator, mean nMSE was .000327 on ordinary tasks and .693600 on dense tasks. The overall relative coefficient error remained .6862. Each dense task has only 50 observations for 200 features. Exact support alone reveals little about the magnitudes on those columns.

Average single-thread wall times in seconds for direct / scaled / adaptive were .050 / .086 / .037 on GL, .211 / .452 / .708 on MeTaG, and .645 / 1.796 / .890 on rMTFL. These include the relevant pilot time even when reused for controls. The adaptive solution costs more than direct for the two larger problems. Timing varies with load and the stopping diagnostics differ.

## Method and assumptions

The estimator receives only X and y. It assumes centered, comparably scaled designs and responses with task-major arrays and a common observation count. The same code and strengths apply to all three settings. No generator ID, target support size, known groups, dense task indices or generating coefficients enter fitting. Development used pilot statistics, residuals and fitted sparsity on separate simulation seeds 7301–7314. The constants below reflect development on these simulation families. There was no reselection on the confirmation seeds.

1. Fit two additive SSMTLm components with γ₁ = .001, γ₂ = .01, φ = 2, ADMM ρ = .1 and the scalar absolute contrast from Eq. (7). The pilot only needs a rough structure estimate. Its residual tolerance is .0005 with at most 2,000 updates.
2. Normalize the summed coefficient columns to unit length. Complete linkage on Euclidean distances proposes task cliques at diameter .2. Zero pilot columns are left as singletons. A clique proposes edges for a *finite* penalty. No prescribed number of cliques is used.
3. Estimate common row evidence from the root mean square across ordinary normalized columns, scaled by √p. For an underdetermined design, first identify singleton tasks with substantial off-pattern energy. Check these and all other singletons by fitting a ridge model with continuous row variances based on the nonsuspect tasks. A relative training residual above .15 indicates a diffuse task. The procedure assumes a minority of diffuse tasks and disables this correction when at least half are flagged. The [code](../ssmtl/adaptive.py) specifies the continuous scale maps and ridge residual calculation.
4. Divide common row evidence by .7 times one plus the diffuse fraction. Within each proposed clique of size greater than one, replace this evidence by the absolute mean normalized coefficient multiplied by √p/.45. For evidence e, define b = 1/(1+e¹²). Positive row and entry penalties decrease with evidence. Diffuse tasks receive a small positive entry penalty and an additional diagonal ridge with lower curvature on shared features. The steep continuous map favors strongly separated signals. It is sensitive to misspecification.

Write W for the second-stage coefficient matrix with columns wₜ. The final optimization has one component and fixed weights conditional on the pilot.

$$
\min_W \sum_t \frac{\|X_t w_t-y_t\|_2^2}{2n}
+\sum_i a_i\|W_{i,:}\|_2 +\sum_{it} b'_{it}|W_{it}|
+\lambda \sum_{(j,k)\in E}\|w_j-w_k\|_2
+\delta\sum_{j<k}\|w_j-w_k\|_2^2
+\frac{1}{2}\sum_{it}R_{it}W_{it}^2.
$$

Here aᵢ = .1(10⁻⁴ + .3 minₜ bᵢₜ), b′ᵢₜ = .1(10⁻⁶ + bᵢₜ) for ordinary tasks and 10⁻⁷ for diffuse tasks. Rᵢₜ = .04/(4 − 3bᵢₜ) for diffuse tasks and zero otherwise. E contains within-clique task pairs, λ = .1 and δ = 10⁻⁵. The quadratic pair sum is the squared scalar contrast summed over features in Table 1. Unlike the [V2 estimator](V2_SYNTHETIC.md), there is no support mask, coefficient pruning, restricted least squares or post-solve debiasing.

### Checking whether finite fusion suffices

First solve a candidate consensus problem by accelerated proximal gradient with adaptive restart. At equal columns, the gradient of the smooth loss, ridge and quadratic contrast is averaged within each clique. Entry soft-thresholding followed by row shrinkage preserves equality because the entry weights coincide within each clique.

For a clique of size K, let gⱼ be the original smooth gradient for column j. The edge subgradient (gₖ − gⱼ)/K summed with the appropriate signs at node j equals the clique mean gradient minus gⱼ. Thus, if every edge subgradient has norm at most λ, the resulting proximal fixed-point condition also holds for the unconstrained graph objective up to the solver tolerance. If this sufficient test fails, the solver releases equality and uses primal-dual updates with projection onto each edge's Euclidean ball. A [two-task test](../tests/test_v4_synthetic.py) checks that a weak edge can leave columns distinct.

The second stage uses a tolerance of 10⁻⁶ on the maximum step-normalized fixed-point residual and a cap of 3,000 updates per phase. All 180 reported model records reached their stopping criteria. Shared pilots are reused. The ten adaptive MeTaG fits had maximum edge subgradient norms of .02647–.03031, below the .1 bound. None needed the fallback. The residual measures numerical stationarity, without promising recovery or statistical consistency.

## Out-of-distribution check

A separate [stress block](../results/v4_synthetic_stress.csv) uses seeds 6401–6403, a random permutation of the task order and independent extra noise raising **training** noise SD from .1 to .3. Predictions still target fresh examples at nominal noise. The original order is restored only for scoring. Hyperparameters stay fixed. Mean fresh nMSE improved in all nine problems, from .005105 to .001414 for GL, .029895 to .000133 for MeTaG, and .408981 to .228536 for rMTFL. Exact mask recovery fell to 1/3, 3/3 and 0/3 respectively. The direct model had 0/9 exact masks. The nominal 30/30 therefore does not extend to arbitrary noise levels.

## Reproduction

Run from the repository root. The main [per-seed table](../results/v4_synthetic.csv) and [summary](../results/v4_synthetic_summary.csv) cover six predictors on each problem. Blank entries are inapplicable. Identical pilot fits contribute to multiple controls.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.v4_synthetic --out rerun
python -m experiments.v4_synthetic --stress --out rerun
python -m unittest tests.test_v4_synthetic -v
```

```python
from experiments.synthetic import generate
from ssmtl.adaptive import fit_adaptive

x, y, *_ = generate("MeTaG", 6101)
model, penalty, log = fit_adaptive(x, y)
print(model.coef_.shape, model.converged_, log["dual_peak"])
```
