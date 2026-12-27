# COVER structure with a per-minibatch proximal update

The structural study tests which properties arise during training. It uses the four terms in Table 1 and the strengths used for Figures 4 and 5. The predictive study uses a different pipeline. For each model in this report every diagnostic and prediction comes from the same final checkpoint.

## Update rule

The [optimizer](../ssmtl/proximal.py) takes an ordinary Adam step on the mean binary cross entropy and both task difference terms. The [analytic gradients](../ssmtl/gengl_torch.py) use zero as the subgradient at vanishing differences. Biases follow this Adam step alone. Immediately after **each minibatch**, apply the two feature terms together to every proposed incoming vector x under Adam's diagonal metric H. The [V3 structure study](V3_STRUCTURE.md) applied them only at epoch boundaries.

For layer ℓ let s = φ^ℓ, λ = γ₂ / s and τ = γ₂ s. The diagonal entries of H are (√v̂ + ε) / learning rate, where v̂ is Adam's bias-corrected second moment estimate. The row subproblem minimizes

$$
\frac12\sum_i H_i(u_i-x_i)^2+\lambda\lVert u\rVert_1+\tau\lVert u\rVert_2.
$$

Write a = soft(Hx, λ), with multiplication componentwise. For τ = 0 use a/H directly. For τ > 0, the subgradient condition at the origin gives an exact zero row if and only if ‖a‖₂ ≤ τ. Otherwise r = ‖u‖₂ solves

$$
t(r)=\sum_i \left(\frac{a_i}{H_i r+\tau}\right)^2=1,
\qquad u_i=\frac{r a_i}{H_i r+\tau}.
$$

Newton updates use the increasing concave function t(r)⁻¹ᐟ² − 1. Its concavity follows from Cauchy–Schwarz applied to the first two derivatives. The initial radius (‖a‖₂ − τ) / max H is a lower bound. The stopping condition requires |t(r) − 1| ≤ 16 times machine epsilon on all active rows. A failure after 20 checks raises an error. There is no reporting cutoff, mask, order constraint, permanent neuron deletion or refit. A zero row can become active again. This solves an individual feature subproblem up to numerical tolerance. The full neural training problem is nonconvex.

To use with a [SoftSharingMLP](../ssmtl/deep.py), train on the same mini-batch of examples across tasks.

```python
import torch.nn.functional as F
from ssmtl.deep import Penalty, SoftSharingMLP
from ssmtl.proximal import ProximalAdam

model = SoftSharingMLP(54, 7)
optimizer = ProximalAdam(model, Penalty(1e-6, 1e-5, 2.))
for x, binary_targets in loader:
    optimizer.zero_grad(set_to_none=True)
    bce = F.binary_cross_entropy_with_logits(model(x), binary_targets.float())
    (bce + optimizer.task_penalty()).backward()
    optimizer.step()
```

Do not also add the full penalty to the loss. That would count the two feature terms twice.

## What the two schedules guarantee in a matched proximal step

Fix the same incoming proposal x and diagonal H of width d. Let a(s) denote soft(Hx, γ₂/s). For 0 < s < t, each magnitude in a(t) is at least as large as in a(s), and

$$
\lVert a(t)\rVert_2-\lVert a(s)\rVert_2 \leq
\sqrt{d}\,\gamma_2(1/s-1/t).
$$

Consequently, if st ≥ √d then any row set to zero at s must also be zero at t. In rows surviving both steps, the nonzero coordinates at s form a subset of those at t. The paper's 2 → 4 → 8 schedule satisfies this sufficient condition for every COVER hidden input width (54, 50 and 50). These are properties of a **fixed proposal and metric**. The learned weights, gradients and dimensions vary across real layers.

Both directions can coexist. A [unit test](../tests/test_v4_structure.py) holds a three-row, eight-column proposal fixed and obtains 0, 1 and 2 zero rows, while total nonzero counts grow from 3 to 4 to 8. This algebraic example is not an empirical replication. The total weight trend is not guaranteed. For example, H = 1, γ₂ = 1 and a scalar proposal of 3 gives a nonzero at scale 2 and zero at scale 4.

## Design and development

- Public COVER data, stratified draws of 2,000, with 1,200 training, 400 validation and 400 test rows. The original MAT splits were unavailable. The five confirmation seeds are 6101–6105. Separate draws can share examples. Measurements are descriptive.
- Standardize the first ten continuous inputs using training statistics and clip them at ±5. Keep the 44 one-hot indicators at 0/1. This avoids amplifying low-prevalence indicators. Their low variance and occasional absence from training can contribute to first-layer sparsity.
- Initialize the seven MLPs with identical hidden weights and biases by copying the first task's initialization. The output heads are independent. All parameters can diverge immediately. Identical initialization removes an arbitrary permutation of hidden indices but also makes all valid initial hidden correlations equal to one. Treat absolute correlations in this context.
- Train for 200 epochs, minibatches of 128, learning rate .001, γ₁ = 10⁻⁶, γ₂ = 10⁻⁵ and φ = 2. Include all four weight tensors in the loss and proximal update. The three hidden layers have widths 50/50/25 and LeakyReLU activation. Compare the full model to feature-only (γ₁ = 0), task-only (γ₂ = 0) and the full model with exponents starting at 0 as in the demo. The primary setting and both ablations start at 1. All four use the same initialization and batch order on each split.
- Development looked only at training behavior. On seed 7201 we screened independent and identical initializations with all inputs standardized, then identical initialization with native indicators and three bias choices (default, hidden +.1, or hidden zero with empirical prior log-odds heads). Both exponent conventions were considered. These pilots used three Newton updates from zero without a convergence test. A follow-up used converged updates, native indicators, hidden bias +.05 and the primary exponents on training seeds 7201–7203. Training fit deteriorated with prior heads and positive fixed biases sometimes reversed adjacent sparsity changes. We retained ordinary random biases, common initial hidden coordinates and native indicators. The training design was informed by these diagnostics. No validation or test metric selected any of these settings or checkpoints.
- Each [record](../results/v4_structure.jsonl) includes final scores, exact zero fractions, correlation counts and the within-row and between-row decomposition from [V3](V3_STRUCTURE.md). Constant vectors have undefined Pearson coefficients and are excluded. Unit correlations average all valid aligned rows and task pairs. Figure 5 illustrates one selected neuron whose identity is unknown.

## Confirmation results

Means over the five splits, in order from the first to the third hidden layer. Weight fractions include every entry in zero rows. Unpenalized biases may still yield a constant output for such a row.

| Model | Zero rows, % ↑ | Zero weights, % ↓ | Network r ↑ | Neuron r ↓ |
|---|---|---|---|---|
| Full | 3.09 / 39.20 / 46.06 | 55.95 / 43.96 / 52.99 | 0.2761 / 0.2270 / 0.1304 | 0.3272 / 0.3019 / 0.2552 |
| Feature only | 3.94 / 36.00 / 44.00 | 57.40 / 42.69 / 55.78 | 0.2506 / 0.0787 / 0.0422 | 0.2989 / 0.1119 / 0.0961 |
| Task only | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.7808 / 0.6989 / 0.7490 | 0.7846 / 0.7599 / 0.7810 |
| Full, origin 0 | 5.49 / 32.06 / 38.74 | 62.13 / 48.40 / 52.23 | 0.2572 / 0.1465 / 0.0956 | 0.3196 / 0.2390 / 0.1944 |

The next table counts strict agreement with both adjacent transitions on a split. Ties fail strict comparisons. Each column has denominator five.

| Model | Zero rows ↑ | Zero weights ↓ | Both sparsities | Network r ↑ | Neuron r ↓ | All four |
|---|---:|---:|---:|---:|---:|---:|
| Full | 4 | 0 | 0 | 0 | 4 | 0 |
| Feature only | 5 | 0 | 0 | 0 | 3 | 0 |
| Task only | 0 | 0 | 0 | 0 | 0 | 0 |
| Full, origin 0 | 5 | 1 | 1 | 0 | 5 | 0 |

ACC and AUC use macro one-vs-rest scores on raw logits. Top-1 is multiclass accuracy. Times are mean CPU-host wall seconds per fit and exclude evaluation and preprocessing.

| Model | ACC | AUC | Top-1 | Time, s | Zero weights in nonempty rows, % |
|---|---:|---:|---:|---:|---|
| Full | 0.91286 | 0.90825 | 0.69350 | 15.84 | 54.56 / 7.87 / 12.86 |
| Feature only | 0.91107 | 0.90811 | 0.69300 | 10.66 | 55.66 / 10.50 / 21.05 |
| Task only | 0.91171 | 0.90730 | 0.69900 | 10.65 | 0.00 / 0.00 / 0.00 |
| Full, origin 0 | 0.91186 | 0.90852 | 0.69900 | 17.29 | 59.95 / 24.10 / 22.04 |

See [means and sample standard deviations](../results/v4_structure_summary.csv). To isolate weight shrinkage from row removal, each split also reports the fraction of entries that are exactly zero among nonempty rows only. For row fraction p and conditional fraction q, the overall zero weight fraction is p + (1 − p)q. This check preserves the original overall definition.

## Interpretation

**Task coupling and selection.** Compare the full model against feature-only on the same seed and hidden layer. Sum pairwise task differences and divide by the sum of the two corresponding task norms over all pairs. For a network use the layer Frobenius norm. For neurons use the sum of the incoming Euclidean norms. These ratios cancel a common weight scaling. In 15/15 matched layer comparisons the network ratio is lower for full, and in 15/15 the neuron ratio is also lower. The full model also has smaller raw neuron-norm and absolute-weight sums than task-only on all 15 comparisons each. Layer outcomes share five fitted models per arm and are dependent. These ablations switch two terms together.

| Mean relative difference | Full | Feature only |
|---|---|---|
| Network | .6196 / .6182 / .6808 | .6278 / .6723 / .7067 |
| Neuron | .6414 / .7295 / .7677 | .6542 / .7899 / .8051 |

**Depth.** The primary setting supports increasing row sparsity and decreasing mean neuron correlation. It fails both remaining directions. Network correlations fall, consistent with declining commonality in §4.4 and opposite the increase discussed for Figure 5. The rise in third-layer weight sparsity survives removing empty rows from the count. In the origin-0 sensitivity run the fraction among nonempty rows does decrease on average. Overall weight sparsity still rises at the final transition there. The pilot observation of three trends at once did not carry over to the confirmation averages. A response to each pair of regularizers can coexist with these failures.

**Generalization.** Full slightly improves mean ACC and AUC over both paired ablations. The AUC gains relative to feature-only and task-only are .00014 and .00095, smaller than their paired sample standard deviations of .00168 and .00292. Top-1 is lower than task-only. These five draws cannot establish a general predictive advantage.

## Time and accuracy of a proximal update

The [benchmark](v4_structure_benchmark.py) tests the two row solvers on identical synthetic float32 proposals and diagonal metrics matching all four COVER shapes. With one CPU thread, ten alternating blocks of twelve updates gave median wall times of **3.875 ms for Newton and 8.827 ms for 28-step bisection**, a 2.28× ratio. The maximum absolute difference was 2.98 × 10⁻⁸ and both returned the same exact zero mask, including 104 zero rows. The [timing record](../results/v4_structure_benchmark.json) includes all blocks and process CPU times. The [tests](../tests/test_v4_structure.py) separately check a 72-step bisection reference, first-order conditions and three full Adam updates. These timings isolate the subproblem. The new trainer invokes the prox more frequently than the previous epoch-end implementation and may take longer overall.

## Reproduce

The commands below use [the standard data downloader](fetch_large.py). Use the project root as the working directory.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v4_structure --data-dir data --out rerun
python -m experiments.v4_structure_summary --out rerun
python -m experiments.v4_structure_benchmark --out rerun
python -m unittest tests.test_v4_structure -v
```

The archive test inspects the committed records. The summary command separately checks the complete seed and control set in the indicated output directory. The training script supports a reduced smoke test with `--seeds 6101`. The summary requires the full cohort.
