# Patient-specific acoustic metrics for SSMTLm

The [V6 experiment](v6_voice.py) uses the same 16 voice measurements, 42 tasks, and 60/20/20 within-patient interpolation design as [V5](V5_SHALLOW.md). Each task models total UPDRS. The three partitions contain 3,508, 1,176 and 1,191 rows after rounding per patient. No evaluation row enters training. The original MAT indices remain unavailable. These resampled draws can overlap across seeds and do not evaluate transfer to new patients.

## Training-only estimation

The nine acoustic contrasts retain the V5 definition, training standardization and clipping to ±4. Use the normalized V5 gain vector as a common diagonal metric. Add nine alternatives by multiplying one of the nine gains by four before normalizing. For each patient, use that patient's training data to measure the relative evidence for the ten metrics.

For a metric with scaled rows $z_i$, let $K_{ij}=0.4 z_i^T z_j+0.6\exp(-\|z_i-z_j\|_2^2)$ and $C=K+0.012 nI$. Integrate a free intercept and profile out the variance in a Gaussian working model. With $a=C^{-1}\mathbf 1$ and $H=C^{-1}-aa^T/(\mathbf 1^T a)$, the score, up to a common additive constant, is

$$
s=-\tfrac12[\log |C|+\log(\mathbf 1^T a)+(n-1)\log(y^T H y)].
$$

Two right-hand sides of a Cholesky solve suffice. Average the squared candidate gains with weights $\mathrm{softmax}(s/2)$. Shrink this diagonal metric toward the common squared gains, take square roots and normalize the patient's mean squared training row norm to one. V6 uses 8 shuffled training landmarks per patient, versus 12 in V5. Retain 128 shared Nyström coordinates. For the common metric alone, estimate the mean square of $(Hy)_i/H_{ii}$, the leave-one-out residual with the design and diagonal loading held fixed. Use this error in the [V5 reliability multiplier](v5_shallow.py) with slope 1.6.

The same hybrid optimizer fits both versions using the four GenGL terms, two components and φ = 2. All zeros are computed on the exact sum of the two component coefficient matrices. These are kernel coordinates. A zero row cannot identify a redundant original recording channel.

## Selection

Exploratory development on seeds 9301–9318 varied log contrasts, gains, bandwidths, patient-specific metric weights, spectral shrinkage and regularization. The [recorded sweep](../results/v6_voice_dev.csv) on 9321–9328 used validation nMSE only for prediction. Retain V6 settings within 0.25% of the best V6 mean validation nMSE and choose the largest fraction of exact zero rows. The V5 replay is a fixed reference. The same choice would result if V5 were eligible.

| Configuration | Local metric weight | γ₁ | γ₂ | Validation nMSE | Zero rows |
|---|---:|---:|---:|---:|---:|
| V5 replay | — | .00007 | .0030 | .89091 | 42.77% |
| Local | .55 | .00007 | .0035 | .89109 | 47.95% |
| Local sparse, chosen | .55 | .00006 | .0045 | .89180 | 60.55% |
| Local strong | .85 | .00007 | .0035 | .89247 | 47.66% |
| Shared | 0 | .00007 | .0035 | .89102 | 50.39% |

The shared and local settings at matching strengths are close. These measurements do not isolate a predictive gain from the likelihood calculation. The selected configuration also changes regularization strength and landmark count.

## Paired results

The [individual fits](../results/v6_voice.csv) use frozen settings. The [summary](../results/v6_voice_summary.csv) reports sample standard deviations, paired differences and timing. MAE uses the training SD for each patient's response.

| Seeds | Version | nMSE ± SD | MAE | EV | Active rows | Zero rows | Zero entries |
|---|---|---:|---:|---:|---:|---:|---:|
| 9001–9010 | V5 | 0.87549 ± 0.02138 | 0.75307 | 0.16987 | 74.20 | 42.03% | 57.14% |
| 9001–9010 | V6 | 0.87730 ± 0.02189 | 0.75400 | 0.16798 | 47.60 | 62.81% | 72.22% |
| 9011–9020 | V5 | 0.88525 ± 0.01634 | 0.75876 | 0.16184 | 75.80 | 40.78% | 56.16% |
| 9011–9020 | V6 | 0.88929 ± 0.01936 | 0.76059 | 0.15839 | 48.70 | 61.95% | 71.66% |
| Both | V5 | 0.88037 ± 0.01919 | 0.75591 | 0.16586 | 75.00 | 41.41% | 56.65% |
| Both | V6 | 0.88330 ± 0.02104 | 0.75729 | 0.16318 | 48.15 | 62.38% | 71.94% |

V6 wins 3/20 paired nMSE comparisons. The paper's targets are .8958 nMSE, .7795 MAE and .0981 EV. All 40 paired fits meet the optimizer tolerance. Over 20 draws the median V5/V6 process CPU ratio is 0.93× and the median wall-time ratio is 0.95×. Each measurement includes preparing features and fitting, excluding splitting, scoring and the validation sweep. Both methods use a single numerical thread on a shared machine, alternating fit order. A ratio below one indicates increased cost in V6.

Both V6 cohorts reach all three mean reference values at the original training fraction. The paired V5 model achieves lower mean nMSE by .00292. V6 uses 35.8% fewer active coordinates on average while increasing total fit cost slightly. The improvement is in representation sparsity. Changing this subset of kernel coordinates does not proportionally reduce kernel evaluation cost or guarantee a deployment speedup.

## Reproduction

Run from the repository root. The summary and tests use only archived scores.

```bash
python -m experiments.fetch_large --data-dir data parkinsons
python -m experiments.v6_voice --data-dir data --out rerun
python -m experiments.v6_voice --summary --out results
python -m unittest tests.test_v6_voice -v
```
