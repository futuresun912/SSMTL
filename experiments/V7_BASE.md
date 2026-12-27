# V7 matched studies outside COVER

[Replay code](v7_base.py) fixes every preset before evaluation. All six datasets use seeds 11101–11120. The [main summary](../results/v7_base_summary.csv) gives means and sample standard deviations on 11101–11110, 11111–11120 and all 20. The [paired summary](../results/v7_base_ablation.csv) compares four shallow ablations against their matching full fits on the first five draws. These smaller experiments use the first five seeds for every dataset to limit computation. All draws use the same public pools as earlier rounds, so cases can recur across draws. The original MAT indices were unavailable.

| Dataset | Training / validation / test | Frozen settings |
|---|---:|---|
| [RF1](../results/v7_base_rf1.jsonl) | 600 / 200 / 200 | V5 ridge gains at level 2 |
| [SARCOS](../results/v7_base_sarcos.jsonl) | 600 / 200 / 200 | V5 centered dynamics, ridge gains at level 2 |
| [Isolet](../results/v7_base_isolet.jsonl) | 600 / 200 / 200 | V5 kernel PCA, ridge gains at level 6 |
| [Parkinsons](../results/v7_base_parkinsons.jsonl) | 3,508 / 1,176 / 1,191 | V6 local sparse, 128 Nyström coordinates |
| [MNIST](../results/v7_base_mnist.jsonl) | 600 / 200 / 200 | V5 training PCA and translation orbit |
| [SSD](../results/v7_base_ssd.jsonl) | 1,200 / 400 / 400 | V5 training standardization |

RF1 and SARCOS share design rows across outputs. Isolet partitions speakers into five tasks. Parkinsons measures interpolation within each patient. The [V5 feature maps](V5_SHALLOW.md) and [V6 voice map](V6_VOICE.md) are estimated on training alone with presets chosen from the archived development CSVs. Regression metrics average across tasks. MAE uses training response SD units. Both classifiers retain the first checkpoint with the highest validation macro AUC plus binary ACC, using [direct gradients](../ssmtl/gengl_torch.py). The logs keep multiclass top-1 and one-vs-rest ACC separate. No final fit includes validation rows.

## Matched matrix controls

All fits use two components and φ = 2. One training representation is shared by every arm on a given split. Each partial arm removes two GenGL terms, with the retained strengths fixed at their full-model values. These comparisons measure the effect of removing terms at one preset. Separately tuned partial methods could behave differently.

| Arm | Task vector | Squared task entry | Feature row | Feature entry |
|---|:---:|:---:|:---:|:---:|
| full | ✓ | ✓ | ✓ | ✓ |
| feature | | | ✓ | ✓ |
| task | ✓ | ✓ | | |
| vector | ✓ | | ✓ | |
| element | | ✓ | | ✓ |

The paired table subtracts full nMSE from partial nMSE. Positive deltas favor the full model. Differences within 0.00001 count as ties. Count exact zeros on the sum of fitted component matrices, with no threshold or support projection. Except for RF1 these coordinates describe transformed features. Exact zeros measure sparsity, while ground-truth support recovery requires a separate experiment with known coefficients.

## Results

These full-model means include all 20 draws. RF1 varies substantially across draws, with nMSE reaching 0.58172 on seed 11107. The nMSE sample SD is 0.12069.

| Dataset | nMSE | MAE | EV | Zero rows | Zero entries |
|---|---:|---:|---:|---:|---:|
| RF1 | .13598 | .17005 | .86704 | 63.13% | 68.43% |
| SARCOS | .04251 | .14493 | .95780 | 15.19% | 20.73% |
| Isolet | .30059 | .40176 | .70954 | 44.69% | 44.72% |
| Parkinsons | .88225 | .75775 | .15888 | 62.03% | 71.88% |

| Dataset | Binary ACC | Macro AUC | Top-1 | Zero neurons | Zero weights |
|---|---:|---:|---:|---:|---:|
| MNIST | .99033 | .99786 | .95125 | 31.62% | 33.89% |
| SSD | .97851 | .99094 | .87975 | 35.89% | 37.88% |

For a matched comparison, the next table restricts **every arm** to seeds 11101–11105. Lower mean nMSE is better.

| Dataset | Full | Feature | Task | Vector | Element |
|---|---:|---:|---:|---:|---:|
| RF1 | .095953 | .095131 | .094123 | .093721 | **.092328** |
| SARCOS | .042934 | **.042067** | .042923 | .042144 | .042332 |
| Isolet | .314221 | .487360 | **.305118** | .312551 | .310343 |
| Parkinsons | **.897320** | .921252 | .936866 | .985875 | .899867 |

The full model had the lowest mean nMSE on Parkinsons. It won all five comparisons there against each of the feature, task and vector controls and three of five against the element control. On Isolet it beat the feature control by .17314 on average, winning all five comparisons. All four controls had lower mean nMSE on both RF1 and SARCOS. These results limit claims of consistent predictive gains from combining penalties.

The full model produced more exact zero rows on average than the vector, task or element controls on all four datasets. The task-only fits returned no exact zero rows. The feature-only control produced the most zero rows on each dataset. This distinction matters for Isolet, where the sparsest fit had the highest mean nMSE.

## Computation

Use the same full-model optimizers as in V5 and V6. The Parkinsons hybrid solver uses radius .06, proximal-mapping tolerance 10⁻⁶ and up to 20,000 iterations. The other three datasets use ADMM with tolerance 2 × 10⁻⁵ and up to 30,000 iterations for models with feature penalties.

For the task-only ADMM ablation, initialize each component with the same pooled least-squares vector divided by the component count. A common shift cancels in all task contrasts. When centered task designs coincide, the average squared loss splits into a mean-task term and a term for the deviations from that mean. Least squares on the average response solves the former immediately. For unequal designs we solve the stacked least-squares problem as an initial guess. All coefficients remain free in ADMM, which checks its usual residual and allows up to 200,000 iterations. Approximate solutions can differ from cold starts, particularly for nearly singular designs.

RF1 and SARCOS retain only one copy of each identical predictor matrix for the paired comparisons. Within one control block, the same centered problem can reuse a factorization for matching ADMM penalties. Per-arm fit times depend on that reuse and on shared-host load. They do not estimate independent training costs.

## Reproduce

Run from the project root with the archived development records present. The summary command needs only the committed results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data rf1 sarcos isolet parkinsons mnist ssd
python -m experiments.v7_base --data-dir data --out rerun
python -m experiments.v7_base --summary --out results
python -m unittest tests.test_v7_base -v
```
