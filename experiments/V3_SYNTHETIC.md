# What the direct four-penalty fit recovers

Figure 2 and Section 6.1.2 describe qualitative recovery. The paper gives no quantitative thresholds for these synthetic datasets. This audit separates ranking, literal nonzeros, task grouping, and prediction on independent examples. The main estimator is a single solve of Table 1 on the original observations. It uses no coefficient cutoff, inferred mask, task pooling, or post-fit debiasing. The [V2 structural refit](V2_SYNTHETIC.md) remains a distinct extension.

## Direct results

Each cell averages 20 problems. The first ten seeds, 2023–2032, repeat the original reproduction. The second ten, 4101–4110, are new to this audit. The summary CSV also reports both blocks separately, with sample standard deviations. The [generator and prediction protocol](SYNTHETIC.md) are unchanged. The following metrics use the setting called `full`.

| Data | Row precision | Row recall | Entry precision | Entry recall | Exact row sets | Exact entry masks | Exact zeros, all tasks |
|---|---:|---:|---:|---:|---:|---:|---:|
| GL | 0.9955 | 1.0000 | 0.9954 | 0.9960 | 19/20 | 13/20 | 87.49% |
| MeTaG | 0.4786 | 1.0000 | 0.2472 | 0.9971 | 0/20 | 0/20 | 22.46% |
| rMTFL | 0.1161 | 1.0000 | 0.1339 | 0.9351 | 0/20 | 0/20 | 26.82% |

| Data | Row AP | Task AP | Coefficient correlation | Task-distance correlation | Energy outside support | Fresh nMSE |
|---|---:|---:|---:|---:|---:|---:|
| GL | 1.0000 | — | 0.9997 | 0.9991 | <0.0001% | 0.002877 |
| MeTaG | 0.9997 | 0.9854 | 0.9808 | 0.8851 | 0.658% | 0.035367 |
| rMTFL | 0.9988 | 1.0000 | 0.6334 | 0.9427 | 12.301% | 0.43226 |

![Magnitude and exact support of the first fresh fit](../results/v3_synthetic_recovery.png)

These observations support strong row rankings across all three settings and near-exact row recovery on GL. Many small false positives remain in MeTaG and rMTFL. On MeTaG the inferred same-group F1 is 0.834 using pair distances and 0.674 using Ward clustering. Literal equality of fitted columns gives F1 of zero. The rMTFL dense-task F1 is 1, despite substantial uncertainty in the coefficients of underdetermined tasks.

- Row and entry support use the exact nonzeros of the sum of the components. On rMTFL only ordinary tasks enter row precision, row recall, entry precision, entry recall, exact row sets and off-support energy. Complete entry masks, overall zero rates, correlations and predictions include the dense tasks. These identities enter only scoring.
- Correlations are Pearson correlations of flattened coefficient matrices and of all unordered pairwise Euclidean column distances, respectively. AP and recall at true cardinality follow the original reproduction. True cardinalities are used only in scoring.
- The task diagnostics split pair distances or per-column median absolute coefficients by exact one-dimensional two-means. Smaller distances predict same-group pairs, larger medians predict dense columns. Ward F1 uses a separate partition of unit-length fitted columns cut at linkage height 1. All diagnostics leave the fitted coefficients unchanged.

## Experimental controls

For m tasks with n observations and p features, take the simulation's nominal noise standard deviation of 0.1. The direct setting uses two components and the following row penalty reference. The multiplier 2 is a fixed conservative choice for support recovery. It is not a guarantee of false discovery control.

$$\phi=5,\quad\gamma_1=10^{-5},\quad\gamma_2=\frac{2(0.1)}{\phi\sqrt n}\left(\sqrt m+\sqrt{2\log p}\right).$$

The **interaction** setting uses a stronger task penalty with gamma1 0.001, gamma2 0.01 and phi 2. Both settings apply the same rule across scenarios. Development used separate simulations. The two settings are reported separately without selecting a winner from the diagnostic results. The loss sums half mean squared residuals across tasks, with zero intercept. ADMM stops at tolerance 0.00001 or after 2,000 iterations. The CSV records rho, residuals and convergence for every fit. Rho changes the solver steps and leaves the objective intact.

### Component count

At the direct setting every two-component fit has a zero second component. This is evidence against attributing those results to decomposition. In the interaction setting the mean shares of summed component Frobenius norms carried by the second component are 28.7%, 7.2% and 31.3% respectively. The following means are nMSE on 256 new observations per task.

| Data | Interaction h=1 | Interaction h=2 | Interaction h=3 | Direct h=2 |
|---|---:|---:|---:|---:|
| GL | 0.18908 | 0.09756 | 0.07815 | 0.002877 |
| MeTaG | 0.03106 | 0.02959 | 0.02850 | 0.035367 |
| rMTFL | 0.79603 | 0.76271 | 0.74779 | 0.43226 |

The two-component model improved nMSE over one component in all 60 paired problems, and three improved over two in all 60 under the interaction setting. At the direct setting, solver stopping differences can produce small nMSE differences across component counts even when all later components vanish. The choice of penalty strengths has a larger impact on GL and rMTFL, and improved prediction can accompany lower support precision.

### Penalty ablations

Within each regime, feature-only, task-only, vector-only and element-only controls use the same strengths for the retained terms. This tests removing penalties at fixed settings. It does not estimate each control's best achievable score.

| Setting | Data | Full | Feature | Task | Vector | Element |
|---|---|---:|---:|---:|---:|---:|
| Direct | GL | 0.002877 | 0.002766 | 0.46409 | 0.002325 | 0.10730 |
| Direct | MeTaG | 0.03537 | 0.03583 | 0.03580 | 0.03508 | 0.03048 |
| Direct | rMTFL | 0.43226 | 0.41599 | 0.95976 | 0.44742 | 0.62868 |
| Interaction | GL | 0.09756 | 0.000719 | 0.46575 | 0.000754 | 0.29882 |
| Interaction | MeTaG | 0.02959 | 0.03800 | 0.03576 | 0.02354 | 0.03084 |
| Interaction | rMTFL | 0.76271 | 0.37003 | 0.95907 | 0.55135 | 0.83671 |

The table reports fresh nMSE at h=2. Task-only models do poorly on GL and rMTFL. Under the interaction setting, vector-only beats the full model in 59 of 60 problems. Under the direct setting, vector-only recovers all entries in 19/20 GL runs. These controls limit claims about the necessity of four penalties.

### Alternative interpretations and extensions

The scalar task difference in Table 1 is squared. Applying the generic group norm of Eq. (7) to a scalar instead gives an absolute value. The `absolute` and `absolute2` controls replace only that term in the direct and interaction settings. On MeTaG, the interaction absolute variant achieves nMSE 0.003773 and distance-based pair F1 0.9990. Its exact equality F1 is zero. Across both settings, the absolute version reduces nMSE in 120/120 matched comparisons. The interaction absolute variant has mean nMSE 0.000930 on GL and 0.35410 on rMTFL. All are fixed-strength comparisons. Absolute and squared differences have different scales, so these data cannot establish superiority after independent tuning. Neither gives exact MeTaG or rMTFL entry masks in any run.

The separate `adaptive` control uses a direct pilot, then solves Table 1 on a positively rescaled design and transforms coefficients back. This changes the effective regularizer in the original coordinates. The scale combines median absolute evidence across unit pilot columns with average signed evidence in sufficiently large Ward groups. A larger background scale is allowed for a minority of unusually diffuse tasks. All multipliers are in [0.002, 1.5]. No multiplier forces a coefficient to zero. This extension obtains mean row precision 1.000, 1.000 and 0.637 and entry precision 1.000, 0.989 and 0.874 respectively. MeTaG row recall falls to 0.920. Exact entry masks remain rare outside GL. These results do not count toward the direct model.

## Reproduction

Run from the repository root.

```bash
python -m experiments.v3_synthetic --series paired --out rerun
python -m experiments.v3_synthetic --series fresh --out rerun
python -m experiments.v3_synthetic_extra --kind absolute --out rerun
python -m experiments.v3_synthetic_extra --kind adaptive --out rerun
python -m experiments.v3_synthetic_extra --kind ablation --out rerun
python -m experiments.v3_synthetic_summary --out rerun
python -m experiments.v3_synthetic_plot --plot rerun/v3_synthetic_recovery.png
python -m unittest tests.test_v3_synthetic
```

The plot is optional and needs Matplotlib. All 1,020 estimator runs and 60 replay checks converged. The `v3_synthetic_*.csv` files in the results directory include all per-seed diagnostics. The adaptive CSV also contains pilot replays. The summary builder checks those against the original fits, then excludes duplicates. Only the additional diagnostics measured in the extra runs have Ward F1. Empty fields mean inapplicable or unmeasured. The comparison CSV reports seed-paired differences and wins. Positive control-minus-target nMSE favors the target. Ties use relative tolerance 1e-6 and absolute tolerance 1e-8. For a quick smoke test, append `--repeats 1 --scenarios GL` to a direct command. The summary requires complete blocks.
