# V5 matrix models, sparsity and task fusion

V5 uses the same two-component, four-term GenGL objective as the [V4 matrix models](../V4.md). It changes how the training observations determine feature scales. All coordinates remain available to the optimization. Counts of zeros use exact comparisons on the sum of the two components. There is no post-fit threshold, support selection or sparse refit.

## Paired primary results

We reused the [public-data reconstruction and evaluation definitions](SHALLOW.md) with fresh 60/20/20 draws, seeds 8101–8110. The original MAT indices are unavailable. We report taskwise macro averages, MAE in training-response SD units and sample SD across the ten draws. These draws may share observations. The V4 column replays its fixed setting on each new split.

| Dataset | V5 nMSE ± SD | MAE | EV | V4 nMSE | V5 wins on nMSE | Zero rows V4 → V5 | V5 zero entries |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF1 | .09070 ± .01288 | .17169 | .90979 | .08906 | 1/10 | 34.06% → 63.75% | 68.77% |
| SARCOS | .04588 ± .00422 | .14892 | .95443 | .05163 | 10/10 | 6.99% → 14.51% | 20.03% |
| Isolet | .31211 ± .03948 | .41405 | .70689 | .30906 | 3/10 | 1.72% → 45.23% | 45.24% |
| Parkinsons | .90004 ± .03505 | .75997 | .14762 | .90632 | 9/10 | 56.64% → 42.34% | 56.96% |

The ten-draw means meet 11 of the 12 printed regression targets. The gap is Parkinsons nMSE against .8958. The weakest draw, .97049 on 8103, remains included. Compared with V4, SARCOS gains in accuracy and exact row sparsity, although its total entry sparsity drops from 21.54% to 20.03%. RF1 and Isolet trade small increases in nMSE for many more zero rows. Parkinsons improves on prediction and uses more coordinates. Only RF1 retains the original feature axes. A zero principal component or Nyström coordinate cannot identify an unused raw input.

The [paired summary](../results/v5_shallow_summary.csv) also compares the full model with four penalty ablations and one- and three-component versions. Keep each V5 representation and its regularization strengths fixed for these comparisons. The full model has the lowest mean nMSE among the four partial models and full on Parkinsons. It beats feature-only and task-only on all ten of those draws. On the other datasets at least one partial model beats full in mean nMSE. Two components have no universal predictive advantage. Differences within 0.00001 count as ties. Do not interpret these descriptive counts as tests of significance.

## How the presets were chosen

The [experiment](v5_shallow.py) separates exploratory work, validation and confirmation. Pilots with seeds 8301–8310 explored lag differences, angle centering, friction scales, kernel widths, ridge-based gains, acoustic contrasts, clipping, rank transforms and leave-one-out shrinkage. Different options used subsets of these pilots. The separate development paths on 8401–8406 contain only training diagnostics and validation scores. In each path choose the largest mean proportion of exactly zero rows among candidates within 3% of the minimum mean validation nMSE. For Parkinsons, where earlier work showed small predictive differences and high variability, the margin is .25%. Every path includes the previous V4 preset. We froze all settings before opening the 8101–8110 test block. Since repeated sampling uses the same public pools, model development and evaluation can involve the same individuals or rows across draws.

| Data | Map parameter | γ₁ | γ₂ | Development nMSE | Development path |
|---|---:|---:|---:|---:|---|
| RF1 | 2 | .00006 | .0012 | .09352 | [54 fits](../results/v5_shallow_rf1_dev.csv) |
| SARCOS | 2 | .00018 | .0004 | .04850 | [54 fits](../results/v5_shallow_sarcos_dev.csv) |
| Isolet | 6 | .3 | .0008 | .29760 | [42 fits](../results/v5_shallow_isolet_dev.csv) |
| Parkinsons | 1.6 | .00007 | .003 | .88628 | [54 fits](../results/v5_shallow_parkinsons_dev.csv) |

### Shared row scaling

RF1 keeps the V4 clipping and standardization. SARCOS centers each of the seven angles at its training mean before forming the same 133 dynamics features and standardizing. This preserves the polynomial span and changes the regularization geometry. For Isolet the [RBF kernel PCA map](transforms.py) still uses width .6 and all positive training modes above 10⁻⁹.

RF1 and SARCOS use one common design X and a matrix of responses Y. Isolet stacks the training observations and letter indices from the five source groups in their common kernel coordinates. Define G = XᵀX/n, B = (G + λI)⁻¹ and W = BXᵀY/n. The ridge strengths are .001 for RF1, .0001 for SARCOS and .08 for Isolet. Estimate the residual variance for output t on training rows. Divide each Wᵢₜ by its residual SD times the square root of (BGB)ᵢᵢ/n. Numerical floors on variance and diagonal terms are 10⁻¹⁰. This gives a heuristic relative magnitude, without a sampling-distribution assumption. Its root mean square over outputs gives qᵢ. The feature gain for level L is

$$
g_i=0.025+0.975\min(1,q_i/L)^4 .
$$

All folds use the same positive training-derived gains in that split. The ridge pilot never supplies a prediction directly. After scaling, the full fit uses the unmodified four-term solver. This supervised representation also changes the effective penalties in the original coordinates. The paired V4 comparison includes both representation and hyperparameter changes.

### Patient-specific reliability

For Parkinsons keep the 16 acoustic columns and [nine contrasts](v2_voice.py). Within each patient standardize using training statistics, clip at ±4 and multiply by (1.6, 1, 1, .6, 1.8, .7, .6, .4, .5). Normalize the mean squared training row norm to one. The first 12 shuffled training rows per patient provide the landmarks for the V4 smooth kernel. Retain 128 shared Nyström coordinates. There is no time, file position, age, sex, patient ID or motor UPDRS among the predictors. This is a within-patient interpolation experiment.

For each training task with mapped design Z, calculate A = (ZZᵀ + .008 n I)⁻¹, a = A1 and H = A − aaᵀ/(1ᵀa). The score e is the mean square of (Hy)ᵢ/Hᵢᵢ for that patient. These are the ridge leave-one-out residuals for a free intercept, fixed design and fixed diagonal loading. The score is internal to training. The map is held fixed during this diagnostic, so it does not give an independent assessment of the entire procedure. Multiply that patient's mapped rows by exp(L(.85 − e)) clipped to [.7, 1.65]. A less predictable response gets stronger effective shrinkage. The tests check the analytic shortcut against separate leave-one-out fits.

### Computation and controls

All primary fits use φ = 2. The Parkinsons solver uses the V4 hybrid update, smoothing radius .06 and 10⁻⁶ proximal mapping tolerance. Its primary full fits have no task pairs within the radius. Other arms can have some, particularly the vector-only ablation. RF1, SARCOS and Isolet use unsmoothed ADMM at 2 × 10⁻⁵ residual tolerance. One RF1 task-only ablation, seed 8108, reached the 30,000 iteration limit. We extended the cap for this arm to 200,000 without changing any other settings. It converged at 53,130 iterations. All 320 primary fits and controls met their stopping criteria.

The CSV columns setup_seconds and fit_seconds measure separate stages. A representation computed once for several controls is charged to each. On this shared CPU host V5 mean fit times in seconds were .058, .070, 1.175 and .709 for RF1, SARCOS, Isolet and Parkinsons, against .094, .078, .256 and .522 for paired V4. V5 preprocessing also costs more, particularly on Parkinsons. A separate faster path for the fitted Isolet objective follows below.

## When exact column fusion is optimal

The [optional shortcut](v5_shallow_fusion.py) first checks a fully shared candidate and releases it whenever the numerical certificate fails. It targets the original unrestricted convex objective. It does not impose a prescribed group count on the reported primary fits.

For a common coefficient z across m tasks the two task differences vanish. In component ℓ the two feature penalties reduce to a cost cℓ per absolute entry of z, with cℓ = √m fℓ + m eℓ, where fℓ and eℓ multiply row and entry penalties respectively. By the triangle inequality placing the shared coefficient in a minimum-cost component and zeroing the others is optimal among fully shared components. The code fits this restricted candidate by a single Lasso on the stacked task-centered designs scaled by the inverse square root of each task size.

Let G contain the per-task loss gradients at z. For each component separately, use normalized complete-graph incidence D with rows (eⱼ − eₖ)ᵀ/√m. At equality the squared task term has zero gradient. The task-vector subgradient can be written FD, with each column of F bounded in Euclidean norm by √m times the task-vector strength. To certify stationarity, find a feasible F and a feature subgradient S satisfying G + FD + S = 0. At a zero row S lies in the sum of an entry box and a row ball. Project by removing the sparse-group prox from the target vector. At an active row S is fixed by the sign of the shared coefficient.

The code minimizes half the squared distance of −G − FD to the feature subgradient set by accelerated projected steps. The operator norm of D is at most one, so a unit gradient step is valid. Only feasible projected flows enter the final check. If every component has residual at most 10⁻⁸ in maximum absolute entry, the candidate satisfies the unrestricted convex stationarity condition to that tolerance. Otherwise the code returns the ordinary ADMM fit. This sufficient numerical test can fail on a true fused optimum. A weak-coupling unit test verifies that distinct columns are permitted.

On [the same ten Isolet fits](../results/v5_shallow_fusion.csv), the largest accepted residual was 1.50 × 10⁻¹¹. All five columns were exactly equal in every solution from this shortcut. This supports complete pooling of the fitted letter-index regressions. The data supply no ground-truth task partition. The shortcut was developed after observing slow convergence and nearly equal columns in the primary runs. An earlier 160-step unaccelerated diagnostic certified 7/10. The accelerated version with a 500-step cap certified 10/10 in 23–39 total checks. The original ADMM results remain the primary scores.

Alternating solver order, median per-draw ratios of ADMM to accelerated fusion were **16.97× wall time and 16.84× process CPU time**. Mean wall times were .871 and .054 seconds. This comparison excludes the kernel basis, evidence computation and evaluation. Stopping diagnostics differ. Maximum relative objective difference was .000273, maximum absolute validation prediction difference .000793 and maximum absolute test nMSE change .000035. The certificate and timing results are specific to these strong coupling settings.

## Secondary analyses

After observing the Parkinsons shortfall we added 40 more draws, seeds 8111–8150, with the same fixed models and data fractions. The [stability summary](../results/v5_shallow_stability_summary.csv) keeps this block separate. Mean nMSE on the 40 additional draws was .89020 versus .89757 for V4. Across all 50 draws it was .89217 ± .02791 versus .89932 for V4. V5 won 43 of the 50 paired nMSE comparisons. The expansion is exploratory and does not replace the original ten-draw table.

We also tried fitting from scratch on the training and validation rows together after freezing the settings. The test indices stay unchanged. Every basis, scale, landmark map, ridge score and coefficient is recalculated on the expanded training set. This check uses more training labels but keeps the total draw size fixed. It was added after the primary results were known. It changes the estimator training budget, and cannot establish success at the original 60% training allocation.

| Data, seeds 8101–8110 | Train / test | nMSE | MAE | EV | Exact zero rows |
|---|---:|---:|---:|---:|---:|
| RF1 | 800 / 200 | .09491 | .16822 | .90596 | 61.41% |
| SARCOS | 800 / 200 | .04352 | .14390 | .95678 | 13.83% |
| Isolet | 800 / 200 | .28025 | .38405 | .73326 | 48.29% |
| Parkinsons | 4684 / 1191 | .87797 | .75055 | .16455 | 45.08% |

All 12 refit means reach the printed numerical targets. The [three 1,000-row experiments](../results/v5_shallow_refit_others.csv) use the full model only. Parkinsons counts reflect rounding within each patient. Its [refit comparison](../results/v5_shallow_refit_summary.csv) includes both V4 and V5 over all 50 draws. Mean nMSE across all 50 is .87038 versus .87937, with V5 lower on 49/50 pairs.

## Reproduce

Run from the repository root. The development CSVs are needed for the frozen configuration checks. The summary and tests regenerate measurements from the archive without a data download. Model training and timing require the raw pools.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data rf1 sarcos isolet parkinsons
python -m experiments.v5_shallow --dev --out rerun
python -m experiments.v5_shallow --out rerun
python -m experiments.v5_shallow_summary --out rerun
python -m experiments.v5_shallow_fusion --out rerun
python -m experiments.v5_shallow_stability --out rerun
python -m experiments.v5_shallow_refit --out rerun
python -m experiments.v5_shallow_refit_others --out rerun
python -m unittest tests.test_v5_shallow -v
```
