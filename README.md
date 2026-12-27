# SSMTL

A reproducible Python implementation of **Structured Sparse Multi-Task Learning with Generalized Group Lasso** by Luhuan Fei, Lu Sun, Mineichi Kudo and Keigo Kimura, [ECAI 2023](https://doi.org/10.3233/FAIA230333).

SSMTLm decomposes a linear predictor into multiple coefficient matrices. SSMTLt jointly regularizes independent task MLPs. Both implementations apply feature selection and task grouping at two levels. The default shallow solver uses exact nonsmooth proximal updates. A smoothed accelerated solver is included for comparison.

## Quick start

Use Python 3.10+ in an isolated environment. The example generates its own data. CPU is sufficient. The experiments were run on Linux with Python 3.12, NumPy 2.3.5, SciPy 1.17, scikit-learn 1.8 and PyTorch 2.7.1 CPU.

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

The original archive referenced two MAT files without supplying them. If available, use `python demo.py --rf1 01_rf1_1000.mat` or `python demo.py --cover 01_COVER_2000.mat`. The MAT readers were checked with schema fixtures. The experiments below use public data instead.

```python
from ssmtl import Problem

# Each list has one entry per task. Sample counts may differ across tasks.
model = Problem(X_train, y_train).fit(gamma1=0.001, gamma2=0.01, h=2, phi=2)
predictions = model.predict(X_test)
print(model.coef_.shape, model.n_iter_, model.converged_)
```

## V7 · Four-term GenGL and cached inference

The [V7 guide](V7.md) compares [all 18 metrics](results/v7_comparison.csv) across seven public datasets. Natural sampling reaches **17/18** paper means in both ten-draw blocks. COVER macro AUC is .94536 against .9566. Selecting 1,200 representatives from **24,000 labeled candidates** raises AUC to .96408 and reaches **18/18** in both blocks with an enlarged labeling budget.

The [four-penalty model](experiments/V7_COVER.md) exhibits all four strict depth trends on 20/20 draws per design. Separate tests use the exact geometric coefficients and include partial models and varied starts. The [cached predictor](experiments/V7_CACHED.md) speeds up training by 4.40× and single-row prediction by 1.80× in paired COVER CPU measurements against V6. See [the ablations](experiments/V7_BASE.md) for limitations on predictive superiority.

```bash
python -m experiments.v7_reproduce --verify --out results
```

## V6 · Joint prediction and layer structure

The [V6 guide](V6.md) reports results on 20 new draws of all seven datasets. Natural sampling with the original training fractions reaches **17 of 18** paper means. COVER macro AUC remains below .9566. With training-only label smoothing, all four depth trends hold together on 20/20 draws and on 10/10 additional COVER draws.

An alternative samples 1,200 training rows from **24,000 labeled candidates**. With smoothing it reaches **18 of 18** means, including COVER AUC .96007. The larger labeling budget limits comparability. On ten additional COVER draws AUC averages .96055 and 8/10 networks meet both prediction targets and all four strict trends. See the [matched controls and inference API](experiments/V6_COVER.md) and [raw-input comparison](experiments/V6_RAW.md). The four paper penalties and the extra direction-sharing term are tested separately.

```bash
python -m experiments.v6_reproduce --verify --out results
```

## V5 · Seven datasets and paired controls

The [V5 guide](V5.md) compares all 18 paper means on ten new public-data draws. The primary models reach **16/18**. Refitting on training and validation reaches **17/18** at natural prevalence. Changing COVER training to square-root class sampling from a larger labeled pool gives **18/18** with the same test rows. The original split indices are unavailable.

A [joint COVER study](experiments/V5_COVER.md#joint-outcomes) measures prediction and all four depth trends on each fitted network. The directional extension matches the four trends on average in both 20-draw blocks. Mean AUC is .95514 on new draws and .95878 on earlier paired draws against .9566. Only 1/40 fits meets both prediction targets and all four strict trends together. The guide also covers support recovery, task fusion and CPU gradient costs.

## V4 · Sparse training, recovery and inference

The [V4 guide](V4.md) reports **17 of 18** paper means reached on new public-data splits at the original sample budgets. The four GenGL terms act during fitting. No support projection, sparsity ordering or post-fit regression enters the primary models. These runs add feature maps and classification score transformations. Natural-prevalence COVER macro AUC reaches .93395 against .9566. Increasing the training budget to 2,400 with the same holdouts gives .95780 in a separate experiment.

- [All targets and split counts](results/v4_comparison.csv) and [paired baseline results](results/v4_baseline_summary.csv)
- [Task grouping and feature recovery](experiments/V4_SYNTHETIC.md) with an adaptive extension, including a noise stress test
- [COVER depth trends](experiments/V4_STRUCTURE.md) with two of four directions supported and [predictive model](experiments/V4_COVER.md)
- [Hybrid matrix solver](ssmtl/hybrid.py), [diagonal proximal Adam](ssmtl/proximal.py) and [packed inference](ssmtl/compact.py)

```bash
python demo.py --solver hybrid
python -m experiments.v4_audit --out results
```

The second command regenerates five V4 summary CSVs from the stored runs without downloading datasets.

## V3 · GenGL and the paper methodology

The [V3 guide](V3.md) maps Eqs. (4)–(15), Table 1 and supplementary Algorithm 1 to runnable code. It includes [general matrix and tensor operators](ssmtl/gengl.py), a [smoothed cascade solver](ssmtl/cascade.py), [multilinear regression](ssmtl/multilinear.py) and [joint MLP training](ssmtl/training.py).

```bash
python demo.py --solver cascade
python demo.py --solver admm --difference absolute
```

The default scalar task difference follows the square printed in Table 1. The second command uses the absolute difference implied by Eq. (7). The cascade uses smoothing. Choose the nonsmooth ADMM solver for proximal zeros.

On ten fresh public-data splits per dataset, the fixed-setting models reach **8/18** printed means with base inputs and **15/18** with training-fitted feature maps. Both keep natural COVER prevalence. [All 18 comparisons](results/v3_comparison.csv) include sample standard deviations. The full model beats all four penalty ablations on every Isolet split. Evidence is mixed for RF1, exact recovery and layer trends.

- [Synthetic recovery and decomposition](experiments/V3_SYNTHETIC.md)
- [Deep models, prediction and gradient timing](experiments/V3_DEEP.md)
- [COVER sparsity, correlations and individual penalties](experiments/V3_STRUCTURE.md)

## V2 sparse extensions and verification

The [V2 evaluation](V2.md) covers every reported prediction metric in Tables 2 and 4, the three synthetic settings and structural ablations. The earlier reconstruction remains available below. The extensions use training-fitted features, validation-controlled support selection and, for COVER, an optional order constraint. The original MAT partitions were unavailable.

**At natural COVER prevalence, the ordered extension meets 17 of 18 printed means in each ten-seed block.** COVER macro AUC remains below .9566. With a nearly uniform 2,000-row COVER sample, all 18 means reach their targets in each block. This alternative changes the class distribution of the test data. Both use 1,200/400/400 train/validation/test rows. See the [separate results by sampling policy](results/v2_ordered_comparison.csv).

| Dataset | Metric order | Paper | Paired | Fresh | Locked confirmation |
|---|---|---|---|---|---|
| RF1 | nMSE ↓ / MAE ↓ / EV ↑ | 0.3115 / 0.3681 / 0.6885 | 0.0910 / 0.1748 / 0.9096 | 0.0930 / 0.1765 / 0.9074 | 0.1343 / 0.1947 / 0.8673 |
| SARCOS | nMSE ↓ / MAE ↓ / EV ↑ | 0.1284 / 0.2519 / 0.8715 | 0.0542 / 0.1610 / 0.9460 | 0.0493 / 0.1595 / 0.9510 | 0.0522 / 0.1553 / 0.9481 |
| Parkinsons | nMSE ↓ / MAE ↓ / EV ↑ | 0.8958 / 0.7795 / 0.0981 | 0.8936 / 0.7680 / 0.1537 | 0.8885 / 0.7647 / 0.1546 | 0.8923 / 0.7677 / 0.1552 |
| Isolet | nMSE ↓ / MAE ↓ / EV ↑ | 0.4507 / 0.5347 / 0.5493 | 0.3014 / 0.4125 / 0.7103 | 0.3170 / 0.4195 / 0.6949 | 0.3118 / 0.4229 / 0.6973 |
| MNIST | ACC ↑ / AUC ↑ | 0.967 / 0.9951 | 0.9896 / 0.9968 | 0.9889 / 0.9973 | 0.9904 / 0.9980 |
| COVER natural | ACC ↑ / AUC ↑ | 0.8904 / 0.9566 | 0.9270 / 0.9345 | 0.9243 / 0.9331 | 0.9215 / 0.9378 |
| COVER uniform | ACC ↑ / AUC ↑ | 0.8904 / 0.9566 | 0.9336 / 0.9631 | 0.9300 / 0.9613 | 0.9350 / 0.9650 |
| SSD | ACC ↑ / AUC ↑ | 0.945 / 0.9802 | 0.9751 / 0.9892 | 0.9754 / 0.9887 | 0.9745 / 0.9880 |

The last three columns use one selected predictor per dataset and split. Entries are means, not per-run guarantees. The two COVER rows show different sampling policies. ACC averages binary one-vs-rest accuracies, AUC averages per-class AUCs. The same six other datasets contribute to both comparisons.

- [Synthetic support](experiments/V2_SYNTHETIC.md) was exact in 60/60 fits after validation and refitting. A feature-only pilot with the same refit ties the full procedure. This limits attribution to the four penalties.
- [COVER](experiments/V2_COVER.md) meets the two sparsity orders by construction in the constrained runs. [Unconstrained ablations](experiments/V2_DEEP.md) give mixed trends, especially for network-level correlation. The [shallow controls](experiments/V2_SHALLOW.md) do not consistently favor two components.
- [Compact inference](ssmtl/deploy.py) removes zero rows for SSMTLm. A separate [MLP exporter](experiments/v2_deep_compact.py) removes dead neurons. Runtime comparisons in [V2.md](V2.md) distinguish the prediction stage from feature computation and fitting.

## First release reconstruction

The [metric comparison](results/comparison.csv) covers Tables 2 and 4. We used ten repeated 60/20/20 splits with seeds 2023–2032 and the sample budgets in the supplement. The original splits, preprocessing and all tuning details are unavailable. Meeting a printed mean does not establish statistical superiority.

| Dataset | Metrics in order | Paper | Standard | Enhanced |
|---|---|---|---|---|
| RF1 | nMSE ↓ / MAE ↓ / EV ↑ | .3115 / .3681 / .6885 | .1967 / .1802 / .8047 | Same |
| SARCOS | nMSE ↓ / MAE ↓ / EV ↑ | .1284 / .2519 / .8715 | .1252 / .2475 / .8756 | Same |
| Parkinsons | nMSE ↓ / MAE ↓ / EV ↑ | .8958 / .7795 / .0981 | .9583 / .8116 / .0904 | .9342 / .7912 / .1137 |
| Isolet | nMSE ↓ / MAE ↓ / EV ↑ | .4507 / .5347 / .5493 | .5078 / .5672 / .5115 | .2877 / .3998 / .7240 |
| MNIST | ACC ↑ / AUC ↑ | .9670 / .9951 | .9733 / .9825 | .9891 / .9956 |
| COVER | ACC ↑ / AUC ↑ | .8904 / .9566 | .9127 / .8998 | .9155 / .9112 |
| SSD | ACC ↑ / AUC ↑ | .9450 / .9802 | .9711 / .9822 | .9711 / .9822 |

The standard models meet **10 of 18** reported means. The enhanced pipelines meet **15 of 18**. They add training-fitted kernel features on Isolet and validation-selected voice transforms on Parkinsons. The deep pipelines choose between standard and extended candidates by validation ACC + AUC. The remaining gaps are Parkinsons nMSE and MAE and COVER macro AUC. No result uses the best test score across configurations.

- **Metrics matter.** MAE is in training response SD units. ACC is the mean one-vs-rest binary accuracy. Enhanced top-1 accuracy is 94.70% on MNIST, 70.60% on COVER and 86.18% on SSD. On the same standard COVER scores, pooling tasks as in the original demo yields AUC .9512, versus .8998 when averaged per task. The paper's actual evaluation code cannot be inferred from this observation.
- **Stability.** RF1 nMSE is .1967 ± .3402. A single split scores 1.1645. An exploratory training-only bound on input extremes reduces that mean to .0887 ± .0089. The table retains the original run. Of 40 standard shallow fits, 15 reached the 2,000-step cap. Extending only those fits to convergence changed individual nMSE by at most .0014.
- **Structure.** Mean feature-row average precision exceeds .999 in all three synthetic settings. Exact support precision is much lower. The scenario-specific controls have lower mean prediction error on fresh samples. The full shallow objective beats feature-only and task-only variants on all ten Isolet splits, but the two-component model does not consistently win over one component. In a separate COVER proximal experiment, the proportion of zero incoming neuron vectors rises from 8.74% to 42.74% to 45.37%. Overall weight sparsity and neuron correlations do not follow the decreasing trends described in the paper.
- **Cost.** Matched single-thread CPU microbenchmarks measure 456.8× for the smoothed shallow penalty and gradient and 70.5× for a deep forward/backward pass. The largest gradient deviations were 1.4e−17 and 9.4e−10. These ratios exclude full training and search. Enhanced deep selection trains two candidates.

[Shallow method and assumptions](experiments/SHALLOW.md) · [Deep protocol](experiments/DEEP.md) · [Synthetic recovery](experiments/SYNTHETIC.md) · [Raw records](results/)

![First synthetic seed, ground truth, two controls and SSMTLm](results/recovery.png)

## Reproduce

The following commands keep the archived results intact. The downloader pins public archive hashes. It needs internet access and either system gzip or the optional unlzw3 package for Isolet. Matplotlib is optional for the recovery figure. Training can take time, especially when running the full synthetic and ablation grids.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data
python -m experiments.shallow --out rerun
python -m experiments.extended --out rerun
python -m experiments.convergence --out rerun
python -m experiments.robustness --out rerun
python -m experiments.deep --out rerun
python -m experiments.deep_extended --out rerun
python -m experiments.deep_structure --out rerun --repeats 5
python -m experiments.deep_auc_audit --out rerun
python -m experiments.synthetic --output rerun
python -m experiments.synthetic_audit --output rerun
python -m experiments.shallow_benchmark --out rerun
python -m experiments.deep_benchmark --out rerun
python -m experiments.summarize --out rerun
```

The data remain subject to their respective providers' terms. Only source code, documentation and derived results are included. For a quick real-data run, fetch a single pool and run one split.

```bash
python -m experiments.fetch_large sarcos
python -m experiments.shallow --dataset sarcos --variants full --repeats 1 --out quick
```

## Citation

```bibtex
@inproceedings{Fei2023SSMTL,
  author    = {Luhuan Fei and Lu Sun and Mineichi Kudo and Keigo Kimura},
  title     = {Structured Sparse Multi-Task Learning with Generalized Group Lasso},
  booktitle = {ECAI 2023},
  year      = {2023},
  pages     = {692--699},
  publisher = {IOS Press},
  doi       = {10.3233/FAIA230333}
}
```
