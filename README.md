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

## Reconstructed experiments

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
