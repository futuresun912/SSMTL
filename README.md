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

## V8 · Results and reproduction

[Seven datasets and 18 targets](V8.md) · [Paper equations and algorithms](V3.md) · [Layer structure](experiments/V8_COVER.md) · [Runtime](experiments/V8_FAST.md) · [Earlier experiments](HISTORY.md)

On 20 new public-data draws, **16 of 18** reported means are met with natural COVER sampling and the original Parkinsons preset. Parkinsons nMSE is .89627 against .8958. COVER macro AUC is .94408 against .9566. A separate Parkinsons calibration study brings the combined count to **17/18**. Reaching **18/18** also requires selecting COVER representatives from 24,000 labeled candidates, which changes the information available for training.

The main COVER model uses the geometric four-term GenGL coefficients of Figures 4–5. All four strict layer trends occur together in 18/20 natural fits. A separate weight-based restart experiment reaches 20/20 using 29 fits. The [matched ablations](experiments/V8_DEPTH.md) show that initialization also contributes. The full model does not consistently beat every partial model.

Verify the archived results without downloading data, then use a separate directory for a full rerun. The downloader checks public archive hashes. Isolet requires gzip or unlzw3.

```bash
python -m experiments.v8_reproduce --verify --out results
python -m experiments.fetch_large --data-dir data
python -m experiments.v8_reproduce --data-dir data --out runs/v8
```

The [V8 guide](V8.md) includes prediction examples and a description of each experimental protocol. Only code, documentation and derived results are included. Data remain subject to their providers' terms.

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
