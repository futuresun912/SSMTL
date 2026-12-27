# SSMTLt on MNIST, COVER and Sensorless Drive Diagnosis

## Reproduction

Use the repository root and an environment with PyTorch installed. These commands put a fresh run under `rerun`. Replace that directory consistently to use another destination. Select `--dataset mnist`, `--dataset cover` or `--dataset ssd` for a single predictive experiment. The structure and audit scripts use COVER.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data mnist cover ssd
python -m experiments.deep --data-dir data --out rerun
python -m experiments.deep_extended --data-dir data --out rerun
python -m experiments.deep_structure --data-dir data --out rerun --repeats 5
python -m experiments.deep_summary --out rerun
python -m experiments.deep_auc_audit --data-dir data --out rerun
python -m experiments.deep_benchmark --out rerun
python -m unittest discover -s tests -p 'test_deep.py'
```

For a short smoke test add `--epochs 5 --repeats 1 --dataset cover` to the standard training command. The aggregate script expects three complete, paired datasets and all ablations. Training scripts support `--device cuda`. The checked-in measurements used CPU, PyTorch 2.7.1, NumPy 2.3.5 and scikit-learn 1.8.0. The AUC audit checks reproducibility tightly on the same platform.

## Model and protocol

Each task has an independent LeakyReLU MLP with one binary logit and one-vs-rest (OVR) labels. Biases are unpenalized. The code stores the incoming vectors of the neurons as rows, with a leading task dimension. In the paper's tensor convention we identify axes with input, output neuron and task. For each layer numbered 1 through 4, let `s = phi**layer`. The terms from Table 1 and supplementary Table A1 are as follows.

| Term | Coefficient | Quantity summed |
|---|---:|---|
| Net-wise task clustering | γ₁/s | Frobenius distance of each distinct unordered task pair |
| Neuron-wise task clustering | γ₁s | Euclidean distance of corresponding incoming vectors of each task pair |
| Neuron-wise selection | γ₂s | Euclidean norm of each incoming vector |
| Weight-wise selection | γ₂/s | Absolute value of each weight |

The task incidence matrix is constructed once and follows the model device. Batched dense multiplies replace Python loops over task pairs and neurons. The two task terms share one difference tensor. Both use the same neuron axis as the feature groups. This corrects the demo's use of different axes, a squared distance for the network term and a layer exponent starting at zero. The default solver is Adam with learning rate 0.001 on mean BCE with logits plus the four terms. We fix γ₁ = γ₂ = 10⁻⁶ and φ = 2, using the demo's parameter values. The paper's exhaustive candidate ranges were not swept.

| Dataset | Total draws | Train / validation / test | Inputs | Subnets | Widths | Batch |
|---|---:|---|---:|---:|---|---:|
| MNIST | 1,000 | 600 / 200 / 200 | 154 | 10 | 80 / 40 / 20 / 1 | 64 |
| COVER | 2,000 | 1,200 / 400 / 400 | 54 | 7 | 50 / 50 / 25 / 1 | 128 |
| SSD | 2,000 | 1,200 / 400 / 400 | 48 | 11 | 40 / 40 / 20 / 1 | 128 |

The original MAT splits are absent. The scripts follow the subset sizes and architectures in the supplement. Each seed from 2023 to 2032 generates a fresh stratified subset of the pooled raw dataset followed by stratified 60/20/20 splits. Repeated subsets can overlap. This is a reconstruction of the protocol. In particular, it is distinct from the usual official MNIST train/test experiment. The UCI SSD file contains 58,509 rows, four more than listed in Table 3.

Standard training fits 154-component PCA to the training MNIST pixels divided by 255. For the other two datasets it applies training z-scores clipped to ±5. Minibatches are reshuffled each epoch. Evaluate every five epochs and at the cap of 200. Retain the first checkpoint with maximum validation ACC + AUC and stop after 40 epochs with no improvement. The held-out partition is never an argument to the trainer.

## Additional candidate and selection

The extended candidate preserves the layer sizes, four penalties, training examples and split indices. It changes preprocessing, training or inference and is reported separately. Its settings are fixed across repetitions within each dataset.

- MNIST uses a new affine view of each training digit per epoch with the training-fitted PCA held fixed. Validation and test images remain unchanged. The random affine matrix perturbs scale by up to 12%, off-diagonal terms by rotation-like and shear terms, and translation by up to 1.5 pixels.
- SSD transforms consecutive phase triplets whose minimum pairwise training correlation exceeds 0.99 into one channel and two differences to that channel. Training medians and median absolute deviations set the center and scale for an inverse hyperbolic sine transformation followed by training z-scores. To bound the second fit's cost it uses at most 120 epochs.
- COVER standardizes only the first ten continuous inputs and leaves binary indicators at 0/1. Positive BCE weights are the square root of the training negative-to-positive ratio for each task. We subtract their logarithms from logits before inference and use 20-epoch patience.

The extended candidate normalizes the binary probabilities across the mutually exclusive classes. Each score is log of twice the normalized probability, so the zero threshold still corresponds to 0.5. Logs include raw unadjusted alternatives. For the paired **selected** result, choose the standard or extended candidate for each split by the same validation ACC + AUC criterion. Ties favor the standard candidate. A single chosen model supplies both test metrics and its top-1 accuracy. The selection script uses saved validation scores, and its training-time column counts both candidates. Fit times include validation and exclude dataset preparation. The runs shared hardware with other jobs, so these timings are descriptive only.

## Metric and structure checks

Macro OVR ACC averages the binary accuracies at probability above 0.5. Macro AUC averages distinct binary ROC AUCs. Top-1 accuracy is reported separately. An all-negative predictor scores 1 − 1 / number of tasks on this definition of ACC. The original demo initialized lists with `[[]] * 7`, aliasing their entries and pooling tasks for AUC. The COVER audit refits each standard run, checks the checkpoint and three test scores, then compares macro and pooled AUC on identical probabilities. Pooled AUC is solely a diagnostic. It cannot establish which code produced the published table.

For Figures 4–5, run the first five seeds for 200 epochs at γ₁ = 10⁻⁶, γ₂ = 10⁻⁵, φ = 2, with the same initialization and minibatch order within each seed. Task-only sets γ₂ to zero. Feature-only sets γ₁ to zero. This separate optimizer uses an Adam second moment shared within each incoming vector, then applies soft thresholding followed by group shrinkage. This is the exact sparse-group proximal map for a scalar step per group. It allows genuine zeros without imposing a reporting threshold. These measurements concern the proximal runs. Ordinary Adam during predictive training does not ensure exact zeros.

Neuron sparsity counts all-zero incoming weight vectors, excluding bias. Overall weight sparsity includes entries in all-zero groups. The auxiliary `zero_within_active` statistic excludes these groups. No physical neurons are removed at inference. Pearson correlations are averaged over off-diagonal task pairs for each full layer or over all aligned neuron and task pairs where both incoming vectors have nonzero variance. The count of valid comparisons is recorded. The paper illustrates a selected neuron, whose index is unspecified. An average over all valid neurons answers a different, more reproducible question.

## Efficiency check

The CPU benchmark uses a synthetic COVER-shaped batch, identical model weights, fixed float32 inputs, BCE, and equivalent corrected regularization. It measures the forward and backward passes, excluding optimizer steps, input preparation and validation. It checks loss and gradients against a literal corrected loop implementation before seven alternating timed blocks. Each block averages one loop pass or 64 fast passes to reduce timing noise. Ratios use medians of per-pass times. The benchmark measures the benefit of vectorizing the penalty and does not establish an end-to-end speedup over a GPU run.

## Files

- `deep_{dataset}.jsonl` and `deep_extended_{dataset}.jsonl` contain per-split validation, test, per-task AUC and timing records.
- `deep_selected.jsonl` and `deep_summary.csv` contain paired choices, means and sample standard deviations.
- `deep_structure.jsonl` and `deep_layers.csv` contain the proximal ablations and three hidden-layer summaries.
- `deep_auc_audit.csv` and `deep_benchmark.json` contain the measurement audit and timing samples.
