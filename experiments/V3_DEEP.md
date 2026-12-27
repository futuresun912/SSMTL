# SSMTLt with the Table 1 objective and Table A3 networks

## Reproduction

Use the repository root, a Python environment with PyTorch, and the same versions as in [DEEP.md](DEEP.md). All measurements here used one CPU thread per run. The output directory below keeps previously generated results intact.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data mnist cover ssd
python -m experiments.v3_deep --data-dir data --out rerun
python -m experiments.v3_deep --dataset cover --terrain --data-dir data --out rerun
python -m experiments.v3_deep_summary --out rerun --terrain
python -m experiments.v3_deep_benchmark --out rerun
python -m unittest discover -s tests -p 'test_v3_deep*.py'
```

For a smoke test, pass `--dataset cover --epochs 5 --repeats 1` to the first training command. Summary validation expects the complete ten-seed protocol for each dataset. Omit both the second training command and the summary's `--terrain` switch to run only the main comparison.

## Using the trainer

```python
import torch
from ssmtl.training import fit_ssmtlt

model, log = fit_ssmtlt(train_x, train_y, val_x, val_y,
                        hidden=(50, 50, 25), batch_size=128, seed=4101)
with torch.inference_mode():
    logits = model(torch.as_tensor(test_x, dtype=torch.float32))
```

Supply preprocessed features as `[samples, inputs]` or `[tasks, samples, inputs]`. Class labels are consecutive integers starting at zero. Independent binary targets can be provided as a matrix of shape `[samples, tasks]`. Each task must have both outcomes in each partition. All tasks share the same sample count. The trainer returns the selected model in evaluation mode plus the validation history and selected epoch. Its arguments exclude test data. If using `device='cuda'`, move inference inputs to the same device. The CPU implementation was tested here.

## Method and interpretation

Each task has a separate LeakyReLU MLP with one binary output. The loss is mean binary cross entropy on raw logits plus the nonsmoothed four-term regularizer. Table 1 uses axis order (input, output, task). The fused implementation receives (task, output, input), shares a pairwise-difference computation across the two task terms and leaves biases unpenalized. For the four weight matrices numbered 1 to 4, set s = φˡ.

| Term | Sum | Coefficient |
|---|---|---:|
| Network clustering | Frobenius distance over unordered task pairs | γ₁ / s |
| Neuron selection | Euclidean norms of incoming vectors | γ₂ × s |
| Neuron clustering | Euclidean distances of matching incoming vectors over unordered task pairs | γ₁ × s |
| Weight selection | Absolute values of individual entries | γ₂ / s |

The experiments use `origin=1`, `mode='full'`, `mu=None`, φ = 2 and γ₁ = γ₂ = 10⁻⁶. These fixed regularization values match the earlier baseline and fall within the paper's candidate grid. No grid search is performed. Adam uses a learning rate of 0.001. The paper's 200-iteration cap is interpreted as 200 epochs. Validation runs every five epochs. Stop after 40 epochs without improvement and restore the first checkpoint maximizing validation ACC + AUC. Both metrics are macro averages of one-vs-rest tasks. ACC thresholds raw logits at zero and AUC ranks logits separately within each task. Top-1 accuracy is the separate multiclass diagnostic.

| Dataset | Inputs | Hidden widths | Subnets | Batch | Train / validation / test |
|---|---:|---|---:|---:|---|
| MNIST | 154 | 80 / 40 / 20 | 10 | 64 | 600 / 200 / 200 |
| COVER | 54 | 50 / 50 / 25 | 7 | 128 | 1,200 / 400 / 400 |
| SSD | 48 | 40 / 40 / 20 | 11 | 128 | 1,200 / 400 / 400 |

Seeds 4101–4110 generate fresh stratified draws and 60/20/20 splits. Repetitions can share rows. The unavailable original MAT partitions prevent exact split reproduction. MNIST pools the official sets for subsampling and fits 154-component PCA on training pixels divided by 255. SSD and COVER use training z-scores clipped to ±5. All three use unadjusted logits, without augmentation, post-training projection, cross-class normalization or imposed structural trends.

Each `v3_deep_{dataset}.jsonl` record contains the full validation history, test ACC, test macro AUC, per-task AUCs, top-1 accuracy, hidden layer diagnostics and training time. The summary checks the hyperparameters, seed coverage, validation winner and per-task AUC arithmetic. Exact weight zeros and zero incoming rows are measured directly on that same checkpoint. Pearson correlations use the off-diagonal task pairs within a flattened layer or across aligned neuron vectors, excluding constant vectors. Means and sample standard deviations are written to `v3_deep_summary.csv` and `v3_deep_layers.csv`. Training time excludes feature preparation and test evaluation.

## Fresh Table A3 results

Each estimate below is the mean over ten runs. The variation after ± is the sample standard deviation. The paper columns reproduce the SSMTLt means from Table 4.

| Dataset | Paper ACC | Observed ACC | Paper AUC | Observed AUC | Observed top-1 |
|---|---:|---:|---:|---:|---:|
| MNIST | 0.9670 | 0.97640 ± 0.00494 | 0.9951 | 0.98568 ± 0.00500 | 0.895 |
| COVER | 0.8904 | 0.91368 ± 0.00548 | 0.9566 | 0.90729 ± 0.00953 | 0.698 |
| SSD | 0.9450 | 0.97005 ± 0.00288 | 0.9802 | 0.98129 ± 0.00263 | 0.860 |

All three mean ACC values exceed the paper. Only SSD exceeds the published AUC, by 0.00109, which is smaller than the observed split-to-split standard deviation. These descriptive comparisons do not establish statistical superiority.

Ordinary Adam produced **zero exact hidden weight sparsity and zero exact neuron sparsity** on all 30 fits. For COVER, correlations averaged 0.0279, 0.0447 and 0.1207 at the network level and 0.0281, 0.0671 and 0.2263 at the neuron level from the first to third hidden layer. These runs fail to establish the claimed combination of sparsity and correlation trends. They do not test the effects of a separate pruning algorithm. See [V2_COVER.md](V2_COVER.md) for the explicit depth constraints in an extension.

## Controlled COVER feature comparison

The second training command substitutes the 54-dimensional [terrain features](V2_COVER.md) while retaining the exact same train, validation and test rows, architecture, initial parameters, optimizer, shuffle sequence, regularization, validation rule and raw logit scoring. Each training row is excluded from its own class-specific prototype query. Only labeled training rows populate the search trees. This feature map adds query cost and requires retaining training prototypes at inference.

The terrain model reaches ACC 0.92493 ± 0.00495, AUC 0.93400 ± 0.00984 and top-1 accuracy 0.738. All three increase on each of the ten paired splits, with mean improvements of 0.01125, 0.02671 and 0.04000 respectively. The feature change alone leaves a 0.02260 gap to the reported AUC. Hidden weights and rows remain dense. See `v3_deep_cover_terrain.jsonl` and `v3_deep_cover_pairs.csv` for every score and paired change.

## Regularizer efficiency

The benchmark checks the objective and gradient on the very same float32 parameters, then times nine rotating blocks of twelve forward/backward passes with one CPU thread. The generic implementation uses tensor selectors. The previous implementation calls `SoftSharingMLP.penalty`. The fused version reuses task differences and incoming norms with ordinary autograd. The analytic version stores only a weight-sized first derivative per layer for the backward pass and uses the incidence transpose to accumulate the pair terms. All times are medians in milliseconds per iteration.

| Shape | Generic | Previous | Fused | Analytic | Previous / analytic wall | Previous / analytic CPU |
|---|---:|---:|---:|---:|---:|---:|
| COVER | 9.634 | 2.843 | 3.026 | 2.646 | 1.07× | 1.07× |
| MNIST | 31.960 | 6.534 | 6.036 | 2.692 | 2.43× | 2.43× |
| SSD | 8.363 | 2.161 | 2.239 | 1.601 | 1.35× | 1.35× |

The analytic objective matched the generic one on these inputs. The maximum absolute gradient discrepancy was 7.28 × 10⁻¹². The fractional gain on COVER is small and may vary with CPU load. These measurements exclude data loading, prediction, BCE, optimizer updates and validation. They do not establish an end-to-end speedup. See [all timing blocks](../results/v3_deep_benchmark.jsonl).

For first-order training on unsmoothed float32 or float64 weights, pass `analytic=True` to `deep_penalty` or `fit_ssmtlt`. The trainer itself uses float32. The recorded predictive experiments use the default fused autograd implementation. Keep this default for a positive smoothing scale or higher-order derivatives.
