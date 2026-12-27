# Sparse SSMTLt and tests of layer trends

## Reproduction

From the repository root, use the environment in [DEEP.md](DEEP.md). The commands below leave the committed records intact. The benchmark refits the first seed in each cohort using the saved validation choice. The final aggregation expects both full cohorts and all structural controls.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data mnist ssd cover
python -m experiments.v2_deep --data-dir data --out rerun
python -m experiments.v2_deep_structure --data-dir data --out rerun
python -m experiments.v2_deep_summary --out rerun
python -m experiments.v2_deep_benchmark --data-dir data --out rerun
python -m unittest tests.test_v2_deep -v
```

## Prediction and sparsity

Each row below averages ten stratified 60/20/20 splits of the pooled public data. The first cohort uses the previous seeds 2023–2032. The inference choices were developed on that cohort's validation partitions and applied unchanged to seeds 3101–3110. Samples can overlap across seeds and cohorts. The original MAT splits are unavailable. This is a reconstruction, including the paper's small MNIST budget of 1,000. The official MNIST train and test sets are pooled before subsampling. SSD uses 2,000 rows. Neither experiment adds training examples from other splits.

| Dataset | Seeds | ACC | Macro AUC | Top-1 | Weights zero | Hidden rows zero | Fewer parameters in compact subnets |
|---|---|---:|---:|---:|---:|---:|---:|
| MNIST | 2023–2032 | .989600 | .996789 | .9475 | 55.13% | 5.38% | 2.79% |
| MNIST | 3101–3110 | .988850 | .997271 | .9425 | 50.68% | 4.11% | 2.24% |
| SSD | 2023–2032 | .975136 | .989210 | .8620 | 30.07% | 11.75% | 13.49% |
| SSD | 3101–3110 | .975386 | .988665 | .8638 | 32.73% | 13.66% | 15.43% |

Both cohorts exceed the published ACC and AUC means on MNIST (.9670 and .9951) and SSD (.9450 and .9802). ACC averages one-vs-rest binary accuracies at probability above 0.5. Macro AUC averages task ROC AUCs. Top-1 measures multiclass accuracy. These different metrics and the reconstructed splits limit interpretation of the comparison.

The four regularizers, BCE loss, widths, learning rate, checkpoint rule and preprocessing follow [DEEP.md](DEEP.md). Use a single fit per split, with the affine training augmentation and normalized sigmoid checkpoint scores on MNIST and standard training on SSD. For final inference both dense and sparse models use softmax across mutually exclusive classes. The score for class `k` is `log_softmax(logits)[k] + log(2)`, retaining float32 ranking resolution at small probabilities. MNIST averages logits from the original image (weight 1/2) and four zero-padded one-pixel cardinal shifts (weight 1/8 each). All views use PCA fitted on the training pixels. This adds inference cost.

### Compressing a checkpoint

1. For each hidden neuron, scale absolute incoming weights by training input standard deviations, the RMS activation derivative and the norm of its outgoing column. This estimates the influence of each connection.
2. In layer `l` starting at 1, set `s = 2**l` and `tau` to a candidate strength times the layer median of the scaled row norms. Take the sparse-group proximal support in these coordinates. Subtract `tau/s` with a floor of zero, remove inactive inputs and keep only rows whose remaining norm exceeds `tau*s`.
3. Reconstruct each layer's dense preactivations using training features and the surviving connections. Use ten batched conjugate gradient steps with a free intercept and a ridge penalty toward the original weights. The ridge is .02 times the mean input variance with variance floor 1e-7. Set deleted biases to zero, propagate inactive columns forward and remove unused rows backward. Skip any candidate disconnecting an entire task.
4. From strengths .015, .03, .05, .075 and .10, choose the most weight zeros with validation ACC within .001 and validation AUC within .0005 of the dense score or better. If no candidate qualifies, select the largest validation ACC + AUC and flag the failure. All 40 selections passed both criteria. Every test metric comes from the same selected model within a split.

This post-training step induces exact zeros. It cannot establish that the training penalty alone produces them. The validation limits do not constrain test changes. For instance, fresh MNIST decreases from dense .988900/.997320 to sparse .988850/.997271. See [paired results and sample SDs](../results/v2_deep_summary.csv), [layer measurements](../results/v2_deep_layers.csv) and the individual [MNIST](../results/v2_deep_mnist.jsonl) and [SSD](../results/v2_deep_ssd.jsonl) records including validation paths, per-task test AUCs and timings.

### Deployment

The overall weight count covers all four weight matrices, excluding biases. Hidden rows count incoming vectors over the three hidden layers. `compact` turns a selected model into per-task MLPs with physically smaller matrices, retaining units with a nonzero bias if they can still contribute. Parameter savings include biases and reflect the dimensions of dense matrices after export. Entries that are zero inside those matrices still occupy memory. A check on 64 training inputs per split found a maximum absolute logit difference of 6.104 × 10⁻⁵ across all 40 exports.

```python
from experiments.v2_deep_compact import compact

subnets = compact(selected_model)
raw_logits = subnets(features)
```

The [forward-pass benchmark](../results/v2_deep_benchmark.jsonl) uses one CPU thread, float32, the first 64 or 512 training inputs and seeds 2023 and 3101 of each dataset. Batched, sequential full-width and sequential compact implementations compute the same sparse logits within tolerance. Five warm-up calls precede nine rotating timed blocks of 16 calls each. Each ratio divides the two medians in a dataset/seed pair. The table summarizes the four ratios for each batch size.

| Full-width sequential time divided by | 64 rows, median [range] | 512 rows, median [range] |
|---|---:|---:|
| Batched time | 2.23 [1.77, 3.48] | 1.09 [.96, 1.18] |
| Compact time | 1.05 [1.00, 1.23] | 1.04 [.83, 1.17] |

The batched model remains the prediction default. Compact export saves parameters and occasionally runs slower than the full-width subnets. The shared machine had substantial timing noise. This benchmark excludes training, preprocessing, view averaging and score normalization. It does not establish end-to-end speedup.

## Separate COVER study of Figures 4 and 5

Run the full model and the two ablations for all 200 epochs on the same 2,000-row stratified subsets, seeds 3101–3105, 1,200 training rows, 400 validation and 400 test. Each model has seven independent subnets with widths 54/50/50/25/1. Initialize all tasks' corresponding hidden neurons identically for alignment, leave output heads independent, then update all parameters separately. Initial weights and batch order are matched across arms. This initialization can affect absolute correlations. Use the final iterate, standard training z-scores clipped at ±5, and unmodified logits. These models are separate from the [COVER predictive experiment](V2_COVER.md).

Adam applies the gradients of BCE and both task penalties on each batch. Apply the two feature penalties jointly once per epoch. For a proposed incoming vector `x`, let `H` be the final diagonal Adam metric `(sqrt(v_hat)+eps)/(batches*lr)`. Minimize

```
0.5 * sum_i H_i (u_i - x_i)^2 + (gamma2/s) * ||u||_1 + (gamma2*s) * ||u||_2
```

Define `a = soft(H*x, gamma2/s)`. When `||a|| <= gamma2*s`, return exact zeros. Otherwise find the positive root of `||a/(H*r+gamma2*s)|| = 1` by 28 bisections and return `a*r/(H*r+gamma2*s)`. This solves a diagonal proximal subproblem to numerical precision. Delaying the step to the epoch boundary approximates regularization over the intervening minibatches.

Use γ₁ = 10⁻⁶, γ₂ = 10⁻⁵ and φ = 2. Task-only removes γ₂ and feature-only removes γ₁. The primary Table A1 interpretation uses `s = phi**l`, starting from layer 1. The sensitivity study starts from 0 as in the original demo while keeping the corrected axes and norms. The layer offset changes the balance of all four penalties. Both studies report every arm.

| Starting exponent | Arm | Zero hidden rows, % | Zero weights, % | Network r | Neuron r |
|---|---|---|---|---|---|
| 1 | Full | 2.97 / 34.80 / 39.54 | 42.53 / 40.07 / 44.72 | .376 / .282 / .216 | .410 / .336 / .307 |
| 1 | Feature | 4.11 / 33.71 / 36.91 | 44.28 / 41.45 / 47.36 | .344 / .099 / .052 | .369 / .172 / .100 |
| 1 | Task | 0 / 0 / 0 | 0 / 0 / 0 | .781 / .747 / .758 | .789 / .802 / .783 |
| 0 | Full | 6.57 / 29.89 / 33.03 | 52.58 / 47.14 / 45.43 | .328 / .169 / .127 | .362 / .296 / .230 |
| 0 | Feature | 6.40 / 30.06 / 30.63 | 53.10 / 48.97 / 44.41 | .313 / .107 / .062 | .343 / .225 / .116 |
| 0 | Task | 0 / 0 / 0 | 0 / 0 / 0 | .766 / .645 / .606 | .774 / .736 / .653 |

Each triplet runs from the first to the third hidden layer. No reporting threshold is applied. Zero rows have all incoming weights zero, excluding bias. Unlike the compressed predictive models, these structural runs can retain a constant output from such rows. Total weight sparsity includes all entries in zero rows. The supplementary active-row statistic excludes them. Pearson correlations use distinct task pairs for whole flattened layers or all aligned neurons, excluding undefined correlations from constant vectors. Counts are preserved for each layer. The paper illustrates a selected neuron, so the neuron average addresses a different question.

For the full model the strict increase in neuron sparsity holds on 4/5 splits in both studies. Total weight sparsity strictly decreases on 1/5 primary and 3/5 sensitivity splits. Its mean decreases monotonically only with exponent 0. Neuron correlations decrease on 4/5 and 5/5 splits. Network correlations never strictly increase across all three layers in either study. Task penalties raise both mean correlations relative to feature-only in every layer. The data support some effects of regularization and do not establish the full set of directional claims. Primary test ACC/AUC means are .9102/.9101 (full), .9098/.9084 (feature) and .9106/.9110 (task), so the full model does not consistently lead the controls on predictive metrics either.

See the [layer summaries](../results/v2_deep_structure_summary.csv), [strict trend counts](../results/v2_deep_structure_trends.csv), [primary records](../results/v2_deep_structure_1.jsonl) and [sensitivity records](../results/v2_deep_structure_0.jsonl). To save time during development, dense checkpoints were cached between training and selection. End-to-end reruns of seed 3101 on both MNIST and SSD reproduced all stored fields except elapsed times.
