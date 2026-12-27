# COVER with task-aligned terrain evidence

This is a representation extension to SSMTLt. Each of the seven binary MLPs sees 54 channels, arranged so that the same input position estimates the same kind of evidence for that task's class. The four Table 1 penalties act on the seven sets of trainable weights. This design uses labeled training prototypes, extra kernel calculations and different views of each example, so any gain over the original network also reflects the change of inputs.

## Design

The fixed evaluation seeds are 6101–6110. As in [V3](V3_DEEP.md), draw 2,000 examples at natural prevalence and split into 1,200 training, 400 validation and 400 test examples. All variants use the same samples and class counts within a seed. Repeated samples may overlap across seeds. There are about five training examples of the rarest class in each draw. The original MAT sample indices are unavailable.

### Building 54 channels

All methods below exclude a training example from its own label evidence by row identity, including when another row has exactly the same features. Validation and test examples never serve as labeled references. Fit the input scaling on training rows only. For class t and sample i the first 42 channels are as follows.

- Four terrain metrics each give the log of one plus the nearest class distance, log kernel mass, local class probability, log probability and square root probability. The weight attached to each training reference at distance d is (1+d/260)⁻⁴. Probability divides the class mass by the total across classes. The seven task views have the same channel order. [SCALES](v4_cover.py) defines all weights on the nine numeric variables and two categorical blocks. One-hot squared distance is exactly zero or twice the squared scale.
- Under the first two metrics, kernel ridge regression uses the exponential kernel exp(−d/1700) and diagonal loading .09. Each adds the class prediction r, asinh(10r) and its softmax score across classes at inverse temperature 4. For A = (K+.09I)⁻¹, the leave-one-out prediction at i is the sum over j ≠ i of −Aᵢⱼ Yⱼ / Aᵢᵢ. Computing all training responses takes one factorization per metric. The code explicitly zeros the diagonal of this linear map before multiplying by labels. The tests compare this shortcut with removing each reference and recomputing the solution.
- Three Gaussian kernels use the eight scaled physical variables in [BANDS](v4_cover.py). Each adds log mass, log probability, square root probability and probability. Two categorical predictors, wilderness and soil, each add the log and square root of the local class proportion with .3 pseudocounts per class.
- Each evidence coordinate is standardized within its task and clipped at ±5. The final 12 channels are shared raw terrain context, standardized and scaled by .4. They contain elevation, slope, horizontal and vertical hydrology, road and fire distances, sine and cosine of aspect and four wilderness indicators.

The kernel ridge component uses quadratic storage and cubic setup time in training count. This experiment targets the 1,200-reference budget. Prediction requires the training features and fitted reference statistics. The reusable map below caches the two coefficient matrices and processes queries in chunks. Sparsity in the MLP does not eliminate this cost.

### Fit and evaluation

Development explored terrain metrics, kernel and tree-based predictors, class-specific views, initialization and regularization on training and validation only, using 7101–7105. At γ₁ = 10⁻⁴, mean validation macro AUC on these five draws was .93916 for γ₂ = 10⁻⁵ and .93872 for γ₂ = 10⁻⁴. The latter produced substantially more exact zeros and was fixed before evaluating 6101–6110. No tree model enters the final representation.

The seven 54→50→50→25→1 LeakyReLU MLPs start from identical copies with separate trainable parameters. The optimizer is [GroupAdam](../ssmtl/deep.py) with learning rate .003 and batch size 128. Both task terms enter backpropagation. The two feature penalties use the joint sparse-group proximal step after each minibatch. φ = 2, with exponents beginning at one. No additional pruning, reconstruction or imposed layer order enters the new models.

Use the square root of the training negative-to-positive count ratio for each task's positive weight. Subtract its logarithm from the logit, apply sigmoid, and normalize the seven probabilities to sum to one. As in V2, the score is log of twice the resulting probability so that zero corresponds to probability .5. Check validation macro AUC every four epochs up to 40, with 12-epoch patience and earliest maximum as the selection rule. Every test score and all structural measurements for a model use that same checkpoint. Raw logits are logged separately.

Controls remove task differences, both selection terms, or all four terms while matching the feature map, initialization, batch order and checkpoint rule. A direct density control averages the four inverse-power class probabilities. We also rerun the [V2 paired procedure](V2_COVER.md) with its original terrain map, optimizer, calibration, checkpoint and support selection. This is a whole-pipeline comparison. Its independently sampled task initialization and post-fit support guards differ from the new method.

## Paired results

Means of ten draws are listed below. ACC and AUC average the seven binary tasks. The top-1 column uses the single most likely class. Pooled zero percentages count all hidden input vectors or all hidden weights, including weights inside zero vectors. The final output and biases are excluded. Only V2 uses extra support selection.

| Variant | ACC | AUC | Top-1 | Zero neurons | Zero weights | Full model wins on AUC |
|---|---:|---:|---:|---:|---:|---:|
| Full | .93118 | .93395 | .76000 | 43.77% | 52.99% | — |
| Feature only | .93161 | .93564 | .76000 | 37.29% | 46.25% | 7/10 |
| Task only | .93086 | .93316 | .75675 | 0 | 0 | 5/10 |
| No penalties | .93164 | .93788 | .76025 | 0 | 0 | 6/10 |
| Direct density | .92514 | .93830 | .73825 | — | — | 6/10 |
| V2 paired | .92693 | .93178 | .74425 | 19.04% | 34.06% | 9/10 |

The full model improves over paired V2 on 9/10 ACC, 9/10 AUC and 10/10 top-1 comparisons. Its ACC (.93118 ± .00587) exceeds the .8904 target. Its AUC (.93395 ± .01733) falls short of .9566. Here ± denotes sample SD across draws. Its uncalibrated ACC and AUC are .91636 and .93365. The simpler density control and unregularized network have higher mean AUC. We cannot attribute all predictive gains to GenGL or establish broad superiority.

Class imbalance makes the AUC comparison fragile. Each training split has class counts [437, 585, 74, 5, 20, 36, 43]. In split 6107, fourth-class AUC is .51508 versus .94975 for V2, and overall AUC is .89024 versus .94728. The split remains in all summaries. Median full-model AUC is .93773 and the median paired change from V2 is +.00676.

### Structure of the selected full models

| Statistic | Hidden 1 | Hidden 2 | Hidden 3 | Strict order matches |
|---|---:|---:|---:|---:|
| Neuron zeros ↑ | 32.17% | 53.20% | 48.11% | 4/10 |
| Weight zeros ↓ | 43.53% | 62.55% | 54.30% | 0/10 |
| Network Pearson r ↑ | .84515 | .99896 | .99941 | 8/10 |
| Neuron Pearson r ↓ | .86214 | .99664 | .99549 | 0/10 |

The learned support is strongly sparse, with zero groups and entries arising directly from the prox. A zero incoming vector can retain a constant bias. Correlations exclude zero-variance vectors. The common initialization and aligned views make high correlations easier. Even without any penalties, network correlation increases on 10/10 draws. This limits causal interpretation. No evidence here establishes all four directional claims simultaneously.

On this shared CPU host, mean feature construction time (including held-out queries) was 1.31 seconds and mean full training time was 2.41 seconds, including the validation checks. V2's measured fit plus preprocessing and support selection averaged 2.47 seconds. The new representation has a cost. The density control reuses a subset of the full features and was not timed in isolation.

## Reuse with new queries

Prepare the reference set once. Keep the returned training views for fitting. They exclude each training row from its own class evidence. The `transform` method treats all input rows as external queries, even when their feature values duplicate training rows.

```python
from experiments.v4_cover import TerrainMap

mapper = TerrainMap()
train_views, train_kde = mapper.fit_transform(train_x, train_y)
val_views, val_kde = mapper.transform(val_x)
test_views, test_kde = mapper.transform(test_x, chunk_size=256)
```

The outputs have shapes [7, samples, 54] for the task-specific neural inputs and [samples, 7] for the independent density control. The cache stores reference projections, class counts, targets, two sets of kernel ridge coefficients and training-only scaling statistics. Future queries avoid the two linear solves and all training-to-training distances. For a fixed set of features and classes, the persistent cache grows linearly in training count. The largest temporary query matrices scale with chunk size times training count. Initial fitting still uses the original quadratic storage.

### Repeated query benchmark

Each timing below uses 1,200 training references and 400 test feature vectors, without test labels. The one-shot call constructs the training map and query features on every call. The cached call only computes query features after one training-only setup. Both paths return the same float32 query features and density probabilities on all three draws. A separate comparison to the archived pre-cache implementation also checked training, validation and test features. The benchmark reports single-thread wall times in milliseconds, rotating the two orders and taking the median over three calls per method after an untimed equivalence check.

| Seed | Setup once | Recompute training and queries | Cached queries | Ratio |
|---|---:|---:|---:|---:|
| 6101 | 781.95 | 832.81 | 66.42 | 12.54× |
| 6102 | 645.67 | 780.68 | 70.80 | 11.03× |
| 6103 | 647.06 | 769.68 | 70.82 | 10.87× |

The [timing records](../results/v4_terrain_speed.csv) include process CPU times and maximum errors. The ratios exclude setup, neural network training and forward passes. They measure the saving for repeated query batches relative to rebuilding the map. They cannot be applied to the original joint train/validation/test call, which already fits the training map only once.

## Reproduction

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v4_cover --data-dir data --out rerun
python -m experiments.v4_cover_summary --out rerun
python -m experiments.v4_terrain_speed --data-dir data --out rerun
python -m unittest tests.test_v4_cover -v
```

The [per-split file](../results/v4_cover.jsonl) includes each selected checkpoint, its validation history for the four matched MLP variants, raw scores, task AUCs, hidden-layer diagnostics and timings. The [summary](../results/v4_cover_summary.csv) requires all 60 records, verifies the validation selection and computes sample SD and paired comparisons. For a quick run add `--seeds 6101` to the training command and skip the summary.
