# COVER with training-only terrain prototypes

This extension keeps the 54→50→50→25→1 architecture for each of seven independent tasks and the four SSMTLt penalties. It replaces the predictor representation. It requires labeled training prototypes at inference and therefore incurs extra memory and query cost. Improvements cannot be attributed to the regularizer in isolation.

## Reproduction

Use the project root. Each design is a separate file, so a single training design can also be run using `--design paired`, `--design balanced` or `--design extra`. The summary checks all three files.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large cover
python -m experiments.v2_cover --out rerun
python -m experiments.v2_cover_summary --out rerun
python -m experiments.v2_cover_control --out rerun
python -m experiments.v2_cover_calibration --out rerun
python -m unittest discover -s tests -p 'test_v2_cover.py'
```

## Three distinct designs

Every seed reuses the standard stratified sampling and 60/20/20 split construction. Validation and test indices are identical across designs, with 400 observations in each. Seeds 2023–2032 match the earlier experiment, while seeds 3101–3110 provide a fresh series. Repeated subsets may share rows. Preliminary terrain scales and model choices were inspected on separate development seeds 100–104, using validation performance only.

| Design | Training rows | Meaning |
|---|---:|---|
| paired | 1,200 | The exact original training indices and class frequencies. This is the same-budget comparison. |
| balanced | 1,200 | Sample 172, 172, 172, 171, 171, 171 and 171 rows by class, uniformly without replacement outside the validation and test sets. The original training indices change. This requires access to labels for stratified sampling. |
| extra | 6,000 | Keep the original 1,200 and add 4,800 rows uniformly without replacement from outside the original 2,000. This measures additional data requirements. |

Only the paired design is used to judge progress on the original budget and indices. Neither sensitivity experiment can be counted as a reproduction of Table 4.

## Predictor construction

Each class defines a set of training prototypes under two weighted Euclidean metrics on Covertype terrain attributes. The implementation uses separate SciPy k-d trees for the classes. Each training sample is excluded from its own distance calculation by row identity, even if features tie. Validation and test rows are queries only. No original row position, sequence relation, or holdout label enters terrain features.

| Attribute | Scale A | Scale B |
|---|---:|---:|
| Elevation | 10 | 5 |
| Horizontal distance to hydrology | 2 | 1 |
| Vertical distance to hydrology | 3 | 2 |
| Distance to roads / fire points | 1 | 1 |
| Morning, midday and afternoon hillshade | 3 | 1 |
| Slope | 10 | 2 |
| Wilderness dummy columns | 1,000 | 1,600 |
| Soil dummy columns | 400 | 100 |

For each metric, take the seven distances d, set z = log(1 + d), then concatenate z, z − min(z), and softmax(−4z). These 42 features are supplemented with elevation, slope, both hydrological distances, road and fire distances, sine and cosine of aspect, and the four wilderness indicators. Fit z-score statistics only on the training rows. Clip transformed values at ±4 and scale the 12 physical features by 0.4. Absolute and relative distances provide the learner with local evidence while retaining elevation and terrain context.

## Training, selection and scoring

- GroupAdam has learning rate 0.003, γ₁ = 10⁻⁶, γ₂ = 10⁻⁵ and φ = 2. The two pair terms use gradients and the two feature terms use a sparse-group proximal step. The mean binary cross-entropy uses positive weights equal to the square root of the negative-to-positive training count ratio. Batch size is 128 at 1,200 rows and 512 in the extra-data run.
- Score each class by subtracting the log positive weight from its logit, applying sigmoid, and normalizing the seven probabilities to sum to one. The balanced experiment additionally weights the probabilities by the validation-to-training class count ratio to adjust the prior. Test frequencies are never used. The log of twice this final probability has a zero boundary at 0.5.
- Choose a checkpoint by validation AUC + 0.25 × validation binary accuracy every four epochs, up to 60 epochs, with 16-epoch patience. All reported test metrics come from the same selected model.
- The post-fit support path tries 11 fixed strengths. In hidden layer l, compute absolute weights minus t / 2ˡ, clipped at zero. Keep only entries that remain positive and whose row norm after this subtraction exceeds t × 2ˡ. Restore retained weights to their fitted magnitudes. The cumulative masks are nested. Choose the strongest feasible candidate that loses at most 0.001 in each validation metric, falling back to the original fitted model when necessary. Zero rows count all-zero incoming weight vectors, excluding biases. No physical inference acceleration is claimed.
- Report macro one-vs-rest AUC, macro one-vs-rest binary accuracy and separate multiclass top-1 accuracy. For the same final weights, raw uncalibrated test metrics are included as diagnostics. Every record also includes scores before post-fit support selection. These alternatives are never selected by test score.

The per-seed JSON Lines records include the class counts, chosen strength, validation metrics, per-class test AUCs, timing and structural diagnostics. The summary aggregates sparsity across hidden layers, weighted by their corresponding neuron or weight counts. The layer CSV reports both pre-projection and final diagnostics. Pearson correlations exclude undefined constant vectors. Timing includes sampling, feature transforms, fitting and support selection on a shared CPU host. It excludes test evaluation.


## Observed performance

The following scores are averages of the final, validation-guarded sparse predictors. The first two columns of scores use seeds 2023–2032. The final two use seeds 3101–3110. The paper reports ACC 0.8904 and macro AUC 0.9566.

| Training design | ACC | AUC | Fresh ACC | Fresh AUC |
|---|---:|---:|---:|---:|
| Paired 1,200 | 0.92575 | 0.93536 | 0.92411 | 0.93312 |
| Balanced 1,200 | 0.91779 | 0.94231 | 0.92132 | 0.94384 |
| Additional training data, 6,000 total | 0.95214 | 0.96790 | 0.95196 | 0.97236 |

Among these three training designs, only the higher-data setting exceeds the paper's AUC. The matched models have exact hidden weight zero fractions of 40.00% and 33.97%, respectively. The fractions of all-zero incoming vectors are 23.90% and 18.47%. In both series these vectors become more frequent across the hidden layers, while total weight sparsity also rises. This does not reproduce the paper's reported decrease in weight sparsity. The original predictive AUCs before the extra support projection were 0.93555 and 0.93337.

## Paired diagnostics

The prototype control averages the two softmax(−4z) probability vectors that enter the feature map. It uses the identical training and test indices and no learned network. Per-seed differences are in `v2_cover_control.csv`. The full estimator improves AUC over the prototype control on 10/10 earlier splits and 7/10 fresh splits. This comparison includes the effects of additional terrain features, the neural learner, regularization and calibration together.

The normalization check reruns each paired fit and verifies that the validation checkpoint, support strength and all three selected test scores match the original record to within 10⁻⁹. It then compares alternative scoring rules for that same model in `v2_cover_calibration.csv`. The two softmax diagnostics apply softmax directly across the seven task logits, optionally subtracting the log positive weights first. None of these diagnostics changes model selection or headline scores.

| Scoring method | ACC | AUC | Fresh ACC | Fresh AUC |
|---|---:|---:|---:|---:|
| Prototype control | 0.92032 | 0.92413 | 0.91971 | 0.92906 |
| Independent task logits | 0.91261 | 0.93433 | 0.91318 | 0.93242 |
| Softmax of logits | 0.92454 | 0.93466 | 0.92279 | 0.93283 |
| Softmax of corrected logits | 0.92639 | 0.93387 | 0.92407 | 0.93260 |
| Selected normalized corrected sigmoids | 0.92575 | 0.93536 | 0.92411 | 0.93312 |

Cross-class normalization has a larger effect on binary accuracy than on ranking. No tested scoring rule closes the AUC gap at the original budget. Multiclass top-1 accuracy of the selected estimator is 0.73975 and 0.73150 in the two series.

## Separate extension with explicit depth constraints

`v2_ordered.py` starts from the fitted COVER model before post-fit support selection. It imposes two sparsity orderings across the three hidden layers. This experiment tests whether they are compatible with good predictions. The resulting orderings are design constraints and provide no evidence that the original penalties produce them spontaneously. No inter-task correlation criterion enters selection.

Run the following commands after preparing COVER as above.

```bash
python -m experiments.v2_ordered --out rerun
python -m unittest discover -s tests -p 'test_v2_ordered.py'
```

The experiment uses both ten-seed series. The paired and extra splits match those described above. The third design, uniform, draws a new set of 2,000 rows with nearly equal class counts (286 for each of the first five classes, 285 for each of the last two) and stratifies all three partitions. This preserves sample size while changing both training and evaluation distributions. It differs from the earlier balanced design, which only resamples training rows. Scores on the uniform evaluation population cannot establish the same performance on the original population.

### Mask construction and reconstruction

1. Pool units across all tasks within each hidden layer. Traverse the layers from input to output, ranking neurons by their training activation standard deviation times the norm of the outgoing weight vector. Remove the least salient units and their outgoing edges. Require at least (5%, 20%, 32%) × strength of incoming vectors to be zero, and a minimum increase of one percentage point from the previous layer. Existing zeros are preserved.
2. Traverse hidden layers in reverse. Target at least (42%, 36%, 30%) × strength overall weight sparsity in input-to-output order, with each earlier layer at least two percentage points sparser than the next. Preserve one connection for every surviving unit. Remove remaining entries in ascending order of absolute value times training input standard deviation.
3. Reconstruct layer by layer using the original model's preactivations on training rows as targets. For each surviving unit, solve a masked least-squares problem with a free bias and a quadratic penalty of 0.001 on deviations from the original weights. Zero the biases of removed units. Refit the output on the retained final hidden units.
4. Try strengths from 1.5 to 0 in steps of 0.25, stopping at the first model that meets both strict orderings and loses no more than 0.002 in each validation metric relative to the unprojected model. Strength zero still enforces the minimum gaps. If this path fails, repeat it ranking individual entries by absolute value alone. If both paths fail, report the unprojected model with a null strength. The fallback ranking was added after the first validation-only pass found an infeasible split. Only one fit needed that ranking. No test scores entered the selection rule.
5. Build smaller dense subnets by removing zero or disconnected neurons. Verify their logits on 64 training rows against the masked model. The maximum absolute difference across all 60 runs was 0.00000763. Parameter reductions refer only to the neural networks and exclude prototype memory and feature computation.

### Ordered results

Each row averages ten runs. All 60 runs satisfied the validation guards and both strict orderings. Percentages in the last two columns count exact zeros across the tasks in each hidden layer, in input-to-output order, before physically removing units.

| Design | Series | ACC | AUC | Top-1 | Fewer network parameters | Zero incoming vectors (%) | Zero weights (%) |
|---|---|---:|---:|---:|---:|---|---|
| Paired | 2023–2032 | 0.92700 | 0.93446 | 0.74100 | 28.25% | 7.20 / 29.31 / 45.09 | 64.98 / 62.97 / 60.97 |
| Paired | 3101–3110 | 0.92429 | 0.93311 | 0.73375 | 29.40% | 7.57 / 29.77 / 47.20 | 66.75 / 64.75 / 62.75 |
| Uniform | 2023–2032 | 0.93357 | 0.96309 | 0.76200 | 27.56% | 7.03 / 28.00 / 44.00 | 63.43 / 61.43 / 59.43 |
| Uniform | 3101–3110 | 0.92996 | 0.96128 | 0.74900 | 27.29% | 7.03 / 27.71 / 44.00 | 63.13 / 61.13 / 59.13 |
| Extra | 2023–2032 | 0.95318 | 0.96776 | 0.83350 | 30.95% | 7.60 / 31.77 / 47.20 | 67.90 / 65.90 / 63.90 |
| Extra | 3101–3110 | 0.95175 | 0.97221 | 0.83000 | 29.87% | 7.71 / 30.60 / 48.00 | 67.89 / 65.89 / 63.89 |

The fresh uniform fits illustrate the remaining uncertainty in the correlation claims. Mean network correlations were 0.00321, 0.00678 and 0.00494. Mean corresponding-unit correlations were 0.00352, 0.01000 and 0.00925. Neither series is monotonic across depth. Per-run records in `v2_ordered.jsonl` include the unprojected and selected sparsity, correlations, model sizes and held-out scores.
