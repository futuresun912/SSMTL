# COVER · Prediction and layer structure on the same network

[Fit](v8_cover.py) · [Regional map](v8_terrain.py) · [One-batch acquisition](V8_ACTIVE.md) · [Optional restarts](v8_stable.py) · [Audit](v8_audit.py)

## Scope

The main comparison uses the same 400 natural-prevalence test cases within each seed across four training designs. The evaluator uses class information for stratification. Validation and test cases are excluded from candidate pools. Natural sampling uses 1,200 training rows, with only five examples of the rarest class. Each holdout has two examples of that class. The one-batch designs take 1,200 or 1,600 labels from 24,000 candidates selected by features alone. The 1,600 design spends the 400-label validation allowance on extra training labels and leaves the validation set unused. The fourth design uses class labels for the entire candidate frame, a square-root allocation based on class counts, and validation counts for the prior correction.

We explored settings for local votes, the discriminant and the kernel model on development validation data, including seeds 12201–12212. The [selected configuration replay](../results/v8_cover_natural_dev.jsonl) covers 12201–12224. The [separate initialization study](V8_DEPTH.md) uses the V7 input map and different coordinate scales. No test scores enter either fitting function or the restart rule. Rows can recur across seeds.

## Model

1. Form four neighborhood votes within each wilderness region. Three use scaled Euclidean distances and one uses Manhattan distance. A categorical soil mismatch contributes to distance. Each vote uses .0001 times the estimated class prior as pseudo-counts. Self-distances are excluded during fitting.
2. Standardize nine physical variables, including elevation relative to water. Compute class-specific Student t scores with nine degrees of freedom, halve the off-diagonal sample covariances and add .04 to the diagonal. Use smoothed wilderness and soil frequencies. Subtract each training row's contributions to its class count, sum, second moment and category frequencies for its own score.
3. Fit regional kernel ridge with an exponential distance kernel and diagonal regularization .06. From the inverse triangular Cholesky factor compute inverse diagonal entries by column norms and apply it and its transpose to the seven targets. This gives the leave-one-out response through the usual residual identity. [Tests](../tests/test_v8_cover.py) compare it with explicit deletion solves. An unseen wilderness uses prior votes and zero ridge response.
4. Combine .45 times log mean Euclidean vote, .40 times log Manhattan vote, .23 times the t score and 1.2 times ridge response. Multiply by .75 and apply softmax for the teacher. Four votes, teacher probabilities and normalized ridge scores give six evidence channels with seven transformations each. Append 12 context coordinates scaled by .25 to obtain 54 inputs per task. Raw label evidence excludes the training row's own label. Standardization still couples training rows. Test queries never fit any transform.
5. Train seven task networks of widths 54–50–50–25–1 using weighted binary cross-entropy with .3 hard and .7 soft labels. [Initialization](v8_depth.py) shares orthogonal directions with separate task gains. Apply weight scales 19, 6.2, .90 and the reciprocal of their product. Scale biases cumulatively to preserve initial outputs. Scaling changes the effect of regularization. A separate generator shuffles minibatches. The last iterate supplies every reported network score.
6. At layer ℓ starting at 1, let s = 2^ℓ. Use 10⁻⁶/s on pairwise task Frobenius distances, 10⁻⁶s on corresponding neuron distances, 10⁻⁵s on row norms and 10⁻⁵/s on entry magnitudes. Biases are free of regularization. [BlockAdam](../ssmtl/blocks.py) averages second moments across tasks and input coordinates for each neuron in the first two layers, then within each incoming row. The feature proximal update creates exact zeros. No mask or additional direction term enforces the trends.
7. Correct logits for the positive class weights, apply log-sigmoid and optional prior correction, then normalize across classes. Binary ACC uses the .5 threshold for each task. AUC averages seven task AUCs. Pooled AUC, teacher scores and unadjusted logits are diagnostics only. The inference API requires the fitted reference data.

## Fixed 14 epochs, 20 draws per design

[Summary](../results/v8_cover_summary.csv) · [Paired changes](../results/v8_paired.csv). Seeds 13101–13120. Each comparison uses corresponding V7 fits with a fixed initialization, 16 epochs and layer-specific coefficients. V8 varies initialization by seed and uses the geometric penalties in Figures 4–5. The V7 results for the 1,200-label acquired design are in the [sampler archive](../results/v8_active.jsonl).

| Design | V7 AUC | V8 binary ACC | V8 macro AUC ± SD | Top-1 | Four trends | Both scores | Both and all four |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Natural](../results/v8_cover_natural.jsonl) | .94292 | .93098 | .94408 ± .00845 | .75825 | 18/20 | 1/20 | 1/20 |
| [Acquire 1,200](../results/v8_cover_active.jsonl) | .94895 | .93273 | .94850 ± .00896 | .76525 | 18/20 | 2/20 | 2/20 |
| [Acquire 1,600](../results/v8_cover_budget1600.jsonl) | .95411 | .93684 | .95388 ± .00837 | .77750 | 0/20 | 10/20 | 0/20 |
| [Labeled frame](../results/v8_cover_classmed.jsonl) | .96207 | .93943 | .96176 ± .00785 | .78763 | 16/20 | 15/20 | 11/20 |

Both scores means ACC ≥ .8904 and macro AUC ≥ .9566 in the same fit. The fixed-start V7 trend counts are 20, 20, 5 and 20 in table order. V8 has higher natural mean AUC, though the teacher alone averages .94529. Pooled natural AUC of .96755 answers a different question. For 1,600 rows the 14 epochs give 98 updates, up from 70. Mean zero-row fractions of 3.94%, 16.70% and 10.60% fail the final transition.

A zero neuron has an entirely zero incoming weight row, regardless of bias. Entry sparsity includes those rows. Network correlation is mean pairwise Pearson r over flattened task weights. We average neuron correlation over valid corresponding rows and task pairs, whereas the figure illustrates one selected neuron. Each trend must hold strictly across both adjacent hidden-layer pairs.

| Natural, 20 single fits | Layer 1 | Layer 2 | Layer 3 | Strict |
|---|---:|---:|---:|---:|
| Zero rows ↑ | 0.23% | 3.97% | 8.69% | 18/20 |
| Zero entries ↓ | 27.91% | 15.13% | 9.50% | 20/20 |
| Network r ↑ | .437 | .607 | .672 | 20/20 |
| Neuron r ↓ | .944 | .895 | .737 | 20/20 |

## Follow-up with 70 updates and bounded restarts

Seeds 13301–13320. We evaluated this follow-up separately after observing the main study. Use 14 epochs at 1,200 and 10 at 1,600. Reuse the fitted training map. If needed, advance the initialization and shuffle seeds by 100,000 per attempt up to five total fits. Keep the earliest fit with the most strict trends. Stop on the first four-trend fit. Score the first and selected networks only after deciding. We store all attempted layer statistics and the selected index, including the unsuccessful sequence.

| Design | First → selected AUC | First → selected trends | Selected ACC | All six jointly | Total network fits |
|---|---:|---:|---:|---:|---:|
| Natural | .94429 → .94425 | 13 → 20 | .93111 | 0/20 | 29 |
| Acquire 1,200 | .95037 → .95038 | 15 → 20 | .93114 | 5/20 | 25 |
| Acquire 1,600 | .95445 → .95444 | 17 → 19 | .93500 | 6/20 | 26 |
| Labeled frame | .96182 → .96173 | 13 → 20 | .93855 | 17/20 | 33 |

[Ordinary and labeled-frame results](../results/v8_stable_summary.csv) · [Acquisition results](../results/v8_acquired_summary.csv). Selection explicitly favors structure. Compare first and selected on these same draws to quantify selection. The change from the main study includes different split seeds and, at 1,600, fewer updates. First fits are available even when a later model was selected. All timing claims in [the speed study](V8_FAST.md) use one network fit.
