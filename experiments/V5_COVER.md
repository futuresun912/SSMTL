# COVER prediction with task-specific features

[Results by arm](../results/v5_deep_summary.csv) report one-vs-rest ACC, the arithmetic mean of the seven binary AUCs and multiclass top-1 accuracy. The seven classifiers use independent 54 → 50 → 50 → 25 → 1 weights, LeakyReLU hidden activations and minibatch GenGL. All metrics and hidden-layer diagnostics for one record come from one fit. The [raw-input depth study](V5_STRUCTURE.md) uses a different model.

## Sampling and evaluation

Use seeds 8101–8110 and the [natural stratified split](deep.py) of 2,000 observations, with 1,200 for fitting and 400 each for validation and testing. Compare [V4 on these same draws](../results/v5_cover_v4.jsonl) and [V5](../results/v5_cover_natural.jsonl). In the second design, keep validation and test indices unchanged and reallocate the 1,200 training seats. Take the square root of each original training count, rescale to 1,200, round to nearest and assign the remainder to the most common class. Draw without replacement within class from the public pool after excluding both holdouts. This requires a labeled sampling frame. Original training counts (437, 585, 74, 5, 20, 36, 43) become (344, 397, 141, 37, 74, 99, 108). The natural arm and the alternative can share training rows.

| Training design | Fitted rows | ACC | Macro AUC ± SD | AUC ≥ .9566 | Top-1 |
|---|---:|---:|---:|---:|---:|
| Natural, V4 replay | 1,200 | .93146 | .94320 ± .00965 | 1/10 | .75900 |
| Natural, V5 | 1,200 | .93246 | .94067 ± .00869 | 0/10 | .76450 |
| Natural, V5 refit | 1,600 | .93736 | .94956 ± .01042 | 3/10 | .78125 |
| [Square root](../results/v5_cover_sqrt.jsonl) | 1,200 | .93236 | .95317 ± .00798 | 3/10 | .76375 |
| Square root, refit | 1,600 | .93761 | .95854 ± .00721 | 6/10 | .78300 |
| [Additional draws](../results/v5_cover_sqrt_extra.jsonl), square root | 1,200 | .93175 | .95517 ± .00598 | 4/10 | .76100 |
| Additional draws, square root, refit | 1,600 | .93632 | .95924 ± .00576 | 5/10 | .77825 |

Extra draws use frozen settings and seeds 8111–8120 from the same public population. Repetitions can share data. Test AUC declines from V4 in the primary comparison, while ACC and top-1 increase. The mean clears the AUC threshold only with both interventions. Neither the printed target nor the baseline ranking establishes statistical significance.

## Training-only representation

The [transform](v5_cover.py) constructs a view per binary task with the same channel definitions. It uses six class-probability sources. Query rows are never reference rows.

- For three sets of distance scales in `SCALES`, use the [terrain metric](v4_cover.py), including wilderness and soil blocks. Sum (1 + d/600)⁻⁶ over examples of each class and divide by the total. Exclude each training row's own contribution.
- Fit bootstrap ExtraTrees and RandomForest classifiers with 128 trees each, half of the features per split and a single thread. Use out-of-bag training predictions and all trees for query points.
- For the first terrain metric use kernel ridge with exp(−d/2100) and .07 diagonal loading. Compute leave-one-out training predictions via the inverse matrix and apply softmax to five times the seven responses.

For each probability p include p, √p, log(p + .00001), log(1 − p + .00001), p minus the largest class response, p/(p + .08) and p². Standardize on training observations per task and clip at ±5. Append 12 standardized V4 context channels scaled by .35. The resulting features incorporate other supervised learners. A zero weight in this space does not identify a redundant raw feature.

The fixed prediction control averages the first five sources, excluding kernel ridge. On the primary draws it obtains macro AUC .94371. V5 with both task and both feature terms improves over the same unregularized network (.93275), but the fixed predictor and V4 both score higher. The joint effect of engineering the representation, calibration and extra refitting cannot be attributed to GenGL alone.

## Fitting and scoring

Pilot validation draws 8301–8310 informed the terrain, tree and sampling choices. The archived [development comparison](../results/v5_cover_dev.csv) uses 8301–8306, two strength pairs and prior powers 0, .5 and 1. The main choice is γ₁ = γ₂ = .0001, φ = 2. A common initialization is copied once and task parameters can diverge. Use positive weights √(negatives/positives) in binary cross-entropy, learning rate .003 and batches of 128. The [direct task subgradient](../ssmtl/gengl_torch.py) is added after backpropagation. GroupAdam uses a neuron-wise second moment and a joint sparse-group prox after every minibatch.

Keep the earliest maximum of validation macro AUC, measured every four epochs up to 24, stopping after 12 epochs without improvement. At scoring time subtract the log positive weight from the logits and apply sigmoid. In the square-root arm multiply the resulting probabilities by the ratio of validation to fitted class proportions. This adjustment uses validation counts and is applied after choosing the epoch. Normalize across classes and use log(2p) as each score. We archive raw and pooled alternatives separately.

The exploratory refit rebuilds the representation and classifier on the union of training and validation data from scratch. It uses the chosen epoch count without checking test performance during fitting. The class correction uses the new fitting counts. This enlarges the final labeled training set even though the total count and test rows stay fixed.

## Joint evaluation of structure and prediction

The [joint experiment](v5_joint.py) measures both on the same weights. It uses the square-root allocation, class-weighted loss, validation-frequency correction and trained feature map described above. Each final fit pools training and validation after fixing the configuration on development splits. The [raw-input study](V5_STRUCTURE.md) supplies the optimizer, hidden-layer initialization, biases and rates. Copy the initial output weight vector to all tasks as well. All tasks can diverge. At each of 16 epochs there are five updates (batch 256 with a shorter last batch in development, 320 in final training). There is no checkpoint search, parameter projection or sorting by layer.

The paired control sets direction sharing to zero. In both arms, coefficients are layer-specific multiples of 10⁻⁶. These are calibrated coefficients for a modified representation. They depart from the original geometric schedule.

| Layer | Network | Neuron | Row | Entry | Direction |
|---|---:|---:|---:|---:|---:|
| Hidden 1 | .5 | 2 | 5 | 50 | 1000 |
| Hidden 2 | .75 | 12 | 52 | 9 | 205 |
| Hidden 3 | 40 | 36 | 190 | 1.25 | 0 |
| Output | .0625 | 16 | 160 | .625 | 0 |

Development used seeds 8701–8704 and inspected validation AUC and all four structural trends. Pilots varied gains, head sharing, strengths and duration. We archive the chosen setting and its four-term control, including the initial correlations. The primary joint check uses 20 further draws (8801–8820). A subsequent paired replay on the earlier prediction draws (8101–8120) allows a direct comparison to the predictive model. These earlier test scores were already known. Both blocks use identical frozen settings.

We also [checked calibration](../results/v5_calibration.csv) after the joint check. Across 12 different validation samples (8901–8912), take the logits corrected for positive weight, divide by temperature, apply sigmoid or exponentiation, then apply the same class-prior correction and normalization. Of 17 settings the existing sigmoid at temperature one gave the highest mean validation macro AUC (.95456) and lowest mean negative log likelihood (.56180). This exploratory analysis used validation class frequencies, which are part of the correction. We left scoring unchanged.

### Joint outcomes

Use the reported AUC .9566 and ACC .8904 for the two predictive checks. Each structural check requires both successive differences to have the stated strict sign for the same fit. Do not combine measurements from different networks to score a single run.

| Cohort and model | ACC | AUC ± SD | Top-1 | Both scores | Four trends | All six |
|---|---:|---:|---:|---:|---:|---:|
| [New draws](../results/v5_joint_summary.csv), four terms | .93425 | .95510 ± .00656 | .76913 | 7/20 | 0/20 | 0/20 |
| New draws, joint | .93427 | .95514 ± .00648 | .76825 | 8/20 | 3/20 | 0/20 |
| [Paired replay](../results/v5_joint_paired_summary.csv), four terms | .93718 | .95910 ± .00629 | .77950 | 11/20 | 0/20 | 0/20 |
| Paired replay, joint | .93689 | .95878 ± .00658 | .77875 | 11/20 | 3/20 | 1/20 |
| Both blocks, joint | .93558 | .95696 ± .00670 | .77350 | 19/40 | 6/40 | 1/40 |

The joint model matches all four directions in the averages of **each** block. In the pooled descriptive summary, mean neuron zeros increase 12.71% → 17.43% → 24.29%, weight zeros decrease 33.92% → 27.88% → 26.96%, network Pearson correlations increase .4377 → .5768 → .7047 and corresponding-neuron correlations decrease .9069 → .8503 → .8400. The respective strict individual counts are 29, 19, 40 and 23 out of 40. Correlations exclude constant vectors and preserve the original neuron order. Common initial directions favor alignment. The four-term control gives the opposite direction for neuron correlation in both sets of averages and slightly higher pooled AUC (.95710).

The earlier predictive model using the same class allocation and 1,600 fitting rows scores .95890 on the paired draws. The joint model wins on AUC in 10/20 of those comparisons. The new draws miss the reference mean, while the paired replay and pooled mean exceed it. The pooled value includes the previously evaluated splits and should be interpreted descriptively. The small AUC differences do not establish a predictive advantage for directional sharing. No claim of reliable simultaneous attainment follows from one successful run.

Run the study with `python -m experiments.v5_reproduce --studies joint --out rerun`. Rebuild the summaries from the archived rows with `python -m experiments.v5_joint --summary --out results`.
