# COVER with four GenGL penalties

The [16-epoch model](v7_cover.py) uses four terms from Table 1. We also train [14-epoch networks](v7_geometric.py) with the geometric coefficient rule. The experiments use a fixed training length. Neither the layer statistics nor the validation scores determine a checkpoint. We measure the final weights as fitted. No directional loss, sparse masks, pruning quotas or sorting of neurons enter training.

## Training and prediction

For task weights at one layer let Wᵢ contain the output neurons in rows. The two task terms sum ‖Wᵢ − Wⱼ‖F and the sum of the Euclidean norms of its rows over all i < j. The two feature terms sum the row norms and the absolute entries of all Wᵢ. Biases are unpenalized. [BlockAdam](../ssmtl/blocks.py) adds the analytic task subgradients to the predictive gradient before computing moments. The zero subgradient is used at exact coincidences. The row and entry terms enter only through their joint proximal update.

For step size t shared within an incoming row, entry strength e and row strength g, first soft-threshold the tentative row at te to get v. Multiply v by max(0, 1 − tg / ‖v‖₂), returning zero if v is zero. This is the exact feature proximal step in that block metric. The task terms are linearized, so this is not a joint exact proximal solution of the whole objective. [Tests](../tests/test_v7_blocks.py) compare the update with an independent diagonal-metric solve and autograd.

The seven independent leaky-ReLU networks use widths 54 → 50 → 50 → 25 → 1. At initialization each task uses common random directions and an identical output head. For each hidden layer multiply incoming rows by lognormal gains clipped to [.05, 5] and divided by their layer RMS. Hidden biases start at .1, .05, 0. All weights then train independently. The first two layers average second moments over task and input axes per aligned neuron. The last two average over input coordinates within each task row. All first moments remain separate. Biases use ordinary Adam. The step of each row includes its initial gain raised to the power below. We fix initialization seed 42 and shuffle by split seed.

| 16-epoch model | Network | Neuron | Row | Entry | Step | Log-gain SD | Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hidden 1 | 1 | 1 | 60 | 165 | .0015 | 1.4 | .86 |
| Hidden 2 | 90 | 1 | 100 | 18 | .0035 | .8 | .38 |
| Hidden 3 | 110 | 1 | 80 | .5 | .007 | .8 | 0 |
| Output | .0625 | 16 | 160 | .625 | .006 | — | 0 |

Only the four penalty columns multiply 10⁻⁶. The table uses layer-specific calibration. We explored terrain features, targets, initialization, coefficients, rates and training length on validation splits, including seeds 11201–11212 and 11301–11312. The archived validation replays on 11301–11306 cover the frozen choices. The main tests use 11101–11120. Repeated splits of a common public pool can overlap.

## Terrain evidence

[TerrainEvidence](v7_map.py) computes six groups of class scores. Three use the earlier terrain distances with inverse-power weights. A fourth uses weighted Manhattan distance, including estimated water elevation and categorical mismatch costs. A fifth combines local evidence with a regularized Gaussian model on seven physical variables, smoothed soil and wilderness frequencies, and exponential-kernel ridge scores by wilderness. The last group transforms the regional ridge scores alone. The teacher for soft targets is the fifth group, computed as

```text
softmax(.45 log(mean of first three) + .40 log(fourth)
        + .15 discriminant_logits + 1.2 regional_ridge)
```

The training row cannot vote for itself in the neighborhoods. The discriminant subtracts its contribution and ridge uses the leave-one-out identity. Training-set standardization still couples rows through their moments. This is not nested cross-fitting of the full feature pipeline. Seven transformations per group give 42 channels for each binary task. Twelve standardized context fields scaled by .25 complete each view. Predictions require the fitted training representation including reference rows. The [original 54-feature control](V7_STRUCTURE.md) measures structure without this map.

The predictive loss is mean binary cross entropy with positive weight √((n − nₖ)/nₖ) and targets .3 one-hot + .7 teacher. At evaluation subtract the log positive weight from each output logit, apply log-sigmoid and add the optional log prior ratio. Normalize across classes. The binary cutoff is 1/2. AUC averages seven one-vs-rest AUCs. Each record also retains uncorrected logit scores, pooled AUC and multiclass top-1. No test labels enter fitting or calibration.

Natural sampling uses 1,200 stratified training rows and zero prior correction. The [representative design](v6_sampling.py) uses class labels for **24,000 candidates** outside validation and test. It uses square-root class quotas based on the natural class counts. Within each class it splits terrain coordinates along the largest variance axis, then takes the point closest to each leaf centroid. Only 1,200 representatives enter training. The class-prior ratio uses the frequencies of the 400 validation rows relative to these representatives. Thus development scores for that design are calibration-set diagnostics. Both designs test on the same 400 rows per seed, at natural prevalence. The [active study](V7_ACTIVE.md) uses a different information budget.

## Structural checks and controls

A zero neuron means that all incoming weights are exactly zero, even if the bias remains nonzero. Zero entries include these rows. Network Pearson r uses flattened matrices. Neuron r averages matching, nonconstant row pairs across all 21 task pairs. This aggregate differs from a single illustrated neuron. We require strict changes in both adjacent transitions, within each fitted model, in all four directions.

| 16-epoch model | Zero rows ↑ | Zero entries ↓ | Network r ↑ | Neuron r ↓ |
|---|---|---|---|---|
| Initialization | 0 / 0 / 0% | 0 / 0 / 0% | .494 / .620 / .610 | 1 / 1 / 1 |
| Natural | .14 / 8.67 / 19.91% | 41.84 / 25.35 / 20.25% | .418 / .463 / .551 | .817 / .757 / .689 |
| Representative | 0 / 7.81 / 15.97% | 42.62 / 24.09 / 16.27% | .422 / .499 / .607 | .833 / .774 / .744 |

Each control uses the same first five test draws. The diagonal arm disables both moment blocking and row gains. The table arm replaces the 16-epoch coefficients by those of Figures 4–5 and leaves everything else unchanged. See the [paired rows](../results/v7_cover_summary.csv).

| Arm | Natural AUC | All four | Representative AUC | All four |
|---|---:|---:|---:|---:|
| Full | .94100 | 5/5 | .96340 | 5/5 |
| Vary initialization | .94013 | 2/5 | .96308 | 3/5 |
| Diagonal | .94065 | 0/5 | .96316 | 0/5 |
| Hard labels | .93830 | 4/5 | .96090 | 5/5 |
| Table | .94107 | 0/5 | .96335 | 0/5 |
| Task only | .94087 | 0/5 | .96326 | 0/5 |
| Feature only | .94090 | 0/5 | .96340 | 0/5 |
| No regularizer | .94096 | 0/5 | .96320 | 0/5 |

AUC differences between full and partial fits are small. Over 20 draws the teacher itself achieves .94670 and .96350. The fitted natural model trails the teacher by .00134 on average. The representative model gains .00058. These [paired contrasts](../results/v7_paired.csv) limit attribution of predictive gains to GenGL.

## Geometric coefficients

For layer index ℓ from 1 through 4 set s = φ^ℓ. The four coefficients in order are γ₁/s, γ₁s, γ₂s and γ₂/s. We use φ = 2 and γ₁ = 10⁻⁶. The first geometric study sets γ₂ = 10⁻⁴, within the evaluation grid but above the recommended range in Section 6.2.5. A control and a subsequent dedicated experiment use the figures' γ₂ = 10⁻⁵.

All these models train for 14 epochs with gain SDs (1.8, .54, .22), step exponents (.98, .74, 0, 0), and base rates (.0015, .00285, .0055, .006). Each layer's initial weights and rate multiply by a positive scale. Biases at initialization multiply by the cumulative product through their layer. The output scale makes the product one. Leaky ReLU homogeneity preserves initial logits. **Regularization changes with parameter scale.** Identical input-output functions can have very different penalty values. Even before optimization, network correlations rise (.478, .763, .952). The correlation trend in these runs cannot be attributed to training alone.

The first study uses hidden scales (2.4, .6, .1). It was designed after the main experiment. On the same 20 draws all four directions hold on 18 natural and 20 representative draws. Mean AUC is .94478 and .96390. The two natural failures involve entry sparsity. On ten additional draws (11401–11410), the [four controls](../results/v7_geometric_summary.csv) give the following results.

| Arm | Natural AUC | All four | Representative AUC | All four |
|---|---:|---:|---:|---:|
| Geometric | .93508 | 10/10 | .96281 | 10/10 |
| Figure strengths, same scales | .93625 | 0/10 | .96292 | 0/10 |
| Unit scales | .93483 | 0/10 | .96277 | 0/10 |
| Vary initialization | .93558 | 4/10 | .96263 | 6/10 |

The subsequent experiment retains the exact figure strengths and recalibrates hidden scales on validation data to (24, 6.3, .81), with a compensating output factor of approximately .00817. This is a substantial change of coordinates. We kept the earlier failures, evaluated all five arms on fresh split seeds 11501–11510 and stored the [full panel](../results/v7_figures_summary.csv). The two panels answer different questions. The earlier experiment changes the coefficients at fixed scales. The later experiment changes the scales, keeps the specified coefficients and examines term removal. It still uses engineered inputs, soft labels, common directions and an adapted optimizer.

| Figure-strength arm | Natural AUC | All four | All six | Representative AUC | All four | All six |
|---|---:|---:|---:|---:|---:|---:|
| Full | .94190 | 9/10 | 0/10 | .96023 | 10/10 | 7/10 |
| Task only | .94182 | 0/10 | 0/10 | .96016 | 0/10 | 0/10 |
| Feature only | .94189 | 10/10 | 0/10 | .96017 | 10/10 | 7/10 |
| No regularizer | .94178 | 0/10 | 0/10 | .96019 | 0/10 | 0/10 |
| Vary initialization | .94079 | 0/10 | 0/10 | .96019 | 3/10 | 2/10 |

The “All six” columns count models meeting both prediction thresholds and the four trends together. Feature-only also attains all four trends. Even unregularized models exhibit both correlation directions on these ten draws per design. The [paired differences](../results/v7_figure_effects.csv) give a narrower interpretation. Adding task terms to feature-only increases both correlation levels in all 30 layer comparisons **per design**. The mean increases by layer are .045, .074, .038 for natural network r and .019, .055, .059 for neuron r. Adding feature terms to task-only increases exact entry sparsity in all 30 comparisons per design, with no exact zeros for task-only. This supports the contributions to sharing and sparsity. It leaves the claim that only the full model can reproduce all four trends unsupported.
