# COVER · joint prediction and depth trends

V6 fits seven separate binary networks and measures all outcomes at the same checkpoint. The [raw-feature experiment](V6_RAW.md) uses the 54 original features. The predictive model below also has 54 inputs per task but builds them from training data. The first-layer coefficients therefore have different meanings.

## Data requirements

Each seed starts with the [same stratified split](deep.py) of a public 2,000-row sample. All [training designs](v6_sampling.py) leave the same 400 validation and 400 test indices untouched. Primary fitting always uses 1,200 rows.

| Design | Training class counts | Information used to choose rows |
|---|---|---|
| Natural | 437, 585, 74, 5, 20, 36, 43 | Ordinary stratified draw |
| Square root | 344, 397, 141, 37, 74, 99, 108 | Random within each class from the larger labeled pool |
| Representatives (`classmed`) | 344, 397, 141, 37, 74, 99, 108 | Features and classes of 24,000 candidates outside both holdouts |

Both alternatives use rounded square-root quotas from the initial training frequencies. The representative version divides each class recursively along the largest-variance scaled terrain coordinate. Each split apportions rows to approximate equal leaf mass. Choose one real observation closest to each leaf centroid. This requires substantially more labeled information than the 1,200 fitted rows. It cannot demonstrate equal-budget reproduction.

A [sampling pilot](../results/v6_sampling_dev.csv) compared seven designs using validation draws 9101–9112. The proxy averages three local distributions and two 40-tree bootstrap classifiers, followed by prevalence correction. Representatives gave the highest mean proxy AUC (.96149). Those proxy scores are excluded from the test comparison.

## Training and selection

Use the [V5 feature map](V5_COVER.md). Three terrain neighborhoods and a kernel ridge transformation exclude the individual training response when computing its own training features. Each of two 128-tree bootstrap forests uses out-of-bag probabilities on training rows. Each source supplies seven evidence transformations per task. Append twelve standardized terrain covariates. Fit the map and standardizers on training rows only. This representation uses responses and has more modeling capacity than raw inputs.

For the 54 → 50 → 50 → 25 → 1 LeakyReLU networks use [common initial directions](v5_structure.py) with independent lognormal gains. Also copy the initial output weight vector across tasks. Parameters remain separate after initialization. Use fixed seed 42 and independently shuffle batches with the data seed. The [training routine](v6_cover.py) runs 20 epochs at batch size 256 with learning rates .0036, .006, .006 and .006. Positive class weights are the square roots of negative-to-positive count ratios.

The first four columns below weight the GenGL terms from Table 1. Coefficients are in units of 10⁻⁶. The [directional term](V5_STRUCTURE.md) penalizes the gap between the sum of corresponding row norms and the norm of their sum. The [optimizer](../ssmtl/depth.py) linearizes the negative norm and applies diagonal-metric row and entry shrinkage.

| Layer | Network | Corresponding neuron | Row | Entry | Direction |
|---|---:|---:|---:|---:|---:|
| 1 | .5 | 2 | 5 | 53 | 1100 |
| 2 | .75 | 12 | 56 | 11.5 | 250 |
| 3 | 32 | 24 | 139 | 1.25 | 0 |
| Output | .0625 | 16 | 160 | .625 | 0 |

Subtract log positive weights before applying the sigmoid. For both alternative samples multiply by the ratio of validation to training class proportions. Normalize across classes. The reported ACC averages seven binary decisions at probability > .5. Macro AUC averages their ranking scores. Top-1 is the fraction with correct argmax. Raw logit metrics remain in each record. Validation frequencies serve only to correct for sampling in the alternative designs.

Pilots on 8301–8306 informed initialization, penalties and duration. The [development file](../results/v6_cover_dev.jsonl) records a replay of the final settings. From epochs 6–20 retain three decisions on the same trajectory.

- **Fixed** uses epoch 16 irrespective of validation.
- **Validation** uses the earliest maximum of validation macro AUC.
- **Joint** maximizes the number of strict trends within .0025 of the best validation AUC. Break ties by higher validation AUC, then earlier epoch. All comparisons with the paper use this rule.

The joint rule explicitly selects for structure. Test labels play no role in choosing epochs. The optimizer imposes no ordering or mask size. Each trend requires both successive inequalities to be strict. A zero neuron has all incoming weights exactly zero, potentially with nonzero bias. Weight sparsity includes these rows. Pearson correlations average over task pairs on flattened networks or corresponding rows, omitting constant vectors. The unit statistic covers all eligible neurons, unlike the single neuron illustrated in Figure 5. Six criteria means ACC ≥ .8904 and AUC ≥ .9566 plus all four strict trends in the same fit.

## Matched results

The [main file](../results/v6_cover_summary.csv) and [extensions](../results/v6_extensions_summary.csv) use 9001–9020 throughout. The V5 baseline uses its own maximum-validation-AUC rule. Two interventions followed the main analysis.

- **Smoothing** replaces each binary target vector by .4 times its one-hot label plus .6 times the average of the three leave-one-out neighborhood distributions. Only the 1,200 training responses enter this calculation. No additional teacher is evaluated during prediction.
- **Refit** fixes the joint epoch of the hard-label fit and trains a fresh model on 1,600 rows including validation. Recompute all feature maps and change batch size to 320 to maintain the number of steps. This changes the training budget and does not use smoothing.

| Sampling | Method | ACC | Macro AUC | Top-1 | Four trends | Six criteria |
|---|---|---:|---:|---:|---:|---:|
| Natural | Hard labels | 0.93014 | 0.94049 | 0.75450 | 6/20 | 0/20 |
| Natural | V5 | 0.93075 | 0.94174 | 0.75613 | 0/20 | 0/20 |
| Natural | Smoothing | 0.93027 | 0.94487 | 0.75525 | 20/20 | 0/20 |
| Natural | Refit | 0.93450 | 0.94694 | 0.76937 | 7/20 | 2/20 |
| Square root | Hard labels | 0.93120 | 0.94831 | 0.75675 | 20/20 | 2/20 |
| Square root | V5 | 0.93096 | 0.94856 | 0.75750 | 0/20 | 0/20 |
| Representatives | Hard labels | 0.93434 | 0.95510 | 0.76925 | 18/20 | 8/20 |
| Representatives | Smoothing | 0.93870 | 0.96007 | 0.78587 | 20/20 | 14/20 |
| Representatives | Refit | 0.94014 | 0.95985 | 0.79038 | 17/20 | 12/20 |

Natural smoothing helps class 5 most on these draws, from .89269 to .92484. Its first two class AUCs fall slightly. With representative sampling, class 1 rises from .89320 to .90517 and class 2 from .88796 to .90007. The [per-task columns](../results/v6_extensions_summary.csv) give all seven scores. New seeds 9201–9210 test the frozen models separately. See the [confirmation results](../results/v6_confirm_summary.csv).

## Paired controls on the ten additional draws

The following [additional controls](v6_controls.py) were run after confirmation with the same inputs, targets and shuffling. All rows use smoothing. Table 1 uses the paper's geometric strengths with γ₁ = 10⁻⁶, γ₂ = 10⁻⁵ and φ = 2, retaining the V6 representation and optimizer. Four terms retains V6 strengths with directional sharing off. Feature and task arms retain only their two respective GenGL terms. The varying start keeps the extended model and sets the initialization seed to the split seed. Counts below use the joint rule.

| Design | Arm | AUC | Zero rows ↑ | Zero weights ↓ | Network r ↑ | Unit r ↓ | All four | All six |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Natural | Extended | 0.94682 | 10 | 10 | 10 | 10 | 10 | 2 |
| Natural | Table 1 | 0.94692 | 10 | 0 | 0 | 0 | 0 | 0 |
| Natural | Four terms | 0.94649 | 10 | 10 | 10 | 0 | 0 | 0 |
| Natural | Feature | 0.94661 | 10 | 10 | 0 | 0 | 0 | 0 |
| Natural | Task | 0.94693 | 0 | 0 | 10 | 0 | 0 | 0 |
| Natural | Varying start | 0.94692 | 8 | 9 | 10 | 10 | 7 | 2 |
| Representatives | Extended | 0.96055 | 10 | 10 | 10 | 10 | 10 | 8 |
| Representatives | Table 1 | 0.96060 | 10 | 0 | 0 | 0 | 0 | 0 |
| Representatives | Four terms | 0.96047 | 10 | 10 | 10 | 0 | 0 | 0 |
| Representatives | Feature | 0.96067 | 10 | 10 | 0 | 0 | 0 | 0 |
| Representatives | Task | 0.96060 | 0 | 0 | 10 | 0 | 0 | 0 |
| Representatives | Varying start | 0.96030 | 9 | 10 | 10 | 10 | 9 | 7 |

The four recalibrated terms consistently recover three trends and miss the decreasing neuron correlation. Direction sharing changes the fourth trend. Prediction is very similar across arms, including several controls with slightly higher mean AUC. These comparisons support the structural effect of this extension, without demonstrating a generalization benefit from the extra term.

For the extended model, fixed epoch 16 gives all four trends in 9/10 fits for each design. Validation alone gives 4/10 natural and 5/10 representative fits. The joint rule gives 10/10 for both. See the [natural](../results/v6_controls_natural.csv) and [representative](../results/v6_controls_classmed.csv) breakdowns. Draws overlap within the public pool and across experiments. Differences are descriptive.

## Fitted predictor

After fetching COVER, this example trains the natural smoothed model. The predictor accepts 54 raw columns and labels 0 through 6. It shares the neighborhood computations for training features and smoothing. To evaluate the alternative use `sample(x,y,9001,'classmed')` and pass `correct_prior=True` to training.

```python
import numpy as np
from experiments.v6_inference import CoverPredictor
from experiments.v6_sampling import sample

with np.load('data/cover.npz') as f:
    x, y = f['X'], f['y']
tr, va, te = sample(x, y, 9001, 'natural')
model = CoverPredictor.train(x[tr], y[tr], x[va], y[va], seed=9001, smoothing=True)
p = model.predict_proba(x[te])
np.testing.assert_allclose(p, model.predict_proba(x[te], fast=False), atol=2e-6)
```

The [timing experiment](../results/v6_inference.csv) uses hard-label natural fits on seeds 9001–9003. Each size has five alternating paired repeats per fit after warmup. Both paths reuse the fitted map and include transformation through probabilities. Fast inference packs hidden layers and traverses a single table per forest for batches of up to 64. Larger batches use scikit-learn trees. The predictor keeps both paths in memory. Training, packing and cache construction are excluded. Each speedup is a median of paired ratios on a shared CPU.

| Rows | Wall speedup | Process CPU speedup | Max probability difference |
|---:|---:|---:|---:|
| 1 | 8.61× | 7.86× | 1.20 × 10⁻⁷ |
| 32 | 2.09× | 2.07× | 8.95 × 10⁻⁸ |
| 400 | 1.15× | 1.01× | 2.39 × 10⁻⁷ |

The large-batch CPU improvement is small. The [driver](v6_reproduce.py) runs all experiments. Use the [reproduction commands](../V6.md#reproduction) for a fresh output directory.
