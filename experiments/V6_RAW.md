# Raw COVER depth stability

A fixed initialization and revised penalty schedule produce all four strict trends in **18/20** fits on the 54 original features. The matched V5 reference gives **8/20**. Mean AUC falls from .91770 to .91600. The gain in structural stability depends on initialization. Its purpose is to test whether one training procedure repeatedly gives the four directions discussed in Figures 4 and 5. The predictive model with task-specific features is evaluated separately. All diagnostics here use the same final parameters as the reported classifier.

## Design

The [training code](v6_raw.py) retains the V5 architecture, optimizer and definition of each regularizer. See [the V5 depth study](V5_STRUCTURE.md) for the directional penalty, proximal update, learning rates and gain distribution. In particular, every hidden layer has common initial neuron directions and task-specific random amplitudes. Biases are unconstrained and the output heads initialize independently. The extension starts every fit with the same draw (seed 42) and shuffles the minibatches with a generator seeded by the data split. This reduces the sources of variation in a repeated-sampling comparison. The varying-start ablation asks how much depends on this choice. No target order, zero fraction, support or Pearson coefficient enters the training objective.

We reconstructed 2,000-row samples from public COVER data because the original MAT files were unavailable. Training uses the first 1,200 observations after [stratified splitting](deep.py), with 400 each for validation and testing. Standardize and clip the continuous fields based on training data. Keep the binary fields unchanged. Original sampling frequencies are preserved up to integer rounding. Data may recur across splits. The networks have 50, 50 and 25 hidden units per task. Each of the seven tasks has a binary cross-entropy loss and its own network. We score raw logits and report mean binary accuracy, mean binary AUC and separate multiclass top-1.

Development explored independent and common initializations, stratified random gains, sharing the initial head weights, the amount of shrinkage and coupling by layer, and training length. The four directions and validation AUC on seeds 9401–9403 informed those choices. The [development archive](../results/v6_raw_dev.jsonl) replays the selected configuration on 9401–9406 and contains no test scores. The evaluation block uses seeds 9001–9020. Settings are fixed before scoring any of these test splits.

The four-term control uses the V6 schedule with the directional coefficients set to zero. The varying-start control only changes the initialization seed to the split seed and keeps the same minibatch order. Both controls use the first five draws. The [V5 reference](v5_structure.py) uses all 20 draws, the V5 schedule and its original initialization and shuffle policy. The final training epoch supplies every statistic. The V6 controls share RNG streams for minibatch order. The V5 replay retains its original RNG stream for reproducibility.

## Interpretation

Exact zeros in an entire incoming weight vector count as a zero neuron, even if the bias is nonzero. Weight sparsity includes every zero in these rows. Network Pearson correlations compare flattened layers between tasks. Unit Pearson correlations average over all original row positions and task pairs with nonconstant incoming vectors. Fully zero rows therefore affect the network statistic differently from the unit statistic. The [diagnostics](v3_structure.py) also decompose network correlation into within-row and between-row terms. Both adjacent changes must be strict to count a direction. A tie fails. The joint count requires all four to pass on one fit.

## Coefficients and implementation

All coefficients below multiply 10⁻⁶. The four columns on the left correspond to the GenGL penalties on whole networks, corresponding neurons, incoming rows and individual weights. The last column is the additional nonconvex triangle gap documented in V5, linearized at each update. The selected coefficients interpolate the pilot settings to retain row shrinkage at depth and entry shrinkage near the input.

| Layer | Network | Neuron | Row | Entry | Direction |
|---|---:|---:|---:|---:|---:|
| Hidden 1 | .5 | 2 | 5 | 42 | 1150 |
| Hidden 2 | .75 | 9 | 8 | 10.5 | 220 |
| Hidden 3 | 20 | 40 | 150 | .625 | 0 |
| Output | .0625 | 16 | 160 | .625 | 0 |

V6 runs 32 epochs, with the learning rate halved at the start of epoch 26. The initial rates are .0036 for layer 1 and .006 elsewhere. Five minibatches of size up to 256 give 160 optimizer steps per fit compared with 200 in the reference. The archive records wall time and process CPU time. These include the initial diagnostic and fitting but exclude the split and evaluation. We cached the V5 reference fits and scored them after fixing the new settings. CPU contention and varying execution order preclude a controlled runtime comparison.

## Results

The development replay satisfies all four strict trends on 6/6 draws. The following tables use the [held-out records](../results/v6_raw.jsonl) and [summary](../results/v6_raw_summary.csv). Columns with three values follow the hidden-layer order.

| Model | Neuron zeros ↑ | Weight zeros ↓ | Network r ↑ | Unit r ↓ |
|---|---|---|---|---|
| Fixed initial values | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | 0.5979 / 0.6199 / 0.6105 | 1.0000 / 1.0000 / 1.0000 |
| V6 fixed start | 21.59% / 28.34% / 35.74% | 49.77% / 40.35% / 36.95% | 0.3782 / 0.4748 / 0.5275 | 0.8609 / 0.8276 / 0.7487 |
| Four terms | 2.34% / 27.09% / 36.23% | 68.62% / 46.01% / 37.57% | 0.1933 / 0.3153 / 0.5394 | 0.1720 / 0.4273 / 0.7617 |
| V6 varying start | 18.86% / 24.63% / 32.91% | 47.99% / 36.17% / 34.31% | 0.3773 / 0.4420 / 0.5364 | 0.8599 / 0.8342 / 0.7442 |
| V5 replay | 24.43% / 33.04% / 35.86% | 54.21% / 44.40% / 38.54% | 0.3451 / 0.4681 / 0.5413 | 0.8476 / 0.7701 / 0.7403 |

| Model | Draws | Neuron zeros ↑ | Weight zeros ↓ | Network r ↑ | Unit r ↓ | All four | ACC | AUC ± SD | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V6 fixed start | 20 | 20 | 19 | 19 | 20 | 18 | 0.91221 | 0.91600 ± 0.01556 | 0.70462 |
| Four terms | 5 | 5 | 5 | 5 | 0 | 0 | 0.91093 | 0.92391 ± 0.00717 | 0.70650 |
| V6 varying start | 5 | 4 | 1 | 5 | 5 | 0 | 0.91343 | 0.92019 ± 0.00697 | 0.70350 |
| V5 replay | 20 | 13 | 17 | 19 | 15 | 8 | 0.91480 | 0.91770 ± 0.01358 | 0.70625 |

Across the first five matched draws, V6 reaches 5/5 jointly with mean AUC .91997, compared with 2/5 and .92145 for V5. Both V6 ablations give 0/5. Removing the directional term reverses the unit-correlation trend. Varying the initial seed preserves all four average directions, but the two sparsity trends do not hold simultaneously on those individual fits. These controls cover five draws only.

Across all 20 splits, the V6 model beats the V5 reference on macro AUC in 9/20 comparisons. No raw-input fit reaches the .9566 AUC target. The results support repeatability of the layer statistics across resampling from this pool **given the chosen initialization**. They do not establish a predictive benefit, robustness to arbitrary initialization or a guarantee for unmodified GenGL.

The joint count includes all 20 draws of V6. Seed 9011 misses network correlation because the final transition goes from .4931 to .4873. Seed 9017 misses weight sparsity because the final transition goes from .3825 to .3834. No tolerance is applied to turn a near miss into a success.

Two effects help explain the opposite directions. Averaged over 20 full fits, the fraction of zero entries **within nonempty rows** is 35.93%, 16.75% and 1.88% by layer. This offsets the rising number of entire zero rows. In network Pearson correlation, the within-row contribution falls from .3699 to .3664 to .3208 and the contribution of row means rises from .0083 to .1084 to .2067. The latter is large enough to drive overall network correlation upward. These are descriptive decompositions of the final fitted weights.

## Reproduce

Install the [requirements](../requirements.txt) in a CPU environment. The training commands fetch or use the public pool and write new files in `rerun`. The final two summary commands need only the committed records.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v6_raw --dev --out rerun
python -m experiments.v6_raw --out rerun
python -m experiments.v6_raw --dev --summary --out results
python -m experiments.v6_raw --summary --out results
python -m unittest tests.test_v6_raw -v
```
