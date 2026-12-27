# Four GenGL terms on the original COVER features

With a common initialization, **20/20** held-out fits exhibit all four strict depth trends together. Allowing the initialization to vary gives **4/20**. The model uses the four tensor penalties in Table 1 with separately calibrated coefficients by layer. The [training code](v7_structure.py) omits the extra directional regularizer in [V6](V6_RAW.md). There is no pruning mask, sparsity target, neuron reordering or correlation loss.

This study isolates structure on 54 original inputs. The final model on each split supplies both the layer statistics and the predictions below. It reaches the paper's .8904 binary accuracy target on 20/20 draws and its .9566 AUC target on 0/20. The separate experiments with mapped inputs use different models.

## Protocol

Each split reconstructs a stratified 2,000-row sample from the public COVER pool because the original MAT files were unavailable. The [split](deep.py) assigns 1,200 rows to training, 400 to validation and 400 to testing. Center and scale the ten continuous columns using training data, clip at five standard deviations, and retain the original binary columns. Splits can overlap. Seven independent 54→50→50→25→1 networks with leaky ReLU activations predict one-vs-rest logits. The loss averages binary cross-entropy over tasks and examples.

Development on seeds 11001–11006 explored step sizes, block choices, coefficient schedules, gains, initial weights and training length. We used final layer diagnostics and validation AUC to favor strict margins across draws with a short training budget. The [development replay](../results/v7_structure_dev.jsonl) contains the selected setting only and scores validation only. It achieves 6/6 jointly with mean validation AUC .91104. We froze the configuration before test evaluation on 11101–11120. Every fit uses the last epoch.

We initialize each hidden layer with common random filter directions across tasks. Each task and neuron gets an independent positive multiplier. Exponentiate zero-mean Gaussian noise with standard deviations 1.8, .56 and .8 by layer, clip to [.05, 5], then divide by the layer RMS. These multipliers give tasks different initial magnitudes. Hidden biases start at .1, .05 and 0. Output weights initialize independently. The primary run uses seed 42 at every start. A separate split-seeded generator shuffles batches. All parameters remain independently trainable.

## Four-term fit

At each layer the task penalties sum unsquared Euclidean distances between corresponding task weights over the 21 task pairs. The network term uses flattened layers and the neuron term compares each incoming row. The feature terms sum incoming row norms and entrywise absolute values. Coefficients below multiply 10⁻⁶. The schedule departs from the original geometric depth rule, tested separately below.

| Layer | Network | Neuron | Row | Entry | Initial learning rate |
|---|---:|---:|---:|---:|---:|
| Hidden 1 | .5 | 2 | 2 | 120 | .0008 |
| Hidden 2 | .75 | 15 | 125 | 20 | .0025 |
| Hidden 3 | 22 | 32 | 90 | .5 | .007 |
| Output | .0625 | 16 | 160 | .625 | .007 |

[BlockAdam](../ssmtl/blocks.py) adds the task subgradients to the prediction gradient and applies the joint row and entry proximal update. In the first two layers the second moment averages squared gradients across tasks and inputs for each neuron position. The first moments stay separate. The fixed initial multiplier of each task and row scales both its gradient step and its proximal step. One scalar step per row allows the exact sparse-group proximal update without a row-wise equation solve in these two layers. The remaining weights use the diagonal metric, and biases use ordinary Adam.

We halve all rates at the start of epoch 19 of 24. With batches of up to 256 this takes 120 updates per fit, down from 160 in V6. Recorded wall and process CPU times include initial diagnostics and optimization but exclude splitting and scoring. Worker startup, warm-up and contention vary, so timing here does not establish a speedup.

## Depth results

The [held-out records](../results/v7_structure.jsonl) retain each split's initial and terminal statistics. These [means](../results/v7_structure_summary.csv) follow the hidden-layer order.

| Model | Zero rows ↑ | Zero entries ↓ | Network r ↑ | Neuron r ↓ |
|---|---|---|---|---|
| Fixed start before fitting | 0 / 0 / 0% | 0 / 0 / 0% | .4779 / .7489 / .6105 | 1 / 1 / 1 |
| Fixed start after fitting | 0 / 4.10 / 13.31% | 26.54 / 20.52 / 14.07% | .4102 / .4687 / .5220 | .8424 / .7805 / .7209 |
| Varying start after fitting | 0 / 3.19 / 16.20% | 27.89 / 18.58 / 16.70% | .4137 / .4774 / .5886 | .8291 / .7733 / .7607 |

A row counts only when every incoming weight equals zero, irrespective of bias. Entry sparsity includes these zero rows. Network Pearson correlations compare flattened layers. Neuron correlations average over all original neuron positions and pairs of tasks with nonconstant rows, yielding on average 1,050, 990.6 and 438.15 valid comparisons under the fixed start. Both adjacent changes must be strict within the same fit. Across the 20 fixed-start fits, the smallest adjacent changes in the requested directions were 2.86 and 4.27 percentage points for sparsity and .0357 and .0443 for correlations, respectively.

The [decomposition](v3_structure.py) helps explain the opposing directions. For the fixed start, entry sparsity within nonzero rows drops from 26.54% to 17.12% to .87%. This offsets the increasing zero-row fraction. The within-row contributions to network correlation are .3991, .4503 and .3605. Contributions from row means are .0112, .0184 and .1615. The last increase outweighs the decline in the within-row component.

## Matched comparisons

The varying-start control uses each split seed for initialization. All other controls share the primary start and use the first five draws. The diagonal control removes the gain scaling and uses elementwise second moments throughout. The unscaled control keeps the block moments and removes only the step multipliers. The geometric control uses the Table 1 schedule with γ₁ = 10⁻⁶, γ₂ = 10⁻⁵, φ = 2 and layer numbering from 1. Feature-only and task-only keep their respective two terms from the calibrated schedule.

| Model | Draws | Zero rows ↑ | Zero entries ↓ | Network r ↑ | Neuron r ↓ | All four | Binary ACC | AUC ± SD | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 20 | 20 | 20 | 20 | 20 | 20 | .90977 | .90735 ± .01344 | .69512 |
| Varying | 20 | 18 | 11 | 16 | 13 | 4 | .91171 | .90945 ± .01339 | .69750 |
| Fixed, first five | 5 | 5 | 5 | 5 | 5 | 5 | .90964 | .90199 ± .01823 | .69350 |
| Diagonal | 5 | 0 | 5 | 3 | 0 | 0 | .90807 | .88954 ± .02228 | .68400 |
| Unscaled | 5 | 5 | 5 | 5 | 0 | 0 | .90964 | .89964 ± .02002 | .69000 |
| Geometric | 5 | 0 | 0 | 0 | 5 | 0 | .90757 | .89883 ± .01882 | .69550 |
| Feature only | 5 | 3 | 0 | 0 | 5 | 0 | .90907 | .90167 ± .01856 | .69150 |
| Task only | 5 | 0 | 0 | 5 | 0 | 0 | .91307 | .89929 ± .01940 | .69650 |

The full model has smaller row and entry norm sums than task-only in all 15 matched hidden-layer comparisons. Relative network and neuron differences are smaller than feature-only in all ten second- and third-layer comparisons and larger in all five first-layer comparisons. Removing only step multipliers reverses the mean neuron correlation trend (.2885, .6864, .7435). These results support the four qualitative directions under a specific initialization, optimizer and schedule. The varying-start and geometric controls limit generalization to other settings. Five matched draws provide weak evidence for predictive differences.

## Reproduction

Install the [requirements](../requirements.txt) in a CPU environment and run from the repository root. The final two summary commands use the committed records without retraining.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v7_structure --dev --out rerun
python -m experiments.v7_structure --out rerun
python -m experiments.v7_structure --dev --summary --out results
python -m experiments.v7_structure --summary --out results
python -m unittest tests.test_v7_structure -v
```
