# Which depth trends can occur together?

The V5 extension matches **all four directions in the layer averages** on the five matched COVER draws and again on 20 further draws. Only **1/5** and **5/20** individual fits, respectively, exhibit all four strict trends together. The controlled experiment separates the contributions of changed GenGL strengths and an additional direction-sharing term. The original coefficients alone give one of the four mean trends under this training setup.

This studies the weight statistics discussed for Figures 4 and 5. The classifier uses the 54 original inputs. Its predictions and structural measurements come from the same final checkpoint. Its macro AUC is below the paper's predictive target. The separate terrain-feature experiment evaluates prediction on different inputs.

## A scale-tolerant extension

Each hidden neuron receives a weight vector $w_t$ for task $t$. Ordinary pair differences encourage both similar direction and similar magnitude. A filter can play a similar role across tasks with different activation strengths. To allow this, add the following triangle inequality gap to the four Table 1 terms in the first two hidden layers, summed over corresponding neurons.

$$
D(w) = \lambda\left(\sum_t\|w_t\|_2 - \left\|\sum_t w_t\right\|_2\right).
$$

For $\lambda>0$ this is nonnegative and vanishes if all nonzero rows are positive multiples of one vector. Empty rows are allowed. It does not depend on a Pearson statistic or any ordering across layers. The extra term is a nonconvex difference of norms. We [implement](../ssmtl/depth.py) one linearization per minibatch. The pooled norm contributes the same gradient $-\lambda q$ to every task, with $q$ the normalized sum and $q=0$ at zero. We add this gradient and the two ordinary task subgradients to the loss gradient before the Adam update. The remaining row coefficient increases by $\lambda$. The [diagonal-metric sparse-group operator](V4_STRUCTURE.md) applies the row and entry penalties jointly. This costs one extra sum and normalization per affected layer and no additional pairwise differences. Optimization of the whole network has no global optimality guarantee.

The [training code](v5_structure.py) accepts a schedule per layer. All coefficients below are in units of 10⁻⁶. The squared contrast in the matrix variant is irrelevant here. Tensor task contrasts are unsquared.

| Layer | Task network | Task neuron | Row | Entry | Direction |
|---|---:|---:|---:|---:|---:|
| Hidden 1 | .5 | 2 | 10 | 40 | 1000 |
| Hidden 2 | .75 | 12 | 20 | 10 | 150 |
| Hidden 3 | .5625 | 36 | 120 | 1.25 | 0 |
| Output | .0625 | 16 | 160 | .625 | 0 |

The calibrated four-term control sets only the last column to zero. The Table 1 control uses γ₁ = 10⁻⁶, γ₂ = 10⁻⁵ and φ = 2 with exponents starting at one. Its coefficients and updates agree numerically with V4's proximal optimizer in [reference tests](../tests/test_v5_structure.py). The feature-only control uses just row and entry terms of the calibrated schedule. The task-only control retains both task terms and the complete direction term. Although part of that last term enters the row prox, its net value is zero for parallel same-direction rows of any magnitudes.

## Experimental design

- Reconstruct natural-prevalence stratified COVER draws of 2,000, with 1,200 training, 400 validation and 400 test cases. Standardize and clip the ten continuous features using training statistics and retain all native indicators as in [V4](V4_STRUCTURE.md). Original MAT indices were unavailable. New seeds can share observations.
- Each of seven 54→50→50→25→1 LeakyReLU MLPs has separate trainable parameters. At each hidden layer initialize all tasks from one random set of filter directions with independent lognormal gains per task and neuron. The same gain rule applies at all hidden depths. Exponentiate normal samples of SD .8, clip to [.05, 5] and divide by layer RMS. This gives initial neuron correlations of one and different task magnitudes. It favors alignment. Initial network correlations across the five draws are .6310 / .6058 / .6250. There are no initial zero rows. Hidden biases start at .1 / .05 / 0 and heads initialize independently.
- Train with mean binary cross-entropy for 40 epochs and batch size 256. Learning rates are .0036 at the input layer and .006 elsewhere, halved from epoch 32. All controls share initial parameters and minibatch order. Every measurement uses the final iterate. Training never sorts neurons, imposes a layer order, fixes a mask size or refits a restricted model.
- The desired structural behavior informed development. Exploratory **training-only** pilots on seeds 8201–8206 compared common and independent initializations, warm starts, gains, learning rates, Adam metrics, biases, regularization schedules and forms of directional sharing. Choices aimed to separate amplitude from direction and obtain the four directions while retaining training fit. The [development file](../results/v5_structure_dev.jsonl) replays the final schedule only. Those draws do not establish out-of-sample repeatability.
- The [five matched draws](../results/v5_structure.jsonl) use seeds 8101–8105, with five models per seed. After inspecting this block, we repeated the unchanged full configuration on [20 more draws](../results/v5_structure_replication.jsonl) with seeds 8601–8620. A separate [sensitivity block](../results/v5_structure_sensitivity.jsonl), seeds 8301–8320, includes seeds also used during development of a different predictive experiment. All records are retained. Neither block changed the method.

## What was learned?

Read each triple from the first through the third hidden layer. Zero neurons have exactly zero incoming weights. An unpenalized bias may leave a constant output. Weight counts include every entry of a zero neuron. Network Pearson correlations use the flattened layer for each pair of tasks. Neuron correlations average over all task pairs and positions with two nonconstant rows in the original fitted order. This denominator varies because sparse training removes rows.

| Five paired draws | Neuron zeros ↑ (%) | Weight zeros ↓ (%) | Network r ↑ | Neuron r ↓ |
|---|---|---|---|---|
| Full extension | 22.63 / 31.14 / 38.51 | 53.97 / 42.75 / 41.31 | .3817 / .4925 / .5679 | .8499 / .7682 / .7184 |
| Calibrated four terms | 3.77 / 30.57 / 39.31 | 69.88 / 46.55 / 42.05 | .1788 / .4042 / .5789 | .1491 / .5119 / .7337 |
| Table 1 coefficients | .06 / 29.43 / 48.34 | 45.47 / 30.94 / 53.03 | .2432 / .1806 / .1404 | .2371 / .2634 / .2811 |
| Feature only | 4.63 / 29.37 / 50.17 | 70.57 / 48.94 / 60.52 | .1697 / .1169 / .0687 | .1408 / .1546 / .1155 |
| Task only | 0 / 0 / 0 | 0 / 0 / 0 | .7256 / .8646 / .9218 | .9284 / .9043 / .9403 |

| Full extension | Neuron zeros ↑ (%) | Weight zeros ↓ (%) | Network r ↑ | Neuron r ↓ |
|---|---|---|---|---|
| Further 20 draws | 24.00 / 35.34 / 37.89 | 53.60 / 45.88 / 40.88 | .3497 / .4704 / .5433 | .8377 / .7558 / .7295 |
| Sensitivity, 20 draws | 24.77 / 33.93 / 37.49 | 54.57 / 45.17 / 40.37 | .3565 / .4603 / .5540 | .8463 / .7611 / .7306 |

The next table counts strict agreement in **both** adjacent comparisons on the same draw. A tie fails. The raw logits give macro binary ACC and macro one-vs-rest AUC. Top-1 is multiclass accuracy.

| Model and block | Draws | Neuron zeros ↑ | Weight zeros ↓ | Network r ↑ | Neuron r ↓ | All four | ACC | AUC | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 5 | 4 | 3 | 5 | 4 | 1 | .91650 | .91837 | .70800 |
| Calibrated | 5 | 4 | 4 | 5 | 0 | 0 | .91771 | .91725 | .71350 |
| Table 1 | 5 | 5 | 0 | 0 | 0 | 0 | .91643 | .91505 | .71550 |
| Feature only | 5 | 5 | 0 | 0 | 1 | 0 | .91586 | .91609 | .70750 |
| Task only | 5 | 0 | 0 | 5 | 0 | 0 | .91600 | .91577 | .71750 |
| Full, further draws | 20 | 12 | 16 | 18 | 13 | 5 | .91243 | .91947 | .69788 |
| Full, sensitivity | 20 | 15 | 16 | 19 | 16 | 8 | .91371 | .91890 | .70413 |

The [paired summary](../results/v5_structure_summary.csv), [replication summary](../results/v5_structure_replication_summary.csv) and [sensitivity summary](../results/v5_structure_sensitivity_summary.csv) include sample SDs and valid pair counts.

**Why the opposite directions are possible.** In the replication block, the mean zero fraction inside nonempty rows falls from 38.93% to 16.27% to 4.89%. This compensates for the growing number of zero neurons. The [Pearson decomposition](v3_structure.py) separates each flattened correlation into contributions from deviations around each row mean and from the means themselves. The within-row contributions are .3436 / .3312 / .3308, while the between-row contributions are .0060 / .1392 / .2125. This growing second term explains the higher network correlations. Mean valid neuron-pair counts are 616.8 / 540.7 / 266.3 out of 1,050 / 1,050 / 525.

**Scope.** In all 15 paired hidden-layer comparisons, full has smaller normalized network and neuron differences than feature-only, and smaller total row and entry norms than task-only. Layers within a fit are dependent. Full improves mean AUC modestly over the controls, while its top-1 accuracy is lower than three controls. The results support compatibility of the four mean trends under an extension. They do not show that the original four coefficients guarantee those trends, that every fitted network exhibits them or that alignment always improves generalization.

## Reproduction

Run from the repository root with a CPU installation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v5_structure --dev --out rerun
python -m experiments.v5_structure --out rerun
python -m experiments.v5_structure --replication --out rerun
python -m experiments.v5_structure --sensitivity --out rerun
python -m experiments.v5_structure_summary --out rerun
python -m unittest tests.test_v5_structure -v
```
