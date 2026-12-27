# What the COVER regularizer changes

![Four diagnostics across three hidden layers, all training configurations and matched controls](../results/v3_structure.png)

## Primary measurements

The primary configuration draws task weights independently and starts the layer exponents at 1. Each triplet lists hidden layers 1, 2 and 3. All entries average the same five splits.

| Model | Zero incoming rows, % | Zero weights, % | Network r | Neuron r |
|---|---|---|---|---|
| Full | 3.26 / 32.74 / 41.14 | 42.31 / 36.81 / 46.24 | .021 / .115 / .065 | .033 / .155 / .130 |
| Feature only | 3.60 / 30.11 / 37.26 | 43.17 / 37.25 / 47.36 | .002 / −.006 / .000 | .006 / .009 / −.009 |
| Task only | 0 / 0 / 0 | 0 / 0 / 0 | .131 / .363 / .508 | .147 / .441 / .553 |

For the full model, neuron sparsity increases strictly in 4/5 splits. Weight sparsity decreases strictly in 1/5. Neither the strict network correlation increase nor the strict neuron correlation decrease holds in any of the five splits. Task-only shows increasing network correlation in all five, but its neuron correlation also increases on average. Task-only produces no exact zeros.

The primary full-model neuron correlations also fail to decrease monotonically for a fixed neuron at index 0 (.045/.168/.203) and when weighting by the product of centered norms (.027/.152/.116). The between-row contribution to the primary network correlation is .0002/.0724/.0330. Layer 2's higher correlation therefore partly reflects shared row means. Subtracting the permutation reference gives .0218/.1152/.0651, with no change to the direction of either transition.

![Average correlation for each task pair using the whole layer and neuron zero](../results/v3_structure_pairs.png)

Each cell averages the available correlations for that task pair across seeds. Some task pairs have fewer than five valid values because of exactly zero rows. The [task-pair table](../results/v3_structure_pairs.csv) includes the counts and all four configurations. The primary mean neuron statistic includes every valid neuron and task pair within each split.

## Sensitivity to initialization and exponent

Each cell counts splits with both adjacent layers strictly following the indicated direction. Ties do not count. All four settings use the same five splits.

| Full model | Neuron sparsity ↑ | Weight sparsity ↓ | Network r ↑ | Neuron r ↓ |
|---|---:|---:|---:|---:|
| Independent, start 1 | 4/5 | 1/5 | 0/5 | 0/5 |
| Independent, start 0 | 4/5 | 2/5 | 2/5 | 0/5 |
| Identical, start 1 | 5/5 | 0/5 | 0/5 | 4/5 |
| Identical, start 0 | 3/5 | 3/5 | 0/5 | 5/5 |

With identical hidden initialization and exponent 0, both mean sparsity trends follow Figure 4. Neuron sparsity rises from 5.09% to 29.54% to 31.66% and weight sparsity falls from 51.77% to 45.81% to 44.54%. Both correlations fall, with network r at .327/.181/.135 and neuron r at .362/.285/.233. With independent initialization and exponent 0, mean network r rises slightly (.0088/.0372/.0376), while neuron r peaks in layer 2 (.0137/.0676/.0661). No configuration supports all four trends on average. The paper's blanket directional claim would need qualification.

For primary fits, test ACC/AUC means are .90814/.89259 (full), .90714/.89309 (feature only) and .90607/.90062 (task only). The task-only control has the highest mean AUC in all four configurations. These matched structural ablations cannot support a claim that the full regularizer improves every predictive metric.

## Do the penalties affect their targets?

Compare the **unweighted operator sums** in the full model to a matched control missing that pair of terms. Compute the full/control ratio per seed and layer before averaging. This avoids treating layers of different widths as directly comparable or counting penalty coefficients as evidence of learning. Lower values indicate a smaller operator sum in the full model.

| Operator | Paired control | Mean ratio in layer 1 | Layer 2 | Layer 3 |
|---|---|---:|---:|---:|
| Net task difference | Feature only | .952 | .849 | .884 |
| Neuron task difference | Feature only | .950 | .852 | .830 |
| Incoming neuron norm | Task only | .646 | .499 | .448 |
| Absolute weight | Task only | .479 | .490 | .444 |

In all four configurations, each of the four raw sums is lower for the full model on every seed and hidden layer, giving 240/240 paired comparisons. These paired outcomes reuse the same fitted networks. They cannot be treated as independent replications. Each comparison changes two penalties together, so it does not isolate the effect of a single term.

Smaller weights alone can lower raw task differences. As a scale check, divide the sum of task differences by the sum of the corresponding two task norms over all unordered pairs. Use a Frobenius norm for the network and the sum of incoming row norms for neurons. These ratios are invariant to a common positive rescaling of all tasks in a layer.

For network differences the primary full model averages .7145/.6574/.7035 versus .7182/.6967/.7251 for feature-only. The full model has smaller relative network differences on every split. For neuron differences the full model averages .7495/.7500/.8262 versus .7549/.8004/.8324. The advantage holds on only 3/5 splits at the last layer. The direct penalty measurements support a response to regularization. They do not establish every layer trend or improved test performance.

## Removing one term at a time

Each of the five primary full fits is also paired with four new fits, each omitting just one of the four terms across all layers. This keeps the initialization, data, minibatch order, optimizer, epoch count and other coefficients fixed. Each ratio divides the full fit's unweighted operator sum by that of the fit missing this particular term. The two rightmost columns report the control's held-out scores once per seed. The full fit scores .90814 ACC and .89259 AUC.

| Omitted term | Ratio at layer 1 | Layer 2 | Layer 3 | Full sum lower | Control ACC | Control AUC |
|---|---:|---:|---:|---:|---:|---:|
| Network clustering | .9989 | .9977 | .9992 | 10/15 | .90457 | .89227 |
| Neuron clustering | .9519 | .8524 | .8304 | 15/15 | .90807 | .89315 |
| Neuron selection | .9311 | .6773 | .4889 | 15/15 | .90607 | .89131 |
| Weight selection | .6812 | .8448 | .9612 | 15/15 | .90864 | .89576 |

The neuron and weight penalties have clear, different effects. Averaging the three hidden-layer fractions with equal weight, neuron sparsity falls from 25.71% to 0.15% without the neuron selection term. Weight sparsity falls from 41.78% to 25.23% without the weight term. The neuron norm ratio drops with depth while the absolute-weight ratio approaches one, consistent with the opposing schedules in Table 1. Network clustering has a much weaker marginal effect at these strengths. The highest mean AUC among these four controls comes from omitting the weight term. This evidence concerns the action of each regularizer and does not imply that each improves prediction.

The [single-term results](../results/v3_single.csv) cover 20 new fits across five seeds and three hidden layers per fit. The 60 layer comparisons share full fits and are dependent. There are only five splits for the prediction metrics, which repeat across layer records.

## Question and design

The paper gives two different directional expectations. Section 4.4 says task commonality declines as the whole-network penalty weakens and the neuron penalty strengthens. The discussion of Figure 5 says that network Pearson correlation increases and neuron Pearson correlation decreases. Distances and correlations measure different things. For example, shrinking a weight vector by a positive constant changes Euclidean distance while leaving its Pearson correlation unchanged. The penalty coefficients alone cannot resolve the discrepancy. Here we test the directions in the discussion of Figures 4 and 5.

The primary experiment uses independent initializations and layer exponents starting at 1. Three matched sensitivity checks cross the initialization and layer exponent. We report all four configurations, all three penalty variants and all five seeds. There is no step enforcing a layer order or selecting a model for its correlations or sparsity. A separate pilot on seed 850 inspected validation metrics and structure under two feature scalings. The measured design retains the standard, training-fitted scaling from [DEEP.md](DEEP.md).

Each seed from 4101 through 4105 draws 2,000 stratified examples and splits them into 1,200 training, 400 validation and 400 test examples. All 12 fits within a seed reuse the same rows, batch order and initial output heads. Stratified subsets can overlap across seeds. These measurements use the public UCI data. The authors' sample indices and their illustrated neuron's index are unavailable.

Each task has a 54/50/50/25/1 LeakyReLU MLP. Independent initialization draws every task's weights separately. Identical initialization copies hidden weights and biases from the first task once, before optimization. In both settings each task learns all its own parameters. The baseline binary loss and feature preprocessing use no learned auxiliary features. Testing uses raw binary logits, macro one-vs-rest ACC and AUC, and separate multiclass top-1. Validation and test labels enter only after the final epoch.

## Table 1 and exact zeros

Write a layer as `W[task, output, input]`. Neuron `j` is the incoming vector `W[t,j,:]`, corresponding to `w[:,j,t]` in Table A1. With `s = 2**l` the regularizer sums the following terms on all four layers. Biases are unpenalized.

| Operation | Coefficient | Summands |
|---|---:|---|
| Net clustering | γ₁/s | Frobenius norm of each unordered task pair difference |
| Neuron clustering | γ₁s | Euclidean norm of each row of each task pair difference |
| Neuron selection | γ₂s | Euclidean norm of each incoming row |
| Weight selection | γ₂/s | Absolute value of each scalar weight |

The full model uses γ₁ = 10⁻⁶ and γ₂ = 10⁻⁵ as in the figure experiment. Feature-only sets γ₁ = 0 and task-only sets γ₂ = 0. Starting at 0 matches the demo's exponent convention while retaining the Table A1 norms and axes. This changes the relative strength of all four terms. We reuse the [diagonal proximal solver](V2_DEEP.md) for 200 epochs, batch size 128 and Adam learning rate .001. BCE and both task terms use minibatch updates. The two feature terms use the epoch-end Adam metric and a joint sparse-group proximal step with 28 bisections. This delayed update approximates regularization over each epoch. The proximal subproblem can yield exact zeros. There is no thresholding for reporting or extra support projection.

Weight sparsity counts all exactly zero entries, including zeros in empty rows. Neuron sparsity counts rows with every incoming weight zero. An unpenalized bias can still produce a constant output there. These diagnostics do not measure physical model size.

## Correlations and alignment

For each layer we average Pearson correlations of flattened matrices over unordered task pairs. The main neuron statistic averages all valid aligned row and task-pair correlations. Constant vectors have undefined correlation and are excluded. The raw records include all row means and valid pair counts, plus the fixed row at index 0 as a reproducible example. No neurons are sorted, matched or selected by their observed correlations.

Network correlation need not follow the neuron average. For two task matrices A and B with d inputs per row, center each row to obtain aⱼ and bⱼ. Let mⱼ and nⱼ denote the row means minus the respective matrix means. Let D be the product of the two globally centered Frobenius norms. Then

```
net_r = sum_j dot(a_j, b_j) / D + d * sum_j m_j * n_j / D
      = net_within              + net_between
```

The code checks this identity pair by pair. The supplementary norm-weighted row correlation divides the first numerator by the sum of products of the corresponding row norms and then averages over valid task pairs. Neither the row weights nor the row-mean term occurs in the simple neuron average.

Each task's hidden neurons can be permuted independently if the same permutation is applied to the corresponding columns of the next layer. This preserves all logits. As a reference, we compute the exact expected network correlation over such random permutations. In layer 1 the input columns are fixed. Replace each globally centered matrix by its average row repeated for every output to compute the expected numerator, keeping the original denominator. Later layers allow independent row and column permutations, giving expected correlation zero. The excess over this reference is a diagnostic for index alignment. It is not a significance test.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v3_structure --data-dir data --out rerun
python -m experiments.v3_structure_summary --out rerun
python -m experiments.v3_single --out rerun
python -m unittest tests.test_v3_structure -v
```

The summary requires exactly 60 paired records. Use `--skip-plot` on the summary command if Matplotlib is unavailable. For the archived run the fits ran in parallel with temporary checkpoints. The command above runs them sequentially. A separate refit of the primary full model on seed 4101 reproduced every checkpoint tensor exactly. Timings are descriptive on a shared host.

- [All fitted models' diagnostics](../results/v3_structure.jsonl) include per-task AUCs, row profiles, valid counts and parameter settings.
- [Layer means and sample SDs](../results/v3_structure_layers.csv) give the sample count of each statistic.
- [Direction checks](../results/v3_structure_trends.csv) distinguish strict adjacent changes from changes between the first and last layer.
- [Paired contrasts](../results/v3_structure_contrasts.csv) subtract each control from the full fit within each split.
- [Operator values](../results/v3_structure_penalties.csv) report raw means, splitwise full/control ratios and the count of lower full-model values.
- [Predictive metrics](../results/v3_structure_scores.csv) use the same final checkpoints as the structure diagnostics.
