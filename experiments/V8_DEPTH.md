# COVER depth stability across initializations

Using the coefficients of Figures 4–5, **14/20** models satisfy the four strict depth trends with a new initialization on each split. The [V7 figure model](V7_COVER.md) with varying starts reaches **6/20** on the same splits. With one fixed split and ten additional starts the counts are **9/10** and **4/10**. Network correlation already rises with depth before fitting. The controls below distinguish correlation levels from the direction of change.

## Design

The [study](v8_depth.py) holds the [V7 terrain map](v7_map.py), loss, architecture and four nominal penalties constant across the two full models. This is a separate sensitivity study. It uses 1,200 natural training rows, 400 validation rows and 400 test rows per public-data split. There is no prior correction. As in V7, training uses 30% hard labels and 70% soft terrain targets. AUC is the mean across seven one-vs-rest tasks. ACC is mean binary accuracy. Each run scores the last of 14 epochs. No trend loss, pruning masks, row reordering after training or checkpoint selection is used.

We explored random frames, gain distributions, biases, scales, output weights and step sizes using validation AUC and depth statistics on seeds 11301–11312. The selected configuration reaches 12/12 on this development panel. We fixed the settings before scoring seeds 13101–13120, using each split seed for both initialization and a separate minibatch generator. Earlier and later public splits can share observations. The ablations use the first ten test seeds. [Additional starts](../results/v8_depth_starts.jsonl) use initialization seeds 15101–15110 on split 13101, preserving the feature map and shuffle order. These are repeated fits on one test set.

## Initializer and regularization

1. Sample a new orthogonal row frame per hidden layer, with row norm 1/√3, and copy it across tasks. Each aligned neuron receives the seven midpoint quantiles of a lognormal distribution, randomly assigned to the seven tasks. Clip the magnitudes to [.05, 5] and normalize by layer RMS. The log standard deviations are 1.8, .68 and .35. This controls variation in the gain distribution while changing directions and task assignments.
2. Use hidden biases .1, .15 and .015. Give the 25 output coefficients equally spaced midpoint magnitudes with alternating signs. Randomly permute the coefficients, normalize the vector to norm 1/√3, copy it across tasks and use zero output bias. All parameters remain trainable and untied.
3. Multiply the hidden weights by 20, 7 and .82, and the output weights by the reciprocal of their product. Scale each bias by the cumulative product through its layer. Positive homogeneity preserves the initial function of this network before rescaling. The penalties are sensitive to scale. The V7 comparison differs in initialization, gains, bias values and scale, so the performance difference measures the combined change.
4. At each layer ℓ = 1,…,4 take s = 2^ℓ. The network, neuron, row and entry strengths are 10⁻⁶/s, 10⁻⁶s, 10⁻⁵s and 10⁻⁵/s. The [block optimizer](../ssmtl/blocks.py) uses the V7 base rates scaled by the layer factors, plus row multipliers given by the initial gains raised to powers 1.08, .73, 0 and 0.

## Paired results

[Split records](../results/v8_depth.jsonl) and the [summary](../results/v8_depth_summary.csv) include initial and final statistics. A zero row has every incoming weight exactly zero, regardless of bias. Zero entry rates include zero rows. Network Pearson r compares flattened weight matrices. Neuron Pearson r averages corresponding nonconstant rows across all task pairs. Each of the two adjacent changes must be strict within one network.

| Model | Cases | All four | Binary ACC | Macro AUC ± SD | Top-1 |
|---|---:|---:|---:|---:|---:|
| V7 varied, all test splits | 20 | 6 | .93096 | .94249 ± .00940 | .75613 |
| V8 varied, all test splits | 20 | 14 | .93073 | .94284 ± .00843 | .75675 |
| V7 starts on split 13101 | 10 | 4 | .93900 | .94130 ± .00107 | .78850 |
| V8 starts on split 13101 | 10 | 9 | .93893 | .94190 ± .00050 | .78825 |

On the 20 V8 splits, six misses came from the row sparsity transition between layers 2 and 3. Four decreased and two tied. One run reached the .9566 AUC threshold. No run met both prediction targets and all four structural criteria. The change in mean AUC is small and the new model has fewer exact zero rows than the V7 comparator in all three layers on average.

| Stage, 20 split means | Zero rows ↑ | Zero entries ↓ | Network r ↑ | Neuron r ↓ |
|---|---|---|---|---|
| V8 initial | 0 / 0 / 0% | 0 / 0 / 0% | .423 / .685 / .898 | 1 / 1 / 1 |
| V8 fitted | .19 / 5.14 / 7.66% | 27.04 / 17.20 / 8.55% | .429 / .595 / .665 | .941 / .888 / .727 |

## Term removal and initial spread

Each comparison below uses the same ten draws. The first four arms share starts and minibatch order. The last uses identical log standard deviations of .68 for all three hidden layers while keeping the full regularizer.

| Arm | Row trend | Entry trend | Network trend | Neuron trend | All four | AUC |
|---|---:|---:|---:|---:|---:|---:|
| Full | 9 | 10 | 10 | 10 | 9 | .93949 |
| Feature only | 10 | 10 | 10 | 10 | 10 | .93937 |
| Task only | 0 | 0 | 10 | 10 | 0 | .93908 |
| No penalties | 0 | 0 | 10 | 10 | 0 | .93895 |
| Equal gain spread | 10 | 10 | 0 | 10 | 0 | .94020 |

[Paired layer differences](../results/v8_depth_effects.csv) show that adding task penalties to feature-only raises network r in 30/30 layer comparisons and neuron r in 27/30. Adding feature penalties to task-only raises entry sparsity in 30/30 and row sparsity in 25/30 with five ties. Layer measurements from the same fit are dependent. These results support an effect on sharing and sparsity levels. They do not establish that all four penalties are necessary for the trends, that regularization alone explains their directions, or that satisfying the trends ensures a higher AUC.

## Reproduction

Run from the repository root. The summary and tests use archived data only.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.v8_depth --out results --summary
python -m unittest tests.test_v8_depth -v
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v8_depth --data-dir data --out runs/v8
```
