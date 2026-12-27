# Two rounds of label acquisition for COVER

With 1,200 training labels and a separate frame of 24,000 unlabeled feature vectors, active sampling gave mean macro AUC **.94662** on 20 held-out draws. Uniform sampling within the original stratified split gave **.94536**. The active arm won 14 comparisons, but its mean gain of .00126 is small relative to the paired SD of .01027. Both arms fell below the paper's .9566 mean AUC. The larger feature pool makes this a supplementary experiment.

## Label budget

The benchmark evaluator reconstructs the [natural splits](v5_cover.py) using stratification on the public COVER labels. We keep the two 400-row holdouts and discard the original training assignment. We draw 24,000 candidates uniformly without replacement from rows outside both holdouts. Only the evaluator has the original labels. The [acquisition code](v7_active.py) receives the candidate features, a random seed and a callback that reveals the labels of requested offsets.

1. Group candidates by wilderness area and 150 m elevation band. Give each row weight $n^{-0.4}$ where $n$ is its group's size. Sample 700 rows without replacement and request their labels.
2. For each remaining candidate, estimate seven local probabilities $p_k$ from its 24 nearest labeled neighbors using weights $(1+d/600)^{-4}$. The Euclidean distance $d$ uses the scaled terrain coordinates in `_terrain`, including elevation, estimated water elevation, distances to water, roads and fire, vertical distance to water, hillshade, slope, wilderness and soil.
3. Let $c_k$ denote the first-round class counts. Use uncertainty $u=\sum_k p_k(1-p_k)\max(c_k,3)^{-0.95}$. Sample another 500 distinct rows with weights $(u+0.04\bar u)\sqrt{\operatorname{clip}(d_{\min}/600,0.3,2)}$, where $d_{\min}$ is the nearest labeled distance and $\bar u$ is the candidate mean. Fall back to uniform sampling if the first round yields a single class or all weights vanish. Reveal the second batch together.

Each selected label enters training once. If any class has fewer than two examples at the end of the budget, leave-one-out features would be unsupported. The run records the seed and counts as `insufficient_class_support`, skips fitting, and continues without replacement draws. The paired summary rejects panels with any such failures. All 30 recorded draws supported fitting. The minimum final class count across test runs was seven.

The [V7 network](v7_cover.py) uses the same four penalties, training-only evidence map, fixed start and final 16th epoch in both arms. The prior adjustment is zero. Holdout prevalence is logged only. The [classmed](v6_sampling.py) comparator elsewhere uses labels for the full candidate pool, plus validation prevalence for prediction. That protocol achieved .96408 in [V7](../results/v7_cover_classmed.jsonl) with a different information budget.

## Selection and paired measurements

Development on validation seeds 11201–11210 explored feature stratification, unlabeled medoids, different first-round sizes, and uncertainty from neighbors, trees or discriminant scores. We chose the 700/500 neighbor design using a terrain probability proxy. The [validation replay](../results/v7_active_dev.jsonl) archives the selected design only. Mean validation AUC was .94460 for the current V7 teacher and .94143 for the trained network.

The [active](../results/v7_active.jsonl) and [natural](../results/v7_cover_natural.jsonl) test records use seeds 11101–11120 and the full model. The [paired summary](../results/v7_active_summary.csv) includes sample standard deviations and all seven task AUCs. These reconstructed splits can overlap across seeds.

| Metric | Natural | Active | Active wins |
|---|---:|---:|---:|
| Macro binary accuracy | .93241 | .93309 | 11/20 |
| Macro AUC | .94536 | .94662 | 14/20 |
| Top-1 accuracy | .76088 | .76550 | 12/20 |
| Terrain teacher AUC | .94670 | .94678 | 10/20 |
| Class 4 AUC | .99359 | .99755 | 12/20 |
| Class 5 AUC | .92230 | .90649 | 8/20 |
| Class 6 AUC | .96826 | .98113 | 17/20 |

Both models reached .9566 AUC on 2/20 draws. Active selection increased mean training counts for classes 4 and 5 from 5 and 20 to 20.15 and 27.30 respectively. More labeled examples did not ensure higher AUC for class 5. Both arms exhibited the four strict hidden-layer trends jointly on 20/20 draws. With depth, the fraction of zero neurons and the network-level correlation increased while the fraction of zero weights and the neuron-level correlation decreased. These statistics describe the fitted networks on mapped inputs.

Median single-thread acquisition cost was .356 CPU seconds, excluding holdout construction. Each JSON record separates acquisition, feature preparation and training times. These timings on a shared host exclude human labeling and do not establish a speedup.

## Reproduction

From the repository root, use the same numerical thread settings for both designs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v7_cover --data-dir data --out runs/v7 --designs natural
python -m experiments.v7_active --data-dir data --out runs/v7 --dev
python -m experiments.v7_active --data-dir data --out runs/v7
python -m experiments.v7_active --out runs/v7 --summary
python -m unittest tests.test_v7_active -v
```

For a summary from the archived records, use `python -m experiments.v7_active --out results --summary`. The tests check the archived summary, disjoint holdouts, two label requests, independence from unrevealed labels, and the failure path.
