# One batch of COVER labels

[Sampler and replay](v8_active.py) · [Validation](../results/v8_active_dev.jsonl) · [Test](../results/v8_active.jsonl) · [Summary](../results/v8_active_summary.csv)

This study replaces the two acquisition rounds of [V7](V7_ACTIVE.md) with a single batch. All 1,200 offsets are fixed before the first label request. It needs a separate pool of 24,000 candidate feature vectors. The benchmark evaluator uses labels to construct the natural stratified 400-row validation and 400-row test holdouts, discards the original training assignment and draws the candidate pool without replacement outside both holdouts. The sampling algorithm sees the feature pool and a seed. It receives no labels from unselected candidates or holdouts.

## Sampling

1. Give each candidate base weight one and add three smooth elevation preferences centered at 2,250, 2,750 and 3,450 m. The middle preference applies to the first and third wilderness regions. Reduce weights slightly in common wilderness, soil and 120 m elevation cells. Sample 1,200 initial centers without replacement.
2. Make five passes over the unlabeled frame. Assign each point to a nearby center in scaled terrain coordinates. Distance includes elevation, estimated water elevation, horizontal and vertical distances, hillshade, slope and a large wilderness separation. Shortlist the 12 nearest centers with a k-d tree before including soil mismatch. A center keeps its own row to avoid empty cells on ties.
3. Within each cell replace the center by the member closest to the centroid. The squared soil-code distance is evaluated from the cell's soil frequencies. Each representative is a real row. The shortlist makes the assignment approximate.
4. Request labels for the final representatives together. If any class has fewer than two rows the split is recorded as failed with no retry. Otherwise train the fixed [16-epoch V7 model](V7_COVER.md) with a zero prior adjustment. This isolates the sample design from later changes to the network.

The elevation preferences and distance weights are specific to COVER. Development used training data and validation scores on seeds 12101–12110. We explored multiple rounds of uncertainty sampling, varying emphasis on hard and rare classes, and unlabeled representative selection with different coordinate scales and iteration counts. We chose the final approach with a terrain teacher proxy. The validation replay archives only the selected setting. The actual teacher reached .95302 validation macro AUC and the fitted network reached .95255. Seeds 13101–13120 were reserved for evaluation after selection. Cases can recur across draws of the same public pool.

## V7 network on the selected rows

| Draws | Binary accuracy | Macro AUC ± SD | Top-1 | Four trends | Both predictions and four trends |
|---|---:|---:|---:|---:|---:|
| 13101–13110 | .93218 | .94700 ± .00931 | .76250 | 10/10 | 1/10 |
| 13111–13120 | .93329 | .95089 ± .00778 | .76525 | 10/10 | 1/10 |
| All 20 | .93273 | .94895 ± .00859 | .76388 | 20/20 | 2/20 |

All 30 batches supported fitting. The minimum class count across 20 test draws was four. The teacher averaged .94858 macro AUC. Neural prediction still falls short of the paper's .9566 target by .00765. All 20 fits satisfy both strict adjacent transitions in each structural direction. The median acquisition CPU cost was 1.089 s per test draw on the shared host, including benchmark stratification and frame selection. This is an additional cost before fitting. Timing can vary with host load.

The sampler also accepts `representatives(frame, seed, budget=1600)` for a separate larger fitting budget. No row in this table uses that option. Access to additional features and the nonuniform design limit comparisons with the original randomly drawn samples.

## Reproduce

Run from the repository root. The summary reads the two sets of saved split records and rejects any missing or failed run. To check only the archived experiment, use the summary command with `--out results`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.fetch_large --data-dir data cover
python -m experiments.v8_active --dev --data-dir data --out runs/v8
python -m experiments.v8_active --data-dir data --out runs/v8
python -m experiments.v8_active --summary --out runs/v8
python -m unittest tests.test_v8_active -v
```
