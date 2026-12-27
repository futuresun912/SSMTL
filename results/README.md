# Experiment records

Use [comparison.csv](comparison.csv) for the 18 matched metrics, means, sample standard deviations and published values. The two pass columns compare unrounded means in the specified direction. Use the root reproduction commands to recreate the tables in a new folder.

| Files | Contents |
|---|---|
| `shallow_{dataset}.csv` | Per-split standard results, ablations, fit diagnostics and timings |
| `shallow_summary.csv`, `paired_nmse.csv` | Primary and ablation summaries, paired nMSE comparisons |
| `extended_{dataset}.csv` | Additional kernel or voice feature pipelines |
| `robustness_rf1.csv`, `convergence.csv` | Post-hoc input sensitivity and solver cap checks |
| `deep*.jsonl` | Standard, extended, selected and structural records, including per-task AUCs |
| `deep_summary.csv`, `deep_layers.csv`, `deep_auc_audit.csv` | Deep prediction, structural diagnostics and paired evaluation audit |
| `synthetic*.csv`, `recovery.png` | All synthetic runs, aggregation, exact support and first-seed visualization |
| `*_benchmark.json`, `legacy_probe.json` | Matched microbenchmarks and a separate RF1 legacy timing probe |

Timing numbers come from a shared CPU host. Individual runs and their standard deviations describe these specific repeated splits. They are not confidence intervals for population performance.
