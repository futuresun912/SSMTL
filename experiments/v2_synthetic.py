"""Paired synthetic support audit, including a second block of independent seeds."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .synthetic import generate, evaluate, write_csv, plot_recovery, SIZES
from .synthetic_audit import support_stats
from .v2_synthetic_refit import refit, restricted_fit

SERIES = {"paired": tuple(range(2023, 2033)), "fresh": tuple(range(3101, 3111))}
METRICS = ("fresh_nmse", "inlier_nmse", "outlier_nmse", "relative_coef_error",
           "row_ap", "task_ap", "row_precision", "row_recall", "entry_precision",
           "entry_recall", "exact_rows", "exact_entries", "full_matrix_zero_fraction",
           "exact_zero_fraction", "energy_off_support", "pair_f1", "outlier_f1")


def train(x, y):
    """Run all fits without access to the scenario or evaluation quantities."""
    start = perf_counter()
    alternative, _, _, alt_info = refit(x, y, "MinNorm")
    alt_time = perf_counter() - start
    start = perf_counter()
    proposal, pilot, rows, info = refit(x, y)
    build_time = perf_counter() - start
    if proposal.family == "pilot":
        final = pilot
        status = dict(steps=0, residual=np.nan, converged=info["pilot_converged"])
    else:
        final, status = restricted_fit(x, y, proposal)
    total = perf_counter()-start
    return [
        ("MinNorm+refit", alternative.coef, alternative.priors, alt_info, {}, alt_time),
        ("Normalized", pilot, {}, {}, {}, np.nan),
        ("Rows only", rows, {}, {}, {}, np.nan),
        ("SSMTLm+refit", proposal.coef, proposal.priors, info, {}, build_time),
        ("Restricted", final, proposal.priors, info, status, total)
    ]


def f1(a, b):
    return 2*np.count_nonzero(a & b) / max(1, np.count_nonzero(a)+np.count_nonzero(b))


def score(name, w, priors, truth, active, seed):
    metrics = evaluate(name, w, truth, active, seed)
    # The last ten rMTFL columns are dense by design. Only the support
    # diagnostics use the identities of the ordinary tasks at scoring time.
    end = 20 if name == "rMTFL" else w.shape[1]
    stats = support_stats(w[:, :end], truth[:, :end], active)
    exact_rows = np.array_equal(np.any(w[:, :end] != 0, axis=1),
                                np.any(truth[:, :end] != 0, axis=1))
    exact_entries = np.array_equal(w != 0, truth != 0)
    pair, outlier = np.nan, np.nan
    if name == "MeTaG":
        i, j = np.triu_indices(w.shape[1], 1)
        pair = f1(np.all(w[:, i] == w[:, j], axis=0),
                  np.all(truth[:, i] == truth[:, j], axis=0))
    if name == "rMTFL":
        tasks = np.arange(w.shape[1])
        outlier = f1(np.isin(tasks, list(priors)), tasks >= end)
    return dict(**metrics, **stats, exact_rows=int(exact_rows), exact_entries=int(exact_entries),
                full_matrix_zero_fraction=np.mean(w == 0), pair_f1=pair, outlier_f1=outlier)


def summarize(rows):
    table = []
    for key in dict.fromkeys((r["series"], r["scenario"], r["method"]) for r in rows):
        group = [r for r in rows if (r["series"], r["scenario"], r["method"]) == key]
        entry = dict(series=key[0], scenario=key[1], method=key[2], runs=len(group))
        for metric in METRICS:
            values = [r[metric] for r in group]
            entry[metric] = np.mean(values)
        nmse = [r["fresh_nmse"] for r in group]
        entry["fresh_nmse_sd"] = np.std(nmse, ddof=1) if len(group) > 1 else np.nan
        table.append(entry)
    return table


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    records, panels = [], {}
    for name in args.scenarios:
        for series in args.series:
            for seed in SERIES[series][:args.repeats]:
                x, y, truth, active = generate(name, seed)
                fits = train(x, y)
                if args.plot and series == args.series[0] and seed == SERIES[series][0]:
                    panels[name] = {"Ground truth": truth, "Scaled SSMTLm": fits[1][1],
                                    "SSMTLm+refit": fits[3][1], "Restricted": fits[-1][1]}
                for method, w, priors, info, status, elapsed in fits:
                    entry = dict(series=series, scenario=name, seed=seed, method=method,
                                 elapsed_s=elapsed)
                    for field in ("validation_nmse", "selected", "refitted", "candidates",
                                  "pilot_steps", "pilot_converged", "groups", "inferred_dense"):
                        entry[field] = info.get(field, "")
                    for field in ("steps", "residual", "converged"):
                        entry[field] = status.get(field, "")
                    entry.update(score(name, w, priors, truth, active, seed))
                    records.append(entry)
                print(name, seed, entry["selected"], entry["groups"],
                      entry["inferred_dense"], entry["exact_rows"], entry["pair_f1"],
                      entry["outlier_f1"], f'{entry["fresh_nmse"]:.7f}', flush=True)
                write_csv(args.out / "v2_synthetic.csv", records)
        write_csv(args.out / "v2_synthetic_summary.csv", summarize(records))
    if args.plot:
        plot_recovery(panels, SERIES[args.series[0]][0], args.plot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--series", choices=tuple(SERIES), nargs="+", default=list(SERIES))
    parser.add_argument("--scenarios", choices=tuple(SIZES), nargs="+", default=list(SIZES))
    parser.add_argument("--repeats", type=int, default=10, choices=range(1, 11))
    with threadpool_limits(limits=1):
        run(parser.parse_args())
