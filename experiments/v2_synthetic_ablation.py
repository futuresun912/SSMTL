"""Remove one family of pilot penalties while retaining selection and refit."""
import argparse
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from .synthetic import generate, write_csv, SIZES
from .v2_synthetic import score, summarize, SERIES
from .v2_synthetic_refit import refit


def run(out, modes):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in modes:
        records = []
        for scenario in SIZES:
            for series, seeds in SERIES.items():
                for seed in seeds:
                    x, y, truth, active = generate(scenario, seed)
                    start = perf_counter()
                    proposal, _, _, info = refit(x, y, mode)
                    elapsed = perf_counter()-start
                    metrics = score(scenario, proposal.coef, proposal.priors, truth, active, seed)
                    entry = dict(series=series, scenario=scenario, seed=seed,
                                 method=mode+"+refit", elapsed_s=elapsed, **info, **metrics)
                    records.append(entry)
            write_csv(out / f"v2_synthetic_{mode}.csv", records)
            print(mode, scenario, len(records), flush=True)
        rows.extend(records)
    if len(modes) == 2:
        write_csv(out / "v2_synthetic_ablations_summary.csv", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--mode", choices=("feature", "task"), nargs="+",
                        default=["feature", "task"])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out, args.mode)
