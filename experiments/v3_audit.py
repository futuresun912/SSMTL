"""Compute all primary, mapped, and fixed-hyperparameter ablation summaries."""
import argparse
from pathlib import Path
import numpy as np
from .v2_summary import check, read, save, values, ROOT, REGRESSION
from .v3_shallow import SEEDS, MODES


def summarize(out):
    comparisons, ablations, solvers = [], [], []
    targets = read(ROOT / "results" / "comparison.csv")
    if len({(r["dataset"], r["metric"]) for r in targets}) != 18 or len(targets) != 18:
        raise ValueError("Require all 18 printed targets")
    for name in REGRESSION:
        rows = read(out / f"v3_shallow_{name}.csv")
        if len(rows) != 4*len(SEEDS):
            raise ValueError("Missing or duplicated regression fits")
        for representation, solver in [("raw", "cascade"), ("mapped", "cascade"),
                                       ("mapped", "admm"), ("mapped", "absolute")]:
            subset = check([r for r in rows if r["representation"] == representation and
                            r["solver"] == solver], SEEDS)
            if any(r["variant"] != "full" or r["h"] != "2" or r["dataset"] != name
                   for r in subset):
                raise ValueError("Incorrect model or dataset")
            if representation == "raw":
                base = subset
            solvers.append(dict(dataset=name, representation=representation, solver=solver,
                                n=len(subset), converged=int(values(subset, "converged").sum()),
                                **{k: values(subset, k).mean() for k in (
                                    "nmse", "mae", "ev", "row_zero", "entry_zero",
                                    "seconds", "updates", "residual")}))
        if name in ("rf1", "isolet"):
            controls = read(out / f"v3_ablation_{name}.csv")
            if len(controls) != (len(MODES)-1)*len(SEEDS):
                raise ValueError("Missing or extra controls")
            for variant in MODES:
                sub = base if variant == "full" else check(
                    [r for r in controls if r["variant"] == variant], SEEDS)
                if any(r["dataset"] != name or r["representation"] != "raw" or
                       r["solver"] != "cascade" for r in sub):
                    raise ValueError("Mismatched controls")
                delta = values(sub, "nmse")-values(base, "nmse")
                ablations.append(dict(dataset=name, variant=variant, n=len(sub),
                                      converged=int(values(sub, "converged").sum()),
                                      nmse=values(sub, "nmse").mean(),
                                      nmse_median=np.median(values(sub, "nmse")),
                                      mae=values(sub, "mae").mean(), ev=values(sub, "ev").mean(),
                                      full_wins=int(sum(delta > 1.e-5)),
                                      ties=int(sum(abs(delta) <= 1.e-5)),
                                      full_losses=int(sum(delta < -1.e-5))))
    for ref in targets:
        name, key = ref["dataset"], ref["metric"]
        line = dict(dataset=name, metric=key, direction=ref["direction"], paper=ref["paper"])
        for group in ("primary", "features"):
            if name in REGRESSION:
                raw = read(out / f"v3_shallow_{name}.csv")
                design = "raw" if group == "primary" else "mapped"
                selection = [r for r in raw if r["representation"] == design and r["solver"] == "cascade"]
            else:
                suffix = "_terrain" if name == "cover" and group == "features" else ""
                selection = read(out / f"v3_deep_{name}{suffix}.jsonl")
                for r in selection:
                    if (r["dataset"] != name or r["mode"] != "full" or r["origin"] != 1 or
                            abs(np.mean(r["task_auc"]) - r["auc"]) > 1.e-10):
                        raise ValueError("Invalid deep model or task aggregation")
            a = values(check(selection, SEEDS), key)
            margin = (1 if ref["direction"] == "max" else -1)*(a.mean() - float(ref["paper"]))
            line.update({group: a.mean(), group+"_sd": a.std(ddof=1),
                         group+"_pass": int(margin >= 0), group+"_margin": margin})
        comparisons.append(line)
    return comparisons, ablations, solvers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/v3"))
    directory = parser.parse_args().out
    comparison, ablation, summary = summarize(directory)
    save(directory / "v3_comparison.csv", comparison)
    save(directory / "v3_ablation_summary.csv", ablation)
    save(directory / "v3_shallow_summary.csv", summary)
    for key in ("primary", "features"):
        print(key, sum(r[key+"_pass"] for r in comparison), "/", len(comparison))
