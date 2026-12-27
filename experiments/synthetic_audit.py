"""Replay selected SSMTLm fits and assess exact support separately from ranking."""
import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.synthetic import generate, write_csv
from ssmtl.shallow import Problem


def support_stats(coef, truth, active):
    """Exact support of the fitted matrix; no threshold, top-k or pruning."""
    nonzero = coef != 0
    pos = truth != 0
    selected = np.any(nonzero, axis=1)
    correct_rows = np.count_nonzero(selected[active])
    correct_entries = np.count_nonzero(nonzero & pos)
    return dict(
        exact_zero_fraction=1 - np.mean(nonzero),
        zero_rows=np.count_nonzero(~selected),
        row_precision=correct_rows / max(1, selected.sum()),
        row_recall=correct_rows / len(active),
        entry_precision=correct_entries / max(1, nonzero.sum()),
        entry_recall=correct_entries / pos.sum(),
        energy_off_support=np.sum(coef[~pos] ** 2) / max(1e-30, np.sum(coef ** 2)),
    )


def replay(row):
    scenario, seed = row["scenario"], int(row["seed"])
    X, y, truth, active = generate(scenario, seed)
    problem = Problem(list(X), list(y), intercept=False)
    model = problem.fit(
        gamma1=float(row["gamma1"]), gamma2=float(row["gamma2"]),
        h=int(row["h"]), phi=float(row["phi"]), mode="full",
        max_iter=int(row["iterations"]), tol=1e-5,
    )
    coef = model.coef_
    error = np.linalg.norm(coef - truth) / np.linalg.norm(truth)
    # Catch solver or data changes before combining rows from different runs.
    if not np.isclose(error, float(row["relative_coef_error"]), rtol=1e-6, atol=1e-9):
        raise RuntimeError(f"Replayed coefficient error differs for {scenario} {seed}")
    # In rMTFL every outlier entry is almost surely active. To evaluate
    # sparse inlier recovery, restrict only the SCORING step to those tasks.
    tasks = 20 if scenario == "rMTFL" else coef.shape[1]
    stats = support_stats(coef[:, :tasks], truth[:, :tasks], active)
    return dict(
        scenario=scenario, seed=seed, evaluated_tasks=tasks,
        converged=int(model.converged_), residual=model.residual_,
        full_matrix_zero_fraction=np.mean(coef == 0),
        **stats,
    )


def run(path):
    with open(path / "synthetic.csv", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["method"] == "SSMTLm"]
    if not rows:
        raise ValueError("No SSMTLm fits available for audit")
    write_csv(path / "synthetic_audit.csv", [replay(row) for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"),
                        help="Folder containing synthetic.csv")
    with threadpool_limits(limits=1):
        run(parser.parse_args().output)
