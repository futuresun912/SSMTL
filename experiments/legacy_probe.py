"""Time the first three steps of the September 2023 RF1 demo from a local ZIP.

Only execute the exact, reviewed source (SHA-256 checked). Substitute the
in-memory split for the absent MAT file, remove unused optional imports,
silence progress and cap iterations. Do not compare these two different
objectives as if the short legacy probe were a full training run.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from .shallow import load_pool, split, standardize, Problem, score

EXPECTED = "25c6519afff162c076e7158b1e77c933ca46c0de00aa157651c4ce45d1c505d6"


def run(archive, data_dir):
    with ZipFile(archive) as z:
        raw = z.read("ECAI2023_SSMTL-main/demo/shallow_demo.py")
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Unknown source file. Refusing to execute.")
    src = raw.decode().replace("\r\n", "\n")
    src = src.replace("import pandas as pd", "").replace("from matplotlib import pyplot as plt", "")
    src = src.replace("from tqdm import tqdm", "tqdm = lambda x: x")
    src = src.replace("data = io.loadmat('01_rf1_1000.mat')", "data = given_data")
    src = src.replace("epoches = 2000", "epoches = 3")
    src = src.replace("    for ct in tqdm(range(epoches)):", "    started = clock()\n    for ct in tqdm(range(epoches)):")
    src = src.replace("    # calculate metrics", "    duration = clock() - started\n    # calculate metrics")
    src = src.replace("    sub_X_hat = np.zeros", "    init_start = clock()\n    sub_X_hat = np.zeros")
    train, _, test = standardize(split(load_pool(data_dir, "rf1"), "rf1", 2023))
    ns = dict(__name__="__main__", clock=perf_counter, given_data=dict(
        tr_X=train[0], tr_Y=train[1], te_X=test[0], te_Y=test[1]))
    exec(compile(src, "verified/shallow_demo.py", "exec"), ns)
    probe = dict(legacy_steps=ns["ct"]+1, legacy_setup_seconds=ns["started"]-ns["init_start"],
                 legacy_steps_seconds=ns["duration"], legacy_loss=ns["loss_list"])
    # Fixed training parameters, no hyperparameter search in either timing.
    start = perf_counter()
    model = Problem(*train).fit(gamma1=.001/600, gamma2=1/600, phi=2)
    return dict(**probe, solver="ADMM", admm_seconds=perf_counter()-start,
                admm_steps=model.n_iter_, admm_converged=model.converged_,
                admm_test=score(model, test))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        result = run(args.zip, args.data_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "legacy_probe.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)
