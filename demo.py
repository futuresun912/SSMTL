"""Run a data-free example or evaluate the original authors' MAT layouts."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from ssmtl import Problem, fit_cascade, fit_hybrid
from ssmtl.mat import read_cover, read_rf1
from experiments.shallow import metrics, standardize


def regression(path, solver="admm", difference="squared"):
    if path:
        train, test = read_rf1(path)
    else:
        from experiments.synthetic import generate
        x, y, w, _ = generate('GL', 2023)
        train = (x, y)
        tx = np.random.default_rng(42).normal(size=(10, 100, 80))
        test = (tx, [a @ b for a, b in zip(tx, w.T)])
    train, test = standardize([train, test])
    problem = Problem(*train)
    params = dict(gamma1=.001/600 if path else .0001, gamma2=1./600 if path else .05,
                  difference=difference)
    if solver == "cascade":
        fit, trace = fit_cascade(problem, **params, mu=1.e-4)
        print("Nonsmooth groups", trace.group_count, "effective steps", trace.steps)
        print("Final smooth objective", trace.objective[-1], "gradient infinity norm", trace.gradient_inf)
    elif solver == "hybrid":
        fit, trace = fit_hybrid(problem, gamma1=params["gamma1"], gamma2=params["gamma2"])
        print("Original objective", trace.objective, "pairs inside radius", trace.smooth_pairs)
    else:
        fit = problem.fit(**params)
    print("Test scores", metrics(test[1], fit.predict(test[0])))
    print("Iterations", fit.n_iter_, "converged", fit.converged_)
    print("Exact zero fraction", np.mean(fit.coef_ == 0))


def classification(path, epochs, device):
    import torch
    from ssmtl.deep import SoftSharingMLP
    from ssmtl.gengl_torch import deep_penalty
    torch.manual_seed(2023)
    torch.set_num_threads(1)
    (x, y), (v, labels) = read_cover(path)
    loc, sd = x.mean(1, keepdims=True), x.std(1, keepdims=True)
    sd[sd < 1e-8] = 1
    train = torch.as_tensor((x-loc)/sd, device=device)
    target = torch.as_tensor(y, device=device).float()
    model = SoftSharingMLP(54, 7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    for _ in range(epochs):
        for idx in torch.randperm(len(y), device=device).split(128):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(train[:, idx]), target[idx])
            (loss + deep_penalty(model.weights, 1.e-6, 1.e-6)).backward()
            opt.step()
    with torch.no_grad():
        logits = model(torch.as_tensor((v-loc)/sd, device=device)).cpu().numpy()
    print("Macro binary accuracy", ((logits > 0) == labels).mean())
    print("Macro OVR AUC", roc_auc_score(labels, logits, average="macro"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--rf1", type=Path, help="Original 01_rf1_1000.mat")
    group.add_argument("--cover", type=Path, help="Original 01_COVER_2000.mat")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="cpu")
    p.add_argument("--solver", choices=["admm", "cascade", "hybrid"], default="admm",
                   help="Use cascade for Algorithm 1 or hybrid for partial smoothing.")
    p.add_argument("--difference", choices=["squared", "absolute"], default="squared",
                   help="Matrix task-entry penalty, Table 1 or scalar Eq. (7)")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        if args.cover:
            if args.solver != "admm" or args.difference != "squared":
                p.error("The matrix solver and difference options do not apply to --cover")
            if args.epochs < 1:
                p.error("Need at least one epoch")
            classification(args.cover, args.epochs, args.device)
        else:
            if args.solver == "hybrid" and args.difference != "squared":
                p.error("The hybrid solver requires --difference squared")
            regression(args.rf1, args.solver, args.difference)
