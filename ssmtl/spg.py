"""Alternative smoothed accelerated solver (Section 5, Supplement Algorithm 1).

The Table 1 squared element differences are already smooth. Only the
three nonsmooth terms need the dual projection in Eq. (7) of the supplement.
The squared loss uses the same units as ssmtl.shallow.Problem.
"""
import numpy as np
from .shallow import Model, weights


def _project(x, axis, mu):
    r = np.linalg.norm(x, axis=axis, keepdims=True)
    b = x / np.maximum(mu, r)
    return b, np.sum(b * (x - .5 * mu * b))


def smooth_penalty_grad(w, edges, params, mu):
    """Evaluate the envelope and gradient. edges is D divided by sqrt(m)."""
    tv, te, fv, fe = params
    m = w.shape[2]
    d = (w @ edges.T) * np.sqrt(m)
    b, f = _project(tv * d, 1, mu)
    g = ((tv * b + 2 * te * d) @ edges) * np.sqrt(m)
    b, group = _project(fv * w, 2, mu)
    g += fv * b
    b = np.clip(fe * w / mu, -1., 1.)
    g += fe * b
    val = f + group + np.sum(te * d**2) + np.sum(b * (fe * w - .5 * mu * b))
    return float(val), g


def fit_spg(problem, gamma1=.001, gamma2=.01, phi=2., h=2, mode='full',
            mu=1e-5, max_iter=2000, tol=1e-6):
    """Accelerated gradient with a spectral step bound and adaptive restart.

    Returns a Model and a history of smoothed objectives at accepted iterates.
    Convergence uses the scaled infinity norm of the gradient, which is
    independent of the step size. Unlike ADMM, a fixed positive mu typically leaves near-zero coefficients.
    """
    if mu <= 0 or max_iter < 1 or tol < 0 or not np.isfinite([mu, tol]).all():
        raise ValueError("Invalid smoothing or stopping parameters")
    params = weights(gamma1, gamma2, phi, h, mode)
    tv, te, fv, fe = params
    data_lip = h * max(np.linalg.norm(x, 2)**2 for x, _ in problem.data)
    reg_lip = np.max(2 * problem.m * te + (problem.m * tv**2 + fv**2 + fe**2) / mu)
    step = 1. / max(1e-12, data_lip + reg_lip)

    def evaluate(w):
        total = w.sum(0)
        f, grad = smooth_penalty_grad(w, problem.edges, params, mu)
        for i, (x, y) in enumerate(problem.data):
            e = x @ total[:, i] - y
            f += .5 * (e @ e)
            grad[:, :, i] += x.T @ e
        return float(f), grad

    z = w = np.zeros((h, problem.p, problem.m))
    history = []
    k = 0
    for it in range(1, max_iter + 1):
        _, g = evaluate(z)
        nxt = z - step * g
        val, accepted_g = evaluate(nxt)
        if history and val > history[-1]:
            k = 0
            _, g = evaluate(w)
            nxt = w - step * g
            val, accepted_g = evaluate(nxt)
        history.append(val)
        change = np.max(abs(accepted_g)) / max(1., np.max(abs(nxt)))
        z = nxt + (k / (k + 3.)) * (nxt - w)
        w = nxt
        k += 1
        if change <= tol:
            break
    bias = problem.ymean - (problem.xmean * w.sum(0)).sum(0)
    return Model(w, bias, it, float(change), bool(change <= tol)), history
