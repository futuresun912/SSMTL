"""Section 5 and supplementary Algorithm 1, with serial residual updates."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import eigvalsh

from .gengl import GenGL, ssmtl_terms
from .shallow import Model


@dataclass
class Trace:
    objective: list
    smoothing: float
    steps: tuple
    group_count: int
    gradient_inf: float


def _spectrum(x):
    # The smaller Gram system gives the same largest squared singular value.
    gram = x.T @ x if x.shape[0] >= x.shape[1] else x @ x.T
    n = len(gram)
    return float(eigvalsh(gram, subset_by_index=[n-1, n-1], check_finite=False)[0])


def _least_squares(problem, coef):
    g = np.empty_like(coef)
    value = 0.
    for k, (a, b) in enumerate(problem.data):
        residual = a @ coef[:, k] - b
        g[:, k] = a.T @ residual
        value += .5 * (residual @ residual)
    return value, g


def fit_cascade(problem, gamma1=.001, gamma2=.01, phi=2., h=2, *,
                mode="full", difference="squared", regularizers=None,
                epsilon=.01, mu=None, eta=None, step_rule="supplement",
                max_iter=2000, tol=1.e-4, init=None):
    """Fit an additive decomposition using one Algorithm 1 update per block per sweep.

    The h=1 case implements the printed accelerated iteration directly. For
    h>1, fix the other components at their latest values during each update.
    The paper describes a cascade without specifying an inner-loop schedule.

    Use regularizers=[GenGL(...), ...] to override the h Table 1 terms.
    By default pool all nonsmooth groups for mu = epsilon / group_count.
    If supplied, eta is the literal parameter in the indicated equation.
    The quadratic in supplementary Eq. (8) gives a step eta/4, while the
    main-text rule uses eta. By default both use an effective 0.49/L.
    """
    if (not isinstance(h, int) or h < 1 or not isinstance(max_iter, int) or max_iter < 1
            or not math.isfinite(tol) or tol < 0 or step_rule not in ("supplement", "main")):
        raise ValueError("Invalid component count, iterations, tolerance or step rule")
    shape = (problem.p, problem.m)
    if regularizers is None:
        regularizers = [GenGL(shape, ssmtl_terms(2, gamma1, gamma2, phi, level,
                                               mode, difference)) for level in range(1, h+1)]
    if len(regularizers) != h or any(p.shape != shape for p in regularizers):
        raise ValueError("Expected h penalties with the same shape as the task matrix")
    count = sum(p.groups for p in regularizers)
    if mu is None:
        mu = epsilon / max(count, 1)
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError("mu or epsilon must be finite and positive")
    w = np.zeros((h, *shape)) if init is None else np.array(init, dtype=float, copy=True)
    if w.shape != (h, *shape) or not np.isfinite(w).all():
        raise ValueError("Expected finite initial components [h, features, tasks]")
    lip = max(_spectrum(x) for x, _ in problem.data)
    bounds = [max(lip + p.lipschitz(mu), 1.e-14) for p in regularizers]
    if eta is None:
        steps = tuple(.49 / b for b in bounds)
    else:
        step = eta / 4 if step_rule == "supplement" else eta
        if not math.isfinite(step) or step <= 0 or step*max(bounds) > 1.+1.e-12:
            raise ValueError("Use a finite step in (0, 1/L] or let the solver choose")
        steps = (step,)*h

    extrapolated = w.copy()
    history = []
    theta = 1.
    for k in range(max_iter):
        total = w.sum(0)
        theta_next = 2./(k+3)
        momentum = (1-theta)*theta_next/theta
        for j, reg in enumerate(regularizers):
            others = total - w[j]
            anchor = extrapolated[j]
            _, grad = _least_squares(problem, others + anchor)
            _, penalty_grad = reg.value_grad(anchor, mu)
            w[j] = anchor - steps[j]*(grad + penalty_grad)
            # Supplement line 6 uses the previous EXTRAPOLATED point.
            extrapolated[j] = w[j] + momentum*(w[j]-anchor)
            total = others + w[j]
        theta = theta_next
        value, g = _least_squares(problem, total)
        stationarity = 0.
        for reg, component in zip(regularizers, w):
            v, gp = reg.value_grad(component, mu)
            value += v
            stationarity = max(stationarity, float(np.max(np.abs(g+gp))))
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite objective. Check the scale and step size")
        change = (abs(value-history[-1])/max(abs(history[-1]), 1.e-15)
                  if history else math.inf)
        history.append(float(value))
        if change <= tol:
            break

    bias = problem.ymean - (problem.xmean * w.sum(0)).sum(0)
    model = Model(w, bias, k+1, float(change), bool(change <= tol))
    return model, Trace(history, mu, steps, count, stationarity)
