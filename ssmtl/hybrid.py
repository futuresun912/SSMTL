"""SSMTLm with exact sparse-group updates and smoothing only on column fusion."""
from dataclasses import dataclass
from math import sqrt, isfinite
import numpy as np

from .shallow import Model, weights, _shrink
from .cascade import _spectrum


@dataclass
class Diagnostics:
    objective: float
    step: float
    radius: float
    smooth_pairs: int
    pair_error_bound: float
    restarts: int


def _task_gradient(w, tv, te, radius):
    """Complete task graph gradient via weighted Laplacians, no p by m² array.

    Each distance r has envelope r²/(2 radius) for r <= radius and
    r - radius/2 otherwise. This is Eq. (13) with mu = radius * tv.
    """
    m = w.shape[-1]
    g = (2*te)*(m*w-w.sum(axis=2, keepdims=True))
    if np.any(tv) and m > 1:
        gram = w.transpose(0, 2, 1) @ w
        d = gram.diagonal(axis1=1, axis2=2)
        d2 = (d[..., None]-gram)+(d[:, None, :]-gram)
        scale = tv / np.sqrt(np.maximum(d2, radius*radius))
        idx = np.arange(m)
        scale[:, idx, idx] = 0.
        # W diag(A 1) - W A, one weighted Laplacian for each component.
        g += w * scale.sum(1, keepdims=True) - w @ scale
    return g


def _data_operator(problem, *, batched=False):
    """Cache a common Gram only if cheap. Otherwise keep the primal design."""
    xs, ys = zip(*problem.data)
    if all(x.shape == xs[0].shape and np.array_equal(x, xs[0]) for x in xs):
        a = xs[0]
        rhs = a.T @ np.stack(ys, axis=1)
        if a.shape[0] >= a.shape[1]:
            gram = a.T @ a
            return lambda b: gram @ b - rhs, _spectrum(a)
        return lambda b: a.T @ (a @ b) - rhs, _spectrum(a)
    rhs = np.column_stack([a.T @ y for a, y in problem.data])
    if batched:
        # Zero padding is exact for X.T @ (X @ b). Keep the original
        # operator for highly imbalanced tasks to bound scratch space.
        n = max(map(len, xs))
        if n*problem.m <= 1.5*sum(map(len, xs)):
            a = np.zeros((problem.m, n, problem.p))
            for j, x in enumerate(xs):
                a[j, :len(x)] = x
            at = a.transpose(0, 2, 1)
            def batch_apply(b):
                v = np.ascontiguousarray(b.T)[..., None]
                return (at @ (a @ v))[..., 0].T - rhs
            return batch_apply, max(_spectrum(x) for x in xs)
    def apply(b):
        grad = np.empty_like(b)
        for j, x in enumerate(xs):
            grad[:, j] = x.T @ (x @ b[:, j])
        return grad - rhs
    return apply, max(_spectrum(x) for x in xs)


def fit_hybrid(problem, gamma1=.001, gamma2=.01, phi=2., h=2, *,
               mode='full', radius=.01, tol=1e-6, max_iter=5000, init=None, batched=False):
    """Solve the squared-contrast model with FISTA and gradient restart.

    Set batched=True to batch similar-sized task designs for the loss
    gradient. Padding changes neither per-task normalization nor the
    step bound. The default retains the independent operator.

    Positive radius bounds smoothing of task-vector distances only. Exact
    zero rows and entries come from the joint proximal operator. The reported
    residual is the infinity norm of the proximal-gradient mapping at the
    returned point, divided by max(1, ||w||_inf).
    """
    if (not isfinite(radius) or radius <= 0 or not isfinite(tol) or tol < 0
            or not isinstance(max_iter, int) or max_iter < 1):
        raise ValueError('Expected positive radius, positive cap and nonnegative tolerance')
    tv, te, fv, fe = weights(gamma1, gamma2, phi, h, mode)
    m = problem.m
    shape = (h, problem.p, m)
    w = np.zeros(shape) if init is None else np.array(init, float, copy=True)
    if w.shape != shape or not np.isfinite(w).all():
        raise ValueError('Expected finite initial weights [components, features, tasks]')
    data, lip = _data_operator(problem, batched=batched)
    bound = m*float(np.max(tv/radius + 2*te)) if m > 1 else 0.
    step = 1./max(h*lip+bound, 1.e-12)

    def advance(z):
        g = _task_gradient(z, tv, te, radius)
        g += data(z.sum(0))
        u = z - step*g
        if np.any(fe):
            u = np.sign(u)*np.maximum(np.abs(u)-step*fe, 0.)
        return _shrink(u, step*fv, 2) if np.any(fv) else u

    z, t, restarts = w, 1., 0
    for k in range(1, max_iter+1):
        nxt = advance(z)
        delta = nxt - w
        if (delta*(z-nxt)).sum() > 0.:
            z, t, restarts = nxt, 1., restarts+1
        else:
            t_next = (1+sqrt(1+4*t*t))/2
            z = nxt + ((t-1)/t_next)*delta
            t = t_next
        w = nxt
        if k % 10 == 0 or k == max_iter:
            residual = np.max(np.abs(advance(w)-w))/(step*max(1., np.max(np.abs(w))))
            if not np.isfinite(residual):
                raise FloatingPointError('Non-finite proximal residual')
            if residual <= tol:
                break
    b = w.sum(0)
    intercept = problem.ymean - (problem.xmean*b).sum(0)
    model = Model(w, intercept, k, float(residual), bool(residual <= tol))
    loss = sum(.5*np.linalg.norm(x @ b[:, j]-y)**2 for j,(x,y) in enumerate(problem.data))
    exact = loss + (fv[:, 0]*np.linalg.norm(w, axis=2)).sum() + (fe*np.abs(w)).sum()
    exact += (te*w*(m*w-w.sum(2, keepdims=True))).sum()
    count = 0
    if np.any(tv):
        from scipy.spatial.distance import pdist
        for block, weight in zip(w, tv.ravel()):
            if weight:
                distances = pdist(block.T)
                count += int((distances < radius).sum())
                exact += weight*distances.sum()
    err = float(tv.sum()*radius*m*(m-1)/4)
    return model, Diagnostics(float(exact), step, radius, count, err, restarts)
