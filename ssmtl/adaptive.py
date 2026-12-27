"""An adaptive extension of matrix GenGL with finite graph fusion.

The pilot uses the four-term SSMTLm penalty. The second fit uses a learned
graph, weighted entry/row norms, the complete quadratic contrast from Table 1
and a diagonal ridge. No variable is excluded from the second optimization.
See experiments/V4_SYNTHETIC.md for the objective and derivation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

from .shallow import Model, Problem


@dataclass
class AdaptivePenalty:
    labels: np.ndarray
    diffuse: np.ndarray
    entry: np.ndarray
    row: np.ndarray
    ridge: np.ndarray
    fusion: float
    quadratic: float


def pilot(x, y):
    """Use two additive components and scalar Eq. (7) contrasts."""
    return Problem(x, y, intercept=False).fit(
        gamma1=.001, gamma2=.01, phi=2., h=2, difference='absolute',
        rho=.1, tol=5.e-4, max_iter=2000)


def _learn_penalty(x, y, w, strength, fusion, quadratic, robust):
    """Infer finite, positive feature penalties from the training pilot."""
    w = np.asarray(w, float)
    if w.ndim != 2 or min(w.shape) < 1 or not np.isfinite(w).all():
        raise ValueError("Expected finite pilot coefficients [features,tasks]")
    if (not np.isfinite([strength, fusion, quadratic]).all() or
            strength <= 0 or min(fusion, quadratic) < 0):
        raise ValueError("Invalid regularization")
    p, m = w.shape
    u = w / np.maximum(np.linalg.norm(w, axis=0), 1.e-12)
    labels = (fcluster(linkage(u.T, method='complete'), .2, criterion='distance')-1
              if m > 1 else np.array([0]))
    for i in np.flatnonzero(~np.any(u, axis=0)):
        labels[i] = m+i
    # A minority of tasks may put much of their energy outside the rows
    # favored by typical tasks. First estimate a common feature scale, then
    # check each singleton by the residual from a weighted ridge fit.
    single = np.bincount(labels)[labels] == 1
    diffuse = np.zeros(m, dtype=bool)
    if robust and single.any() and x.shape[1] < p:
        typical = np.sqrt(p)*np.median(np.abs(u), axis=1)
        background = 1/(1+(typical/.55)**8)
        suspect = (np.linalg.norm(u*background[:, None], axis=0) > .6) & single
        if 2*suspect.sum() < m:
            energy = np.sqrt(p*np.mean(u[:, ~suspect]**2, axis=1))
            variance = 1.e-4 + 1 - 1/(1+(energy/.9)**10)
            gram = (x*variance) @ x.transpose(0, 2, 1)
            r = .5*np.linalg.solve(gram+.5*np.eye(x.shape[1]), y[..., None])[:, :, 0]
            diffuse = (np.linalg.norm(r, axis=1) > .15*np.linalg.norm(y, axis=1)) & single
            if 2*diffuse.sum() >= m:
                diffuse[:] = False
    shared = np.sqrt(p*np.mean(u[:, ~diffuse]**2, axis=1))
    evidence = np.repeat((shared/(.7*(1+diffuse.mean())))[:, None], m, axis=1)
    for label in np.unique(labels):
        ix = labels == label
        if ix.sum() > 1:
            evidence[:, ix] = np.abs(np.mean(u[:, ix], axis=1, keepdims=True))*np.sqrt(p)/.45
    # Continuous adaptive weights, no screening or post-fit threshold.
    background = 1/(1+evidence**12)
    entry = strength*(1.e-6 + background*(~diffuse))
    row = strength*(1.e-4 + .3*background.min(axis=1))
    ridge = .04*diffuse/(4-3*background)
    return AdaptivePenalty(labels, diffuse, entry, row, ridge, fusion, quadratic)


def _prox(w, step, reg):
    z = np.sign(w)*np.maximum(0., np.abs(w)-step*reg.entry)
    norm = np.maximum(np.linalg.norm(z, axis=1), 1.e-30)
    return z*np.maximum(0., 1-step*reg.row/norm)[:, None]


def _dual_ball(z, bound):
    return z * np.minimum(1., bound/np.maximum(np.linalg.norm(z, axis=0), 1.e-30))


def _solve(x, y, reg, tol, max_iter):
    m, n, p = x.shape
    def grad(w):
        r = (x @ w.T[..., None])[..., 0]-y
        data = (x.transpose(0, 2, 1) @ r[..., None])[..., 0].T/n
        return data + reg.ridge*w + 2*reg.quadratic*(m*w-w.sum(axis=1, keepdims=True))

    lip = np.max(np.linalg.norm(x, 2, axis=(1, 2)))**2/n
    lip += reg.ridge.max()+2*m*reg.quadratic
    step = .99/max(lip, 1.e-12)
    # Candidate consensus on each proposed clique. The row + entry prox
    # preserves this subspace since the entry weights agree within a clique.
    labels = reg.labels if reg.fusion else np.arange(m)
    groups = [np.flatnonzero(labels == t) for t in np.unique(labels)]
    cliques = [g for g in groups if len(g) > 1]

    def average(a):
        if not cliques:
            return a
        out = a.copy()
        for g in cliques:
            out[:, g] = a[:, g].mean(axis=1, keepdims=True)
        return out

    w = v = np.zeros((p, m))
    for k in range(max_iter):
        z = _prox(v-step*average(grad(v)), step, reg)
        momentum = k/(k+3.)
        if np.sum((v-z)*(z-w)) > 0:
            momentum = 0.
        v, w = z+momentum*(z-w), z
        if (k+1) % 10 == 0 or k+1 == max_iter:
            g = grad(w)
            residual = np.max(np.abs(w-_prox(w-step*average(g), step, reg)))/step
            if residual <= tol:
                break
    # Construct one edge subgradient per pair. Its signed sum cancels
    # exactly the within-clique gradient deviations.
    i, j = np.triu_indices(m, 1)
    match = labels[i] == labels[j]
    i, j = i[match], j[match]
    counts = np.bincount(labels)
    dual = (g[:, j]-g[:, i])/counts[labels[i]]
    peak = float(np.max(np.linalg.norm(dual, axis=0), initial=0.))
    steps = k+1
    if peak > reg.fusion:
        # A proposed clique need not be fused. Fall back to the original,
        # unconstrained primal-dual problem instead of imposing equality.
        incidence = np.eye(m)[i]-np.eye(m)[j]
        dual = _dual_ball(dual, reg.fusion)
        dual_step = .45/(step*counts.max())
        for k in range(max_iter):
            z = _prox(w-step*(grad(w)+dual@incidence), step, reg)
            d = _dual_ball(dual+dual_step*((2*z-w)@incidence.T), reg.fusion)
            residual = max(np.max(np.abs(z-w))/step, np.max(np.abs(d-dual))/dual_step)
            w, dual = z, d
            if residual <= tol:
                break
        steps += k+1
    return w, dict(steps=steps, residual=float(residual), converged=int(residual <= tol),
                   groups=len(groups), diffuse=int(reg.diffuse.sum()),
                   edges=len(i), dual_peak=peak, fallback=int(peak > reg.fusion))


def fit_adaptive(x, y, *, strength=.1, fusion=.1, quadratic=1.e-5, robust=True,
                 tol=1.e-6, max_iter=3000, initial=None):
    """Fit a two-stage adaptive GenGL model for centered, equal-size tasks.

    x has shape [tasks, observations, features], y is [tasks, observations].
    initial optionally reuses the result of pilot(x, y) for matched controls.
    Returns a Model, the adaptive penalty and diagnostics for both stages.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 3 or min(x.shape) == 0 or y.shape != x.shape[:2] or
            not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite x[T,N,P] and y[T,N]")
    if not np.isfinite(tol) or tol <= 0 or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("Invalid solver options")
    fit = pilot(x, y) if initial is None else initial
    if fit.coef_.shape != (x.shape[2], len(x)):
        raise ValueError("Pilot coefficient shape does not match inputs")
    reg = _learn_penalty(x, y, fit.coef_, strength, fusion, quadratic, robust)
    w, info = _solve(x, y, reg, tol, max_iter)
    info.update(pilot_steps=fit.n_iter_, pilot_converged=int(fit.converged_),
                pilot_residual=fit.residual_)
    model = Model(w[None], np.zeros(len(x)), info['steps'], info['residual'],
                  bool(info['converged']) and bool(fit.converged_))
    return model, reg, info
