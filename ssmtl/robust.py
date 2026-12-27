"""Noise-aware, finite adaptive GenGL for equal-size centered tasks.

Only X, y and a training-only Eq. (7) pilot are used to derive the weights.
The second solve has the same convex objective family as ssmtl.adaptive.
See experiments/V5_SYNTHETIC.md for assumptions and limitations.
"""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

from .adaptive import AdaptivePenalty, _learn_penalty, _solve
from .shallow import Model, Problem


def _pilot_rho(x, y):
    """Smaller ADMM penalty when task marginal gradients align."""
    xy = (x.transpose(0, 2, 1) @ y[..., None])[:, :, 0]
    directions = xy/np.maximum(np.linalg.norm(xy, axis=1, keepdims=True), 1.e-12)
    alignment = len(y)*np.linalg.norm(directions.mean(axis=0))**2
    return float(.1/np.sqrt(np.clip(alignment, 1., 16.)))


def robust_pilot(x, y):
    """An inexact Eq. (7) pilot with data-dependent ADMM rho."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return Problem(x, y, intercept=False).fit(
        gamma1=.001, gamma2=.01, phi=2., h=2, difference='absolute',
        rho=_pilot_rho(x, y), tol=.002, max_iter=2000)


def _residual_scales(x, y, variance, ridge=.1):
    """Estimate training noise via a ridge residual and its effective degrees of freedom.

    For R = ridge*(X diag(v) X.T + ridge*I)^(-1) and independent white
    noise e, E||Re||² = sigma² ||R||_F² conditional on fixed X and v.
    Variance estimation here is heuristic because v depends on the pilot.
    """
    gram = (x*variance.T[:, None, :]) @ x.transpose(0, 2, 1)
    residual = ridge*np.linalg.inv(gram+ridge*np.eye(x.shape[1]))
    r = (residual @ y[:, :, None])[:, :, 0]
    scale = np.linalg.norm(r, axis=1)/np.linalg.norm(residual, axis=(1, 2))
    # Continuous weighted ridge estimates, solely for refining penalties.
    corrected = variance * (x.transpose(0, 2, 1) @ r[..., None])[:, :, 0].T/ridge
    return scale, corrected


def _unit_columns(w):
    return w/np.maximum(np.linalg.norm(w, axis=0), 1.e-12)


def _pool(x, y, ix):
    """Ridge center of the proposed group, using its own samples only."""
    design = x[ix].reshape(-1, x.shape[-1])
    targets = y[ix].ravel()
    return np.linalg.solve(design.T @ design+.1*np.eye(x.shape[-1]), design.T @ targets)


def _refine(x, y, labels, diffuse, sigma):
    """Offer isolated tasks a group if its members predict their responses.

    All candidate group fits predate any attachment. Ambiguous matches and
    groups without enough data to fit a stable center are skipped.
    """
    labels = labels.copy()
    ids, counts = np.unique(labels, return_counts=True)
    m, n, p = x.shape
    candidates = ids[(counts > 1) & (counts*n >= 2*p)]
    isolated = np.flatnonzero(np.bincount(labels)[labels] == 1)
    if not len(candidates) or not len(isolated):
        return labels
    centers = np.column_stack([_pool(x, y, labels == j) for j in candidates])
    err = np.linalg.norm(x[isolated] @ centers-y[isolated, :, None], axis=1)/np.sqrt(n)
    rms = np.linalg.norm(y[isolated], axis=1)/np.sqrt(n)
    match = err < np.minimum(2*sigma, .25*rms)[:, None]
    keep = (match.sum(axis=1) == 1) & ~diffuse[isolated]
    labels[isolated[keep]] = candidates[match[keep].argmax(axis=1)]
    return labels


def _regularizer(x, y, w, strength, fusion, quadratic, calibrate, refine):
    m, n, p = x.shape
    base = _learn_penalty(x, y, w, strength, .1 if fusion is None else fusion, quadratic, True)
    background = (base.entry/strength - 1.e-6).clip(0., 1.)
    # Suspected dense tasks must be evaluated against shared coordinates,
    # rather than the unrestricted basis used by their final fit.
    background[:, base.diffuse] = background[:, ~base.diffuse].min(1, keepdims=True)
    scales, smooth = _residual_scales(x, y, 1.e-5+1-background)
    diffuse = base.diffuse & (scales > 3*np.median(scales))
    sigma = float(np.median(scales[~diffuse]))
    rms = np.median(np.linalg.norm(y[~diffuse], axis=1))/np.sqrt(n)
    diameter = .2 + min(.1, sigma/max(1.e-12, rms))
    u = _unit_columns(w)
    labels = (fcluster(linkage(u.T, method='complete'), diameter, criterion='distance')-1
              if m > 1 else np.array([0]))
    for j in np.flatnonzero(diffuse | ~np.any(w, axis=0)):
        labels[j] = m+j

    if refine:
        proposed = labels
        labels = _refine(x, y, proposed, diffuse, sigma)
    polished = _unit_columns(smooth)
    shared = np.sqrt(p*np.mean(polished[:, ~diffuse]**2, axis=1))
    evidence = np.repeat((shared/(.7*(1+diffuse.mean())))[:, None], m, axis=1)
    min_group = None
    for label in np.unique(labels):
        ix = labels == label
        if ix.sum() > 1:
            min_group = int(ix.sum()) if min_group is None else min(min_group, int(ix.sum()))
            if refine and ix.sum()*n >= 2*p:
                mu = _unit_columns(_pool(x, y, ix)[:, None])
            else:
                mu = np.mean(polished[:, ix], axis=1, keepdims=True)
            evidence[:, ix] = np.abs(mu)*np.sqrt(p)/.45

    # A common floor for background entry penalties. Use the same scale
    # within every clique to preserve the graph solver's consensus invariant.
    bound = float(sigma*np.sqrt(2*np.log(2*p*m/.05))*np.linalg.norm(x, axis=1).max()/n)
    level = max(strength, bound) if calibrate else strength
    bg = 1/(1+evidence**12)
    entry = strength*1.e-6 + level*bg*(~diffuse)
    # Dense-task energy reduces shrinkage of whole rows. Their ordinary-task
    # entries still have the full feature selection penalty.
    dense = p*np.sum(u[:, diffuse]**2, axis=1)
    row = strength*(1.e-4+.3*bg.min(axis=1)/(1+dense))
    if fusion is None:
        fusion = max(.1, 2.5*sigma*np.sqrt(p/n)/min_group) if min_group else .1
    ridge = .04*diffuse/(4-3*bg)
    reg = AdaptivePenalty(labels, diffuse, entry, row, ridge, fusion, quadratic)
    info = dict(sigma=sigma, diameter=diameter, level=level, fusion=fusion,
                suspected=int(base.diffuse.sum()))
    if refine:
        info['added'] = int(np.sum(labels != proposed))
    return reg, info


def fit_robust(x, y, *, strength=.1, fusion=None, quadratic=1.e-5,
               calibrate=True, refine=False, tol=1.e-6, max_iter=3000, initial=None):
    """Fit noise-aware adaptive GenGL to x[T,N,P], y[T,N], without an intercept.

    The estimator assumes similarly scaled tasks with a minority of diffuse
    columns. Set calibrate=False to ablate just the entry-level noise floor.
    initial can be a previously computed training pilot on the same X and y.
    Set fusion to a nonnegative scalar to override the learned fusion level.
    refine=True adds training-only predictive checks for singleton tasks
    and pooled feature evidence for sufficiently large groups.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 3 or min(x.shape) == 0 or y.shape != x.shape[:2]
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite x[T,N,P] and y[T,N]")
    if (not np.isfinite([strength, quadratic, tol]).all() or
            (fusion is not None and (not np.isfinite(fusion) or fusion < 0)) or
            strength <= 0 or quadratic < 0 or tol <= 0 or
            not isinstance(max_iter, int) or max_iter < 1):
        raise ValueError("Invalid regularization or solver options")
    init = robust_pilot(x, y) if initial is None else initial
    if init.coef_.shape != (x.shape[2], len(x)):
        raise ValueError("Pilot coefficient shape does not match inputs")
    reg, diag = _regularizer(x, y, init.coef_, strength, fusion, quadratic, calibrate, refine)
    w, info = _solve(x, y, reg, tol, max_iter)
    info.update(**diag, pilot_steps=init.n_iter_, pilot_converged=int(init.converged_),
                pilot_residual=init.residual_)
    model = Model(w[None], np.zeros(len(x)), info['steps'], info['residual'],
                  bool(info['converged']) and bool(init.converged_))
    return model, reg, info
