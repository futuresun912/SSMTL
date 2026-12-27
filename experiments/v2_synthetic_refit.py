"""Training-only structural selection and restricted SSMTLm continuation.

The estimator takes only X and y, with no generator ID, support or labels.
All feature vectors share the same scale in the synthetic experiments.
"""
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.special import gammaln
from ssmtl.shallow import Problem, weights, _shrink


@dataclass
class Proposal:
    family: str
    coef: np.ndarray
    groups: np.ndarray
    support: np.ndarray
    # Diagonal prior defining a minimum-norm row space for dense tasks.
    priors: dict


def normalized_pilot(x, y, initializer="SSMTLm"):
    """Scale the training response of each task, then undo in coefficient space."""
    size = np.maximum(np.sqrt(np.mean(y*y, axis=1)), 1.e-12)
    if initializer == "MinNorm":
        w = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(x, y)], axis=1)
        return w, 0, True
    if initializer not in ("SSMTLm", "feature", "task"):
        raise ValueError(initializer)
    fit = Problem(x, y/size[:, None], intercept=False).fit(
        gamma1=1.e-5, gamma2=.01, h=2, phi=2, tol=1.e-5, max_iter=1000,
        # Without the much larger feature penalty, a smaller ADMM rho
        # avoids stalling the consensus variables at the iteration cap.
        rho=.001 if initializer == "task" else .2,
        mode="full" if initializer == "SSMTLm" else initializer)
    return fit.coef_ * size, fit.n_iter_, fit.converged_


def _unit(w):
    return w / np.maximum(np.linalg.norm(w, axis=0), 1.e-12)


def row_path(x, y, pilot):
    """Rank by pilot row energy. Screen all nested supports with a single QR."""
    m, n, p = x.shape
    order = np.argsort(-np.linalg.norm(_unit(pilot), axis=1), kind="stable")
    limit = min(p, n - int(np.ceil(np.sqrt(n))))
    q, _ = np.linalg.qr(x[:, :, order[:limit]], mode="reduced")
    energy = np.maximum(np.sum(y**2, axis=1), 1.e-24)
    added = np.einsum("mnp,mn->mp", q, y)**2
    residual = np.column_stack((energy, energy[:, None]-np.cumsum(added, axis=1)))
    residual = np.maximum(residual / energy[:, None], 1.e-15)
    k = np.arange(limit+1)
    log_count = gammaln(p+1.) - gammaln(k+1.) - gammaln(p-k+1.)
    # EBIC-style complexity plus a small-sample correction near interpolation.
    score = (np.mean(np.log(residual), axis=0) + k*np.log(n)/n
             + 2*log_count/(m*n) + 2*k*(k+1)/(n*(n-k-1)))
    best = np.argmin(score)
    return order[:best], residual[:, best]


def _sparse_fit(x, y, index, regular):
    w = np.zeros((x.shape[2], len(y)))
    for i in np.flatnonzero(regular):
        w[index, i] = np.linalg.lstsq(x[i][:, index], y[i], rcond=None)[0]
    return w


def _ordinary(residual):
    return residual <= max(.005, 8*np.median(residual))


def row_refit(x, y, pilot, robust=True):
    """Shared-row least squares with optional heterogeneous residual handling."""
    m, n, p = x.shape
    index, residual = row_path(x, y, pilot)
    regular = np.ones(m, dtype=bool)
    if robust and n < p and not _ordinary(residual).all():
        regular = _ordinary(residual)
        index, _ = row_path(x[regular], y[regular], pilot[:, regular])
        trial = _sparse_fit(x, y, index, np.ones(m, dtype=bool))
        error = np.einsum("mnp,pm->mn", x, trial)-y
        regular = _ordinary(np.sum(error**2, axis=1) / np.maximum(np.sum(y**2, axis=1), 1.e-24))
    w = _sparse_fit(x, y, index, regular)
    mask = np.zeros_like(w, dtype=bool)
    mask[index, :] = True
    priors = {}
    if not regular.all():
        shared = np.mean(w[index][:, regular]**2) if len(index) else 0.
        for i in np.flatnonzero(~regular):
            # Estimate diagonal prior from the ordinary tasks and observed
            # response energy. Floor background energy at half the total.
            energy = max(np.mean(y[i]**2), 1.e-12)
            background = max(energy-shared*len(index), .5*energy)/p
            variance = np.full(p, background)
            variance[index] += shared
            basis = np.sqrt(variance)
            # Weighted minimum norm is stable even if a design loses rank.
            w[:, i] = basis * np.linalg.lstsq(x[i]*basis, y[i], rcond=None)[0]
            mask[:, i] = True
            priors[i] = variance
    return Proposal("dense" if priors else "rows", w, np.arange(m), mask, priors)


def _pool(x, y, groups, prune=True):
    """Fit joint coefficients for each inferred group of tasks."""
    m, n, p = x.shape
    labels = np.unique(groups)
    w = np.zeros((p, m))
    mask = np.zeros_like(w, dtype=bool)
    for label in labels:
        member = groups == label
        a, b = x[member].reshape(-1, p), y[member].ravel()
        if len(a) <= p + 1:
            return None
        q, r = np.linalg.qr(a, mode="reduced")
        if np.min(np.abs(np.diag(r))) <= 1.e-10:
            return None
        coef = np.linalg.solve(r, q.T @ b)
        selected = np.ones(p, dtype=bool)
        if prune:
            sigma = np.linalg.norm(b-a@coef) / np.sqrt(len(a)-p)
            stderr = sigma*np.linalg.norm(np.linalg.solve(r, np.eye(p)), axis=1)
            selected = np.abs(coef) > np.sqrt(2*np.log(p*p*len(labels))) * stderr
            coef[~selected] = 0.
            coef[selected] = np.linalg.lstsq(a[:, selected], b, rcond=None)[0]
        w[:, member] = coef[:, None]
        mask[:, member] = selected[:, None]
    return Proposal("pooled", w, groups, mask, {})


def partitions(x, y, pilot):
    """Ward cuts, then training-residual reassignment. No prespecified group count."""
    tree = linkage(_unit(pilot).T, method="ward")
    seen = set()
    for cut in tree[tree[:, 2] <= 1., 2]:
        groups = fcluster(tree, cut, criterion="distance")
        # Pool only estimable groups. Resolve fragments by their closest
        # pilot centroid. A cut with no estimable group is skipped.
        labels, counts = np.unique(groups, return_counts=True)
        large = labels[counts*x.shape[1] > x.shape[2]+1]
        if not len(large):
            continue
        if len(large) < len(labels):
            centers = np.stack([_unit(pilot)[:, groups == j].mean(1) for j in large])
            small = ~np.isin(groups, large)
            dist = _unit(pilot)[:, small].T[:, None, :] - centers
            groups[small] = large[np.argmin(np.sum(dist**2, axis=2), axis=1)]
        # Canonical relabeling avoids duplicates from different cut heights.
        groups = np.unique(groups, return_inverse=True)[1]
        if groups.tobytes() in seen:
            continue
        seen.add(groups.tobytes())
        for _ in range(10):
            fit = _pool(x, y, groups, prune=False)
            if fit is None:
                break
            labels, reps = np.unique(groups, return_index=True)
            errors = x @ fit.coef[:, reps] - y[:, :, None]
            changed = labels[np.argmin(np.linalg.norm(errors, axis=1), axis=1)]
            if np.array_equal(changed, groups):
                break
            groups = changed
        fit = _pool(x, y, groups)
        if fit is not None:
            yield fit


def _proposal(w):
    return Proposal("pilot", w, np.arange(w.shape[1]), np.ones_like(w, bool), {})


def validation_error(x, y, w):
    err = np.einsum("mnp,pm->mn", x, w) - y
    return np.mean(np.sum(err**2, axis=1) / np.maximum(np.sum(y**2, axis=1), 1.e-24))


def select(x, y, initializer):
    """Evaluate structural refit candidates on the last 20% of each task."""
    split = 4*x.shape[1]//5
    a, b = x[:, :split], y[:, :split]
    w, _, _ = normalized_pilot(a, b, initializer)
    rows = row_refit(a, b, w, robust=False)
    candidates = [_proposal(w), rows]
    robust = row_refit(a, b, w, robust=True)
    if robust.priors:
        candidates.append(robust)
    candidates.extend(partitions(a, b, w))
    losses = [validation_error(x[:, split:], y[:, split:], e.coef) for e in candidates]
    best = int(np.argmin(losses))
    # Avoid splitting statistically indistinguishable task groups. If
    # pooling wins, prefer the fewest groups within one validation SE.
    if candidates[best].family == "pooled":
        err = np.einsum("mnp,pm->mn", x[:, split:], candidates[best].coef)-y[:, split:]
        ratios = np.sum(err**2, axis=1)/np.maximum(np.sum(y[:, split:]**2, axis=1), 1.e-24)
        limit = losses[best] + np.std(ratios, ddof=1)/np.sqrt(len(ratios))
        best = min((i for i, c in enumerate(candidates)
                    if c.family == "pooled" and losses[i] <= limit),
                   key=lambda i: (len(np.unique(candidates[i].groups)), losses[i]))
    return candidates[best], float(losses[best]), len(candidates)


def refit(x, y, initializer="SSMTLm"):
    """Refit the validation-selected family on all observations from each task."""
    chosen, val, count = select(x, y, initializer)
    w, steps, converged = normalized_pilot(x, y, initializer)
    rows = row_refit(x, y, w, robust=False)
    if chosen.family == "pilot":
        fit = _proposal(w)
    elif chosen.family == "pooled":
        fit = _pool(x, y, chosen.groups)
        if fit is None:
            raise ValueError("Selected partition has a singular pooled fit")
    elif chosen.family == "dense":
        fit = row_refit(x, y, w, robust=True)
    else:
        fit = rows
    log = dict(validation_nmse=val, selected=chosen.family, refitted=fit.family,
               candidates=count, pilot_steps=steps, pilot_converged=int(converged),
               groups=len(np.unique(fit.groups)), inferred_dense=len(fit.priors))
    return fit, w, rows.coef, log


def _restricted_data_prox(problem, priors, rho):
    """Quadratic data prox with an optional diagonal-prior task row space."""
    problem._prepare(rho)
    special = {}
    for i, variance in priors.items():
        x, y = problem.data[i]
        # The weighted least-norm solution lies in range(diag(v) X.T).
        basis, singular, _ = np.linalg.svd(variance[:, None]*x.T, full_matrices=False)
        basis = basis[:, singular > 1.e-12*singular.max()]
        design = x @ basis
        gram = design.T @ design + rho*np.eye(len(design.T))
        linear = np.linalg.solve(gram, basis.T).T
        special[i] = (rho*linear, basis.T, linear @ (design.T @ y))

    def prox(v):
        out = problem._prox(v)
        for i, (a, b, c) in special.items():
            out[:, i] = a @ (b @ v[:, i]) + c
        return out
    return prox


def restricted_fit(x, y, proposal, gamma1=1.e-6, gamma2=.001, rho=.2,
                   tol=1.e-5, max_iter=1000):
    """Four-term ADMM on the selected support and task-equality subspace.

    The continuation weights are fixed, never selected by final scoring.
    Compared with the unrestricted core, the feature prox first averages
    within clusters and zeros excluded coordinates. A dense task can also
    use a restricted W-sum in the quadratic data block.
    """
    if min(gamma1, gamma2, rho, tol) <= 0 or max_iter < 1:
        raise ValueError("Need positive strengths, penalty, tolerance and iteration cap")
    m, n, p = x.shape
    scale = max(1.e-12, np.sqrt(np.mean(y*y)))
    prob = Problem(x, y/scale, intercept=False)
    prox = _restricted_data_prox(prob, proposal.priors, rho)
    tv, te, fv, fe = weights(gamma1, gamma2, 2., 2, "full")
    # Eliminate the rank-one cross-component coupling independently on
    # the task mean and centered task subspaces (see SHALLOW.md).
    d = prob.edges
    inverse = 1. / (2 + 2*m*te/rho)
    factor = inverse / (1 + inverse.sum())
    groups = [np.flatnonzero(proposal.groups == i) for i in np.unique(proposal.groups)]
    tied = [idx for idx in groups if len(idx) > 1]
    for idx in tied:
        if not np.all(proposal.support[:, idx] == proposal.support[:, idx[:1]]):
            raise ValueError("Tied tasks require identical support")
    a = proposal.coef/scale
    z = np.stack((a, np.zeros_like(a)))
    q = z @ d.T
    u, v, c = np.zeros_like(z), np.zeros_like(q), np.zeros_like(a)
    for it in range(1, max_iter+1):
        rhs = z-u + (q-v) @ d + a-c
        mean = rhs.mean(2, keepdims=True)
        center = (rhs-mean) * inverse
        w = center - factor*center.sum(0) + mean - mean.sum(0)/3.
        total, diff = w.sum(0), w @ d.T
        old_z, old_q, old_a = z, q, a
        c += 1.65*total - .65*a
        u += 1.65*w - .65*z
        v += 1.65*diff - .65*q
        a = prox(c)
        z = u * proposal.support
        for idx in tied:
            z[:, :, idx] = z[:, :, idx].mean(2, keepdims=True)
        z = _shrink(np.sign(z)*np.maximum(0., np.abs(z)-fe/rho), fv/rho, 2)
        q = _shrink(v, tv*np.sqrt(m)/rho, 1)
        c -= a
        u -= z
        v -= q
        if it % 5 == 0 or it == max_iter:
            errors = ((a, total), (a, old_a), (q, diff), (q, old_q), (z, w), (z, old_z))
            residual = max(np.max(np.abs(b-e)) for b, e in errors) / max(1., np.max(abs(z)))
            if residual <= tol:
                break
    return z.sum(0)*scale, dict(steps=it, residual=residual, converged=int(residual <= tol))
