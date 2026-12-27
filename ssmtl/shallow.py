"""SSMTLm for unequal-sized tasks, with the four penalties in Table A1.

Use a consensus ADMM split to keep the least-squares, sparse-group and
pairwise proximal steps independent. All arrays are float64. The per-task
data loss is half mean squared error, summed over tasks.
"""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass
class Model:
    components_: np.ndarray
    intercept_: np.ndarray
    n_iter_: int
    residual_: float
    converged_: bool

    @property
    def coef_(self):
        return self.components_.sum(axis=0)

    def predict(self, xs):
        w = self.coef_
        if len(xs) != w.shape[1]:
            raise ValueError("Expected one design matrix per task")
        return [np.asarray(x) @ w[:, i] + self.intercept_[i]
                for i, x in enumerate(xs)]


def weights(gamma1, gamma2, phi, h, mode):
    """Return per-component task-vector, task-element, row and L1 weights."""
    if h < 1 or not isinstance(h, (int, np.integer)) or phi <= 0 or min(gamma1, gamma2) < 0:
        raise ValueError("Need h >= 1, phi > 0 and nonnegative gammas")
    if not np.isfinite([gamma1, gamma2, phi]).all():
        raise ValueError("Parameters must be finite")
    s = np.power(float(phi), np.arange(1, h + 1))[:, None, None]
    tv, te, fv, fe = gamma1 / s, gamma1 * s, gamma2 * s, gamma2 / s
    zero = np.zeros_like(s)
    base = np.full_like(s, gamma2)
    options = {
        'full': (tv, te, fv, fe), 'feature': (zero, zero, fv, fe),
        'task': (tv, te, zero, zero), 'vector': (tv, zero, fv, zero),
        'element': (zero, te, zero, fe), 'lasso': (zero, zero, zero, base),
        'gl': (zero, zero, base, zero), 'pair': (tv, zero, zero, zero),
    }
    if mode not in options:
        raise ValueError(f"Unknown mode {mode!r}")
    return options[mode]


def penalty(w, gamma1, gamma2, phi, mode='full', *, difference='squared'):
    """Unsmoothed regularizer. w has shape (levels, features, tasks)."""
    if difference not in ("squared", "absolute"):
        raise ValueError("Expected squared or absolute task differences")
    tv, te, fv, fe = weights(gamma1, gamma2, phi, len(w), mode)
    i, j = np.triu_indices(w.shape[2], 1)
    diff = w[:, :, i] - w[:, :, j]
    return float((tv * np.linalg.norm(diff, axis=1, keepdims=True)).sum()
                 + (te * (diff**2 if difference == "squared" else np.abs(diff))).sum()
                 + (fv * np.linalg.norm(w, axis=2, keepdims=True)).sum()
                 + (fe * np.abs(w)).sum())


def _shrink(x, threshold, axis):
    norm = np.sqrt(np.einsum('ijk,ijk->ij', x, x))[:, :, None] if axis == 2 else (
        np.sqrt(np.einsum('ijk,ijk->ik', x, x))[:, None, :])
    return x * np.maximum(0., 1. - threshold / np.maximum(norm, 1.e-100))


class Problem:
    """Prepare centered data and cache the smaller primal or dual systems."""

    def __init__(self, xs, ys, intercept=True):
        if len(xs) == 0 or len(xs) != len(ys):
            raise ValueError("Expected matching nonempty lists of tasks")
        self.m = len(xs)
        self.data, self.xmean, self.ymean = [], [], []
        self.p = None
        for x, y in zip(xs, ys):
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float).reshape(-1)
            if x.ndim != 2 or len(x) != len(y) or min(x.shape) == 0:
                raise ValueError("Invalid X or y shape")
            if self.p is None:
                self.p = x.shape[1]
            if self.p != x.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Need finite data and a common number of features")
            xm = x.mean(0) if intercept else np.zeros(self.p)
            ym = y.mean() if intercept else 0.
            self.xmean.append(xm)
            self.ymean.append(ym)
            self.data.append(((x - xm) / np.sqrt(len(x)), (y - ym) / np.sqrt(len(y))))
        self.xmean = np.stack(self.xmean, axis=1)
        self.ymean = np.asarray(self.ymean)
        self._rho = None

    @cached_property
    def edges(self):
        """The hybrid solver never needs this explicit pair incidence matrix."""
        i, j = np.triu_indices(self.m, 1)
        edges = np.zeros((len(i), self.m))
        rows = np.arange(len(i))
        edges[rows, i], edges[rows, j] = 1., -1.
        return edges / np.sqrt(self.m)

    def _prepare(self, rho):
        if self._rho == rho:
            return
        blocks = []
        for x, y in self.data:
            if len(y) >= self.p:
                r = cho_factor(x.T @ x + rho * np.eye(self.p))
                blocks.append((rho * cho_solve(r, np.eye(self.p)), cho_solve(r, x.T @ y)))
            else:
                r = cho_factor(x @ x.T + rho * np.eye(len(y)))
                blocks.append((x, cho_solve(r, x).T, y))
        if all(len(b) == 2 for b in blocks):
            mat, bias = map(np.stack, zip(*blocks))
            def prox(w):
                return (np.einsum('mij,jm->mi', mat, w) + bias).T
        else:
            def prox(w):
                out = np.empty_like(w)
                for k, b in enumerate(blocks):
                    v = w[:, k]
                    out[:, k] = (b[0] @ v + b[1] if len(b) == 2
                                 else v + b[1] @ (b[2] - b[0] @ v))
                return out
        self._prox, self._rho = prox, rho

    def fit(self, gamma1=1e-3, gamma2=1e-2, phi=2., h=2, mode='full',
            max_iter=2000, tol=1e-5, rho=0.2, init=None, *, difference="squared"):
        """Solve Table A1. init can be components from a nearby training fit.

        difference="squared" follows Table 1. With "absolute", Eq. (7)
        applies even to scalar groups and the pair prox is sparse-group.
        residual_ is the maximum of normalized feasibility and iterate
        changes, checked every five updates. Inspect converged_ when capped.
        """
        if not np.isfinite([rho, tol]).all() or rho <= 0 or max_iter < 1 or tol < 0:
            raise ValueError("Invalid stopping or penalty parameters")
        tv, te, fv, fe = weights(gamma1, gamma2, phi, h, mode)
        self._prepare(rho)
        z = np.zeros((h, self.p, self.m))
        if init is not None:
            if init.shape != z.shape or not np.isfinite(init).all():
                raise ValueError("Invalid initial components")
            z[:] = init
        d = self.edges
        if difference not in ("squared", "absolute"):
            raise ValueError("Expected squared or absolute task differences")
        pair_l1 = difference == "absolute" and bool(te.any())
        pair = (bool(tv.any()) or pair_l1) and self.m > 1
        task = pair or bool(te.any())
        # D.T D = I - 11'/m. The consensus normal equation has only
        # two task eigenspaces. In each, the sum across components adds
        # one rank-one term, handled with Sherman-Morrison.
        # For scalar GenGL, prox of the pair L1 term precedes block shrinkage.
        if pair_l1:
            shrink_pair = te * np.sqrt(self.m) / rho
            te = np.zeros_like(te)
        inv = 1. / (1. + int(pair) + 2 * self.m * te / rho)
        fact = inv / (1. + inv.sum())
        shrink_f, shrink_e = fv / rho, fe / rho
        shrink_t = tv * np.sqrt(self.m) / rho
        feature, element = bool(fv.any()), bool(fe.any())
        a, u, c = z.sum(0), np.zeros_like(z), np.zeros_like(z[0])
        if pair:
            q = z @ d.T
            v = np.zeros_like(q)
        relax = 1.65
        for it in range(1, max_iter + 1):
            rhs = z - u + (a - c)
            if pair:
                rhs += (q - v) @ d
            if task:
                mean = rhs.mean(2, keepdims=True)
                center = (rhs - mean) * inv
                w = center - fact * center.sum(0) + (mean - mean.sum(0) / (h + 1))
            else:
                w = rhs - rhs.sum(0) / (h + 1)
            total = w.sum(0)
            check = it % 5 == 0 or it == max_iter
            if check:
                old_z, old_a = z, a
                if pair:
                    old_q = q
            c += relax * total + (1 - relax) * a
            a = self._prox(c)
            c -= a
            u += relax * w + (1 - relax) * z
            z = np.sign(u) * np.maximum(np.abs(u) - shrink_e, 0.) if element else u.copy()
            if feature:
                z = _shrink(z, shrink_f, 2)
            u -= z
            if pair:
                dw = w @ d.T
                v += relax * dw + (1 - relax) * q
                vec = np.sign(v) * np.maximum(np.abs(v) - shrink_pair, 0.) if pair_l1 else v
                q = _shrink(vec, shrink_t, 1)
                v -= q
            if check:
                err = max(np.max(np.abs(z - old_z)), np.max(np.abs(w - z)),
                          np.max(np.abs(a - old_a)), np.max(np.abs(total - a)))
                if pair:
                    err = max(err, np.max(np.abs(dw - q)), np.max(np.abs(q - old_q)))
                residual = err / max(1., np.max(np.abs(z)))
                if residual <= tol:
                    break
        bias = self.ymean - (self.xmean * z.sum(0)).sum(0)
        return Model(z, bias, it, float(residual), bool(residual <= tol))
