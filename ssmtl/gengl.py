"""Generalized group lasso, ECAI 2023, Eqs. (4)–(15).

C keeps an entire axis inside each group. F selects single coordinates.
F2 takes unordered differences j < k as in Table 1. F2_all includes all n²
ordered pairs of Eq. (6), including zero self-differences. An arbitrary matrix of
linear contrasts (one per row) can replace any axis selector.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np


@dataclass(frozen=True)
class Term:
    modes: tuple
    gamma: float = 1.
    squared: bool = False

    def __post_init__(self):
        if not self.modes or not math.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("Expected modes and a nonnegative finite coefficient")
        for mode in self.modes:
            if isinstance(mode, str):
                if mode not in ("C", "F", "F2", "F2_all"):
                    raise ValueError("Use C, F, F2, F2_all or a contrast matrix")
            else:
                a = np.asarray(mode, dtype=float)
                if a.ndim != 2 or min(a.shape) == 0 or not np.isfinite(a).all():
                    raise ValueError("Contrasts must be finite, nonempty matrices")


@lru_cache(maxsize=512)
def ssmtl_terms(order, gamma1, gamma2, phi=2., level=1, mode="full", difference="squared"):
    """Table 1 in paper order [feature, task] or [input, output, task]."""
    if order not in (2, 3) or difference not in ("squared", "absolute"):
        raise ValueError("Use order 2 or 3 and squared or absolute matrix contrasts")
    if not math.isfinite(phi) or phi <= 0 or not isinstance(level, int) or level < 0:
        raise ValueError("Expected positive phi and a nonnegative integer level")
    s = phi**level
    if order == 2:
        axes = (("C","F2"), ("F","C"), ("F","F2"), ("F","F"))
    else:
        axes = (("C","C","F2"), ("C","F","F"), ("C","F","F2"), ("F","F","F"))
    coefs = gamma1/s, gamma2*s, gamma1*s, gamma2/s
    terms = tuple(Term(a, c, order == 2 and k == 2 and difference == "squared")
                  for k, (a, c) in enumerate(zip(axes, coefs)))
    subsets = {"full": (0, 1, 2, 3), "task": (0, 2), "feature": (1, 3),
               "vector": (0, 1), "element": (2, 3)}
    if mode not in subsets:
        raise ValueError(f"Unknown ablation {mode}")
    return tuple(terms[k] for k in subsets[mode] if coefs[k] > 0)


def _multiply(x, axis, mat):
    return np.moveaxis(np.moveaxis(x, axis, -1) @ mat.T, -1, axis)


class GroupMap:
    """Implicit Kronecker operator. Group coordinates stay on their own axes.

    C axes are reduced together by the group norm. Each index tuple along
    all other axes specifies one group. For F2 the lexicographic pair order
    is (0,1), (0,2), ..., (n-2,n-1).
    """
    def __init__(self, shape, modes):
        self.shape = tuple(shape)
        if not self.shape or len(modes) != len(shape) or any(
                not isinstance(d, (int, np.integer)) or d <= 0 for d in shape):
            raise ValueError("Supply one mode per positive dimension")
        self.reduce = tuple(i for i, k in enumerate(modes) if isinstance(k, str) and k == "C")
        output = list(shape)
        self.actions = []
        self.norm_sq = 1.
        for i, (d, mode) in enumerate(zip(shape, modes)):
            if isinstance(mode, str):
                if mode in ("C", "F"):
                    continue
                if mode not in ("F2", "F2_all"):
                    raise ValueError("Unknown selector")
                if mode == "F2_all":
                    idx = np.arange(d)
                    pairs = (idx.repeat(d), np.tile(idx, d))
                else:
                    pairs = np.triu_indices(d, 1)
                output[i] = len(pairs[0])
                # A small per-axis incidence matrix is faster than scatter on CPU.
                # Never allocate its full Kronecker product with the other axes.
                if d <= 48:
                    eye = np.eye(d)
                    self.actions.append((i, eye[pairs[0]]-eye[pairs[1]]))
                else:
                    self.actions.append((i, pairs))
                self.norm_sq *= (2 if mode == "F2_all" else 1) * (d if d > 1 else 0)
            else:
                matrix = np.array(mode, float, copy=True)
                if (matrix.ndim != 2 or matrix.shape[1] != d or matrix.shape[0] == 0
                        or not np.isfinite(matrix).all()):
                    raise ValueError("Expected a finite contrast matrix [groups, dimension]")
                self.actions.append((i, matrix))
                output[i] = matrix.shape[0]
                self.norm_sq *= float(np.linalg.norm(matrix, ord=2)**2)
        self.output_shape = tuple(output)
        self.groups = math.prod(d for i, d in enumerate(output) if i not in self.reduce)

    def apply(self, x):
        """Return all group projections, without constructing the full D."""
        x = np.asarray(x, float)
        if x.shape != self.shape:
            raise ValueError("Incorrect input shape")
        for i, op in self.actions:
            if isinstance(op, tuple):
                a, b = op
                x = np.take(x, a, axis=i) - np.take(x, b, axis=i)
            else:
                x = _multiply(x, i, op)
        return x

    def adjoint(self, z):
        """Apply the transpose, summing contributions of overlapping groups."""
        z = np.asarray(z, float)
        if z.shape != self.output_shape:
            raise ValueError("Incorrect projected shape")
        for i, op in reversed(self.actions):
            if isinstance(op, tuple):
                a, b = op
                v = np.moveaxis(z, i, 0)
                acc = np.zeros((self.shape[i], *v.shape[1:]))
                np.add.at(acc, a, v)
                np.subtract.at(acc, b, v)
                z = np.moveaxis(acc, 0, i)
            else:
                z = _multiply(z, i, op.T)
        return z

    def norms(self, z):
        if np.shape(z) != self.output_shape:
            raise ValueError("Incorrect projected shape")
        if not self.reduce:
            return np.abs(z)
        return np.sqrt(np.sum(np.square(z), axis=self.reduce, keepdims=True))

    def project(self, z):
        """Supplementary Eq. (7). Project each group onto its unit L2 ball."""
        return z / np.maximum(1., self.norms(z))


class GenGL:
    """One component of Eqs. (7)–(10), including sums of different partitions.

    A squared term is the already smooth Table 1 exception. Ordinary terms
    implement sums of group norms. mu=None gives an exact value and a
    subgradient with zero chosen for vanishing groups.
    """
    def __init__(self, shape, terms):
        self.shape = tuple(shape)
        self.terms = tuple(terms)
        if not self.shape or any(not isinstance(d, (int, np.integer)) or d <= 0
                                 for d in self.shape):
            raise ValueError("Invalid coefficient shape")
        self.blocks = tuple((t, GroupMap(self.shape, t.modes)) for t in self.terms)
        self.groups = sum(op.groups for t, op in self.blocks if not t.squared and t.gamma)

    def smoothing(self, epsilon):
        """Pool the nonsmooth group counts of all terms for Algorithm 1."""
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Expected a positive target accuracy")
        return epsilon / max(self.groups, 1)

    def lipschitz(self, mu):
        if not math.isfinite(mu) or mu <= 0:
            raise ValueError("Expected a positive smoothing scale")
        return sum(op.norm_sq * (2*t.gamma if t.squared else t.gamma**2/mu)
                   for t, op in self.blocks)

    def value_grad(self, x, mu=None):
        x = np.asarray(x, float)
        if x.shape != self.shape or not np.isfinite(x).all():
            raise ValueError("Incorrect shape or nonfinite coefficients")
        if mu is not None and (not math.isfinite(mu) or mu <= 0):
            raise ValueError("Expected a positive smoothing scale")
        f = 0.
        g = np.zeros_like(x)
        for term, op in self.blocks:
            if not term.gamma:
                continue
            if term.squared and all(isinstance(k, str) for k in term.modes):
                # D.T D of the complete pair graph is nI - 11^T.
                a = x
                for i, mode in enumerate(term.modes):
                    if mode in ("F2", "F2_all"):
                        a = a.shape[i] * a - a.sum(axis=i, keepdims=True)
                        if mode == "F2_all":
                            a = a * 2
                f += term.gamma * np.sum(x*a)
                g += (2*term.gamma) * a
                continue
            z = op.apply(x)
            if term.squared:
                f += term.gamma * np.sum(z*z)
                g += (2*term.gamma) * op.adjoint(z)
                continue
            u = term.gamma * z
            if mu is None:
                radius = op.norms(u)
                beta = np.divide(u, radius, out=np.zeros_like(u), where=radius > 0)
                f += radius.sum()
            else:
                # beta* = S(gamma D w / mu), using an equivalent stable division.
                beta = u / np.maximum(mu, op.norms(u))
                f += np.sum(beta * (u - .5*mu*beta))
            g += term.gamma * op.adjoint(beta)
        return float(f), g

    def __call__(self, x, mu=None):
        return self.value_grad(x, mu)[0]


def decomposition(components, penalties, mu=None):
    """Sum Eq. (9) and return a gradient per component, including unequal layers."""
    if len(components) != len(penalties) or not len(components):
        raise ValueError("Expected one regularizer per component")
    vals, grads = zip(*(p.value_grad(x, mu) for x, p in zip(components, penalties)))
    return sum(vals), grads
