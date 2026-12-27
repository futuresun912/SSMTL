"""Task-last tensor regression with user-defined GenGL partitions (Section 4.3)."""
from dataclasses import dataclass
from math import prod

import numpy as np
from .cascade import fit_cascade
from .shallow import Problem, Model


def _flatten(xs, shape):
    if len(xs) != shape[-1]:
        raise ValueError("Expected one tensor of observations per task")
    designs = []
    for x in xs:
        a = np.asarray(x, float)
        if a.ndim != len(shape) or a.shape[1:] != shape[:-1]:
            raise ValueError("Each design has shape [observations, *feature_modes]")
        designs.append(a.reshape(len(a), prod(shape[:-1])))
    return designs


class _View:
    """Expose each task column to the loss, keep all axes for regularization."""
    def __init__(self, penalty):
        self.penalty = penalty
        self.groups = penalty.groups
        self.shape = (prod(penalty.shape[:-1]), penalty.shape[-1])

    def lipschitz(self, mu):
        return self.penalty.lipschitz(mu)

    def value_grad(self, w, mu):
        f, g = self.penalty.value_grad(w.reshape(self.penalty.shape), mu)
        return f, g.reshape(self.shape)


@dataclass
class TensorModel:
    linear: Model
    shape: tuple

    @property
    def components_(self):
        return self.linear.components_.reshape((-1, *self.shape))

    @property
    def coef_(self):
        return self.linear.coef_.reshape(self.shape)

    def predict(self, xs):
        return self.linear.predict(_flatten(xs, self.shape))


def fit_multilinear(xs, ys, regularizers, *, intercept=True, init=None, **solver_options):
    """Fit y_t = <X_t, sum_l W_l[..., t]> + b_t via the Section 5 cascade.

    Provide one GenGL instance per component. Shape is (*feature_modes, tasks).
    Neither the number nor the sizes of the feature modes are fixed.
    """
    if not regularizers:
        raise ValueError("Supply at least one GenGL component")
    shape = regularizers[0].shape
    if len(shape) < 2 or any(r.shape != shape for r in regularizers):
        raise ValueError("Every component needs the same task-last coefficient shape")
    h = len(regularizers)
    problem = Problem(_flatten(xs, shape), ys, intercept=intercept)
    if init is not None:
        if np.shape(init) != (h, *shape):
            raise ValueError("Initial weights must have shape [components, *feature_modes, tasks]")
        init = np.asarray(init).reshape(h, problem.p, problem.m)
    model, trace = fit_cascade(problem, h=h, regularizers=[_View(r) for r in regularizers],
                               init=init, **solver_options)
    return TensorModel(model, shape), trace
