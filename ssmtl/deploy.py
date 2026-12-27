"""Compact inference for the fitted SSMTLm linear stage."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CompactPredictor:
    """An immutable-layout snapshot, independent of the training ADMM iterates.

    The input is in the training feature coordinates (after feature mapping).
    For a row-restricted fit, pass the Boolean training mask to from_model.
    select() can be done once when producing batches in compact coordinates.
    """
    columns: np.ndarray
    n_features: int
    weights: np.ndarray
    bias: np.ndarray

    @classmethod
    def from_model(cls, model, mask=None):
        coef = model.coef_
        if mask is None:
            mask = np.ones(len(coef), dtype=bool)
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.ndim != 1 or mask.sum() != len(coef):
            raise ValueError("mask must map original columns to the fitted coefficients")
        keep = np.any(coef != 0, axis=1)
        return cls(np.flatnonzero(mask)[keep], len(mask), np.asfortranarray(coef[keep]),
                   model.intercept_.copy())

    def select(self, x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError("Expected a matrix in full feature coordinates")
        return x if len(self.columns) == self.n_features else x[:, self.columns]

    def shared(self, x, *, compact=False):
        """One design for every task. Return [examples, tasks] in one BLAS call."""
        return (x if compact else self.select(x)) @ self.weights + self.bias

    def predict(self, xs, *, compact=False):
        """Unequal task sizes. Compact input has columns in self.columns order."""
        if len(xs) != len(self.bias):
            raise ValueError("Expected one matrix per task")
        return [(x if compact else self.select(x)) @ self.weights[:, i] + self.bias[i]
                for i, x in enumerate(xs)]
