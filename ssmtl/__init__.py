"""Structured sparse multi-task learning with generalized group lasso."""
from .shallow import Model, Problem
from .spg import fit_spg

__all__ = ["Model", "Problem", "fit_spg"]
