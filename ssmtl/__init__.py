"""Structured sparse multi-task learning with generalized group lasso."""
from .shallow import Model, Problem
from .spg import fit_spg
from .gengl import GenGL, GroupMap, Term, decomposition, ssmtl_terms
from .cascade import fit_cascade
from .hybrid import fit_hybrid
from .multilinear import fit_multilinear, TensorModel

__all__ = ["Model", "Problem", "fit_spg", "GenGL", "GroupMap", "Term",
           "decomposition", "ssmtl_terms", "fit_cascade", "fit_hybrid", "fit_multilinear", "TensorModel"]
