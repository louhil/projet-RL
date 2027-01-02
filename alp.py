"""Exact and approximate LP for discounted cost-minimizing MDPs.

Compatible with mdp.MDP: P[a, s, t], g[s, a], alpha, nS, nA.
All LP coefficients (including the constant feature) are unrestricted in sign.
"""
import numpy as np
from scipy.optimize import linprog


def _weights(mdp, c):
    if c is None:
        return np.full(mdp.nS, 1.0 / mdp.nS)
    c = np.asarray(c, dtype=float)
    if c.shape != (mdp.nS,) or not np.all(np.isfinite(c)) or np.any(c <= 0):
        raise ValueError("c must be a finite, strictly positive vector of size nS")
    return c


def bellman_constraints(mdp, Phi):
    """Return A, b such that A @ r <= b iff Phi @ r <= T(Phi @ r).

    Rows are ordered by action, then state.
    """
    Phi = np.asarray(Phi, dtype=float)
    if (Phi.ndim != 2 or Phi.shape[0] != mdp.nS or Phi.shape[1] == 0
            or not np.all(np.isfinite(Phi))):
        raise ValueError("Phi must be a finite matrix of shape (nS, K), K >= 1")
    A = (Phi[None, :, :] - mdp.alpha * (mdp.P @ Phi)).reshape(
        mdp.nA * mdp.nS, Phi.shape[1]
    )
    b = mdp.g.T.reshape(-1)
    return A, b


def solve_alp(mdp, Phi, c=None):
    """Maximize c.T @ Phi @ r under all Bellman inequalities.

    Parameters
    ----------
    mdp : MDP
    Phi : ndarray, shape (nS, K)
    c : ndarray, shape (nS,), optional
        Positive state-relevance weights. Uniform by default.

    Returns
    -------
    J : ndarray, shape (nS,)
    r : ndarray, shape (K,)
    """
    Phi = np.asarray(Phi, dtype=float)
    A, b = bellman_constraints(mdp, Phi)
    c = _weights(mdp, c)
    result = linprog(
        c=-(Phi.T @ c),  # scipy minimizes
        A_ub=A,
        b_ub=b,
        bounds=[(None, None)] * Phi.shape[1],  # no artificial positivity
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"ALP failed (status {result.status}): {result.message}")
    r = result.x
    return Phi @ r, r


def solve_exact_lp(mdp, c=None):
    """Solve the exact LP (identity basis) and return J*."""
    J, _ = solve_alp(mdp, np.eye(mdp.nS), c)
    return J


def polynomial_features(coordinates, degree=2):
    """Monomials of scaled state coordinates, up to total degree (incl. 1).

    coordinates has shape (nS,) or (nS, d); use meaningful state descriptors.
    """
    from itertools import combinations_with_replacement

    x = np.asarray(coordinates, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if (x.ndim != 2 or min(x.shape) == 0 or not np.all(np.isfinite(x))
            or not isinstance(degree, (int, np.integer)) or degree < 0):
        raise ValueError("Provide finite state coordinates and a nonnegative integer degree")
    span = np.ptp(x, axis=0)
    x = (x - x.min(axis=0)) / np.where(span > 0, span, 1.0)
    cols = [np.ones(x.shape[0])]
    for k in range(1, degree + 1):
        for indices in combinations_with_replacement(range(x.shape[1]), k):
            cols.append(np.prod(x[:, indices], axis=1))
    return np.column_stack(cols)


def aggregation_features(groups):
    """One indicator per state group; their sum is the constant feature."""
    labels = np.asarray(groups)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("groups must be a nonempty vector of state labels")
    _, idx = np.unique(labels, return_inverse=True)
    return np.eye(int(idx.max()) + 1)[idx]
