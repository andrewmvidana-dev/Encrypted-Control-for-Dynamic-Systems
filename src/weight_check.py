"""Which link weights could have produced a given step? (Used on the points of Figure 4.)

Eq. 3 is linear in the weights, so this is a small linear program: find weights inside
the allowed range that bring the predicted next state closest to the observed one.
"""
import numpy as np
from scipy.optimize import linprog


def step_matrix(x, edges, eps):
    """Matrix B with  x[k+1] - x[k] = B @ weights."""
    B = np.zeros((len(x), len(edges)))
    for e, (i, j) in enumerate(edges):
        B[i, e] = eps * (x[j] - x[i])
        B[j, e] = eps * (x[i] - x[j])
    return B


def best_fit(x, x_next, edges, eps, low, high):
    """Smallest possible worst-agent error with every weight in [low, high]."""
    B, dx = step_matrix(x, edges, eps), np.asarray(x_next) - np.asarray(x)
    m, one = len(edges), np.ones((len(x), 1))
    r = linprog(np.r_[np.zeros(m), 1.0],
                A_ub=np.block([[B, -one], [-B, -one]]), b_ub=np.r_[dx, -dx],
                bounds=[(low, high)] * m + [(0, None)], method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    return r.x[-1], r.x[:-1]


def weight_ranges(x, x_next, edges, eps, low, high, tol):
    """Range of each weight over all solutions within tol of the observed step.

    Returns None if no weights in [low, high] fit.
    """
    B, dx = step_matrix(x, edges, eps), np.asarray(x_next) - np.asarray(x)
    out = np.empty((len(edges), 2))
    for e in range(len(edges)):
        for side, sign in enumerate((1, -1)):
            c = np.zeros(len(edges)); c[e] = sign
            r = linprog(c, A_ub=np.vstack([B, -B]), b_ub=np.r_[dx + tol, tol - dx],
                        bounds=[(low, high)] * len(edges), method="highs")
            if r.status == 2:
                return None
            if not r.success:
                raise RuntimeError(r.message)
            out[e, side] = r.x[e]
    return out


def smallest_max_weight(x, x_next, edges, eps, tol):
    """The largest |weight| that any solution must contain, at the very least."""
    B, dx = step_matrix(x, edges, eps), np.asarray(x_next) - np.asarray(x)
    n, m = B.shape
    A = np.vstack([np.c_[B, np.zeros(n)], np.c_[-B, np.zeros(n)],
                   np.c_[np.eye(m), -np.ones(m)], np.c_[-np.eye(m), -np.ones(m)]])
    r = linprog(np.r_[np.zeros(m), 1.0], A_ub=A,
                b_ub=np.r_[dx + tol, tol - dx, np.zeros(2 * m)],
                bounds=[(None, None)] * m + [(0, None)], method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    return r.x[-1]
