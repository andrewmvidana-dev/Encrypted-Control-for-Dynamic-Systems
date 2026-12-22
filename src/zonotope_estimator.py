"""Plain (unencrypted) zonotope estimator, written from the equations in
Alanwar et al. 2023 (arXiv 2010.11097v2), Protocol 1.
No encryption here: this is the plain layer that an encrypted version must match.

A zonotope is a center c plus a generator matrix G: every point c + G b with |b_i| <= 1.
Model (eq. 8):  x[k+1] = F x[k] + n[k],   y_j[k] = H_j x[k] + v_j[k],   |v_j| <= r_j,  n in <0, Q>.
"""
import numpy as np


def gain(G, H, r):
    """Gains L that make the corrected generator matrix (eq. 16) smallest in Frobenius norm."""
    P = G @ G.T
    S = H @ P @ H.T + np.diag(np.asarray(r, float) ** 2)
    return np.linalg.solve(S, H @ P).T          # P and S are symmetric, so this is P H' S^-1


def correct(c, G, H, y, r):
    """Measurement update, eqs. 15 and 16. Rows of H are the strips |H_j x - y_j| <= r_j."""
    L = gain(G, H, r)
    c_new = c + L @ (y - H @ c)
    G_new = np.hstack([(np.eye(len(c)) - L @ H) @ G, L * np.asarray(r, float)])
    return c_new, G_new


def reduce_order(G, max_gen):
    """Keep the largest generators and box the rest. The result always contains the input."""
    n, m = G.shape
    if m <= max_gen:
        return G
    size = np.abs(G).sum(0) - np.abs(G).max(0)  # Girard's ordering
    size = size + 1e-9 * np.abs(G).sum(0)       # breaks ties for axis-aligned generators
    order = np.argsort(size)
    small, big = order[: m - (max_gen - n)], order[m - (max_gen - n):]
    return np.hstack([G[:, big], np.diag(np.abs(G[:, small]).sum(1))])


def predict(c, G, F, Q, max_gen=300):
    """Time update, eqs. 17 and 18."""
    return F @ c, reduce_order(np.hstack([F @ G, Q]), max_gen)


def half_width(G):
    """Half-width of the smallest axis-aligned box around the zonotope."""
    return np.abs(G).sum(1)


def run(Y, H, r, F, Q, c0, G0, max_gen=300):
    """Return centers, corrected half-widths and predicted half-widths for every step.
    Steps are correct, then predict, as in Protocol 1. With F = I the two sets share a center."""
    c, G = np.array(c0, float), np.array(G0, float)
    out_c, out_p, hw_c, hw_p = [], [], [], []
    for y in Y:
        c, G = correct(c, G, H, y, r)
        out_c.append(c); hw_c.append(half_width(G))
        c, G = predict(c, G, F, Q, max_gen)
        out_p.append(c); hw_p.append(half_width(G))
    return tuple(map(np.array, (out_c, hw_c, out_p, hw_p)))
