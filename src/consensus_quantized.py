"""Ruan 2019 consensus with whole-number messages. Still no encryption.

Paillier encryption works on whole numbers only. This version sends exactly the whole
numbers that the encrypted version will lock and unlock, so the two must agree exactly.

One link, seen from agent i with neighbour j (Section III and Section VII-A):

    X = round(Q * x)          each state, rounded again at every step
    A = round(Q * a)          each secret factor
    reply = A_ji * (X_j - X_i)            what j returns to i        scale Q^2
    A_ij * reply                          i applies its own factor   scale Q^3
    x_i  <-  x_i + eps * (sum over j of A_ij * reply) / Q^3

Both ends compute the same product with opposite signs, so rounding cannot move the
average. States stay real numbers between steps, as in the paper.
"""
import numpy as np

from consensus import EPS, RING, X0, draw_run
from paillier_utils import quantize

Q_PAPER = 10**5  # Section VIII-A


def reply(sender_factor, sender_state, receiver_state):
    """The whole number an agent returns to its neighbour. Inputs are whole numbers."""
    return sender_factor * (sender_state - receiver_state)


def quantized_step(x, edges, factors, scale, eps=EPS):
    """One step. factors has shape (links, 2), real valued.

    Returns the new states and the replies: for link (i, j), replies[e] is
    (reply received by i, reply received by j).
    """
    X = [quantize(value, scale) for value in x]
    # Python integers have no size limit, so these sums cannot overflow.
    totals = [0] * len(x)
    replies = []
    for (i, j), (a_i, a_j) in zip(edges, factors):
        A_i, A_j = quantize(a_i, scale), quantize(a_j, scale)
        to_i = reply(A_j, X[j], X[i])
        to_j = reply(A_i, X[i], X[j])
        totals[i] += A_i * to_i
        totals[j] += A_j * to_j
        replies.append((to_i, to_j))
    return apply_totals(x, totals, scale, eps), replies


def apply_totals(x, totals, scale, eps):
    """Turn each agent's whole-number total (scale Q^3) into its next real state."""
    return np.array([value + eps * (total / scale**3) for value, total in zip(x, totals)])


def simulate_quantized(x0=X0, edges=RING, steps=30, eps=EPS, seed=0, step0="signed",
                       scale=Q_PAPER):
    """Same random factors as consensus.simulate(seed). Returns states and replies."""
    states, replies = [np.asarray(x0, dtype=float)], []
    for factors in draw_run(seed, steps, len(edges), step0):
        x, r = quantized_step(states[-1], edges, factors, scale, eps)
        states.append(x)
        replies.append(r)
    return np.array(states), replies


def error_bound(plain_states, edges, factors, scale, eps=EPS):
    """Guaranteed limit on |quantized - plain| for any agent, at every step.

    Uses the plain run only. Each step adds two rounding errors per link:
      states:  the difference X_j - X_i is off by at most 1/Q in real units
      factors: the product of two rounded factors is off by at most
               (|a_i| + |a_j|) / (2Q) + 1 / (4Q^2)
    Earlier error is carried forward by the update matrix, whose row sums of absolute
    values equal 1 once weights are positive, so it adds up but is not amplified.
    """
    n = plain_states.shape[1]
    bound = [0.0]
    for x, step_factors in zip(plain_states[:-1], factors):
        E = bound[-1]
        matrix, added = np.eye(n), np.zeros(n)
        for (i, j), (a_i, a_j) in zip(edges, step_factors):
            w = a_i * a_j
            for p, q in ((i, j), (j, i)):
                matrix[p, p] -= eps * w
                matrix[p, q] += eps * w
            w_error = (abs(a_i) + abs(a_j)) / (2 * scale) + 1 / (4 * scale**2)
            difference = abs(x[i] - x[j]) + 2 * E + 1 / scale
            added[[i, j]] += eps * (abs(w) / scale + w_error * difference)
        bound.append(abs(matrix).sum(axis=1).max() * E + added.max())
    return np.array(bound)
