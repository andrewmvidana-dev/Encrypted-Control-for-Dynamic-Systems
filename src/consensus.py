"""Plain (unencrypted) average consensus from Ruan, Gao and Wang 2019, arXiv 1707.04491v4.

Every agent holds one number and moves a little toward its neighbours at each step:

    x_i[k+1] = x_i[k] + eps * sum over neighbours j of w_ij * (x_j[k] - x_i[k])     (eq. 3)

The weight on a link is a product of two secret factors, one drawn by each end:

    w_ij = w_ji = a_ij * a_ji                                          (Section III)

There is no encryption here. This is the reference that later versions must match.
"""
import numpy as np

# Section VIII-A: four agents in an undirected ring. The order 1-2-3-4-1 is read from
# the legend of Figure 5 (messages 2->1, 3->2, 4->3, 1->4). Agents count from 0 here.
RING = [(0, 1), (1, 2), (2, 3), (3, 0)]
X0 = np.array([1.0, 2.0, 4.0, 8.0])
EPS = 0.5

# Section VIII-C: the six Raspberry Pi boards. The paper does not say which boards are
# neighbours. ASSUMED: a ring in the order 1-3-2-4-5-6, the only one of the 60 possible
# rings that fits Figure 12 (see experiments/six_agents.py).
BOARD_X0 = np.array([777.0, 168.0, 788.0, 242.0, 610.0, 899.0])
BOARD_RING = [(0, 2), (2, 1), (1, 3), (3, 4), (4, 5), (5, 0)]

A_LOW, A_HIGH = 0.01, 0.99  # range of each secret factor for steps k >= 1


def draw_factors(rng, k, n_edges, step0="signed"):
    """Draw both secret factors for every link at step k. Returns shape (n_edges, 2).

    k >= 1: each factor lies in [0.01, 0.99], so every weight is positive.
    k == 0: the paper says "randomly from the set of real numbers R" and gives no
            distribution. ASSUMED here: uniform on [-0.99, 0.99].
            step0="positive" uses the k >= 1 range instead, for comparison.
    """
    if step0 not in ("signed", "positive"):
        raise ValueError(f"unknown step0 option: {step0}")
    low = -A_HIGH if (k == 0 and step0 == "signed") else A_LOW
    return rng.uniform(low, A_HIGH, size=(n_edges, 2))


def update(x, edges, weights, eps=EPS):
    """One step of eq. 3.

    Each link moves the same amount out of one end and into the other. That is why
    the average cannot change, whatever the sign or size of the weights.
    """
    x = np.asarray(x, dtype=float)
    new = x.copy()
    for (i, j), w in zip(edges, weights):
        flow = eps * w * (x[j] - x[i])
        new[i] += flow
        new[j] -= flow
    return new


def draw_run(seed, steps, n_edges, step0="signed"):
    """All secret factors for one run, shape (steps, links, 2).

    factors[k, e, 0] belongs to the first agent of link e and factors[k, e, 1] to the
    second. The plain and quantized versions use the same draw, so they can be compared.
    """
    rng = np.random.default_rng(seed)
    draws = [draw_factors(rng, k, n_edges, step0) for k in range(steps)]
    return np.array(draws).reshape(steps, n_edges, 2)  # also right for 0 steps


def simulate(x0=X0, edges=RING, steps=30, eps=EPS, seed=0, step0="signed"):
    """Run the consensus. Returns states (steps+1, agents) and weights (steps, links)."""
    weights = draw_run(seed, steps, len(edges), step0).prod(axis=2)
    states = [np.asarray(x0, dtype=float)]
    for w in weights:
        states.append(update(states[-1], edges, w, eps))
    return np.array(states), weights
