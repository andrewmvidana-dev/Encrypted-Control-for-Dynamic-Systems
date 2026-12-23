"""Average consensus protected by differential privacy, for comparison with encryption.

Differential privacy hides a value by adding random noise to it. Smaller epsilon means
more noise and more privacy. Here each agent adds Laplace noise once, to its starting
state, and then runs the plain consensus in the open.

Nozari, Tallapragada and Cortes (2017, arXiv 1512.09039) show that this one-time noise
gives the smallest possible error among the noise-adding algorithms they study
(Section 5.3), so it is the fairest version to compare against.

    noise scale b = delta / epsilon

delta is the size of the change that must stay hidden: two starting states that differ
by at most delta in one agent are hard to tell apart.
"""
import numpy as np

from consensus import EPS, RING, X0, simulate


def noise_scale(delta, epsilon):
    if delta <= 0 or epsilon <= 0:
        raise ValueError("delta and epsilon must be positive")
    return delta / epsilon


def average_error_std(scale_b, n_agents):
    """Standard deviation of (final average - true average): sqrt(2 / N) * b."""
    return np.sqrt(2 / n_agents) * scale_b


def simulate_noisy(scale_b, x0=X0, edges=RING, steps=30, eps=EPS, seed=0):
    """Add Laplace noise once, then run the plain consensus.

    Returns states and the noisy starting values. Only the noisy values are ever sent.
    """
    # A separate random stream, so the link weights match the noise-free run.
    noise = np.random.default_rng([seed, 1]).laplace(0, scale_b, size=len(x0))
    noisy_start = np.asarray(x0, dtype=float) + noise
    states, _ = simulate(x0=noisy_start, edges=edges, steps=steps, eps=eps, seed=seed)
    return states, noisy_start
