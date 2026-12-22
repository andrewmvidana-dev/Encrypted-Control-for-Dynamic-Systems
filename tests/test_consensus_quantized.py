"""The whole-number version must track the plain version within a proven limit."""

import numpy as np
import pytest

from consensus import EPS, RING, X0, draw_run, simulate
from consensus_quantized import error_bound, quantized_step, simulate_quantized

FLOAT_SLACK = 1e-13  # ordinary floating-point error, far below 1/Q for every Q tested


def test_worked_example_in_whole_numbers():
    """x1=1, x2=2, secrets 0.5 and 0.4, Q=10. Agent 1 gets +0.2 and agent 2 gets -0.2."""
    x, replies = quantized_step([1, 2], [(0, 1)], [(0.5, 0.4)], scale=10, eps=1)
    assert replies == [(4 * (20 - 10), 5 * (10 - 20))]
    assert np.allclose(x, [1.2, 1.8], atol=1e-15)


def test_negative_states_and_factors():
    x, replies = quantized_step([-3, 2], [(0, 1)], [(-0.5, 0.4)], scale=10, eps=1)
    assert replies == [(4 * 50, -5 * -50)]
    assert np.allclose(x, [-3 - 1.0, 2 + 1.0], atol=1e-15)


def test_states_are_rounded_to_the_nearest_whole_number():
    """At Q=10, 0.26 becomes 3 (not 2), -0.26 becomes -3 and a factor of 1 becomes 10."""
    _, replies = quantized_step([0.26, -0.26], [(0, 1)], [(1, 1)], scale=10)
    assert replies == [(10 * (-3 - 3), 10 * (3 + 3))]


@pytest.mark.parametrize("step0", ["signed", "positive"])
@pytest.mark.parametrize("scale", [10, 10**3, 10**5, 10**8])
def test_error_stays_within_the_limit(scale, step0):
    for seed in range(40):
        factors = draw_run(seed, 30, len(RING), step0)
        plain, _ = simulate(seed=seed, step0=step0)
        rounded, _ = simulate_quantized(seed=seed, step0=step0, scale=scale)
        limit = error_bound(plain, RING, factors, scale)
        assert np.all(abs(rounded - plain).max(axis=1) <= limit + FLOAT_SLACK)


def test_error_shrinks_in_proportion_to_the_scale():
    def worst(scale):
        return max(abs(simulate_quantized(seed=s, scale=scale)[0] - simulate(seed=s)[0]).max()
                   for s in range(40))
    errors = np.array([worst(10**p) for p in range(2, 8)])
    ratio = errors[:-1] / errors[1:]
    assert np.all((ratio > 5) & (ratio < 20))


@pytest.mark.parametrize("scale", [10, 10**5])
def test_rounding_does_not_move_the_average(scale):
    for seed in range(40):
        x, _ = simulate_quantized(seed=seed, steps=200, scale=scale)
        assert np.allclose(x.mean(axis=1), 3.75, rtol=0, atol=1e-12)


def test_all_agents_end_near_the_average():
    for seed in range(40):
        x, _ = simulate_quantized(seed=seed, steps=200)
        assert abs(x[-1] - 3.75).max() < 1 / 10**5


def test_large_scale_does_not_overflow():
    """At Q = 10^12 the products pass 64 bits. Python integers must be used throughout."""
    x, replies = simulate_quantized(scale=10**12)
    assert max(abs(r) for step in replies for pair in step for r in pair) > 2**63
    assert np.allclose(x, simulate()[0], rtol=0, atol=1e-10)
