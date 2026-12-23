"""Differential privacy baseline: more noise must mean a worse average."""

import numpy as np
import pytest

from attacks import collect_view, theorem4_guess
from consensus import EPS, X0, draw_run, simulate
from consensus_quantized import Q_PAPER, simulate_quantized
from noise_consensus import average_error_std, noise_scale, simulate_noisy


def test_no_noise_gives_the_plain_version():
    assert np.array_equal(simulate_noisy(0)[0], simulate()[0])


def test_agents_agree_on_the_average_of_the_noisy_values():
    for seed in range(20):
        states, noisy = simulate_noisy(1.0, steps=200, seed=seed)
        assert np.allclose(states[-1], noisy.mean(), rtol=0, atol=1e-5)


def test_noise_has_the_promised_size():
    """The final error must have the spread that theory predicts, within 5%."""
    for b in (0.1, 1.0):
        noise = np.array([simulate_noisy(b, steps=0, seed=s)[1] - X0 for s in range(20_000)])
        assert np.std(noise) == pytest.approx(np.sqrt(2) * b, rel=0.05)
        assert np.std(noise.mean(axis=1)) == pytest.approx(average_error_std(b, 4), rel=0.05)


def test_laplace_noise_meets_the_epsilon_promise():
    """No output may be more than e^epsilon times likelier under one of two starts
    that differ by delta. This is the definition, checked on the noise formula."""
    delta, epsilon = 1.0, 0.7
    b = noise_scale(delta, epsilon)
    out = np.linspace(-50, 50, 100_001)
    log_ratio = (abs(out - (2 + delta)) - abs(out - 2)) / b
    assert abs(log_ratio).max() <= epsilon + 1e-12


def test_smaller_epsilon_gives_a_larger_error():
    errors = [np.mean([abs(simulate_noisy(noise_scale(1, e), steps=0, seed=s)[1].mean() - 3.75)
                       for s in range(500)]) for e in (10, 1, 0.1)]
    assert errors[0] < errors[1] < errors[2]


def test_theorem4_spy_only_recovers_the_noisy_start():
    chain = [(0, 1), (1, 2), (2, 3)]
    for seed in range(5):
        _, noisy = simulate_noisy(1.0, edges=chain, steps=0, seed=seed)
        states, replies = simulate_quantized(x0=noisy, edges=chain, steps=400, seed=seed)
        view = collect_view(states, draw_run(seed, 400, 3), replies, chain, 1, 0, Q_PAPER, EPS)
        guess = theorem4_guess(view)[-1]
        assert abs(guess - noisy[0]) < 1e-3
        assert abs(guess - X0[0]) == pytest.approx(abs(noisy[0] - X0[0]), abs=1e-3)


@pytest.mark.parametrize("delta, epsilon", [(0, 1), (1, 0), (1, -1)])
def test_bad_settings_are_rejected(delta, epsilon):
    with pytest.raises(ValueError):
        noise_scale(delta, epsilon)
