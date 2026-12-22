"""The six-board case from Section VIII-C."""

import itertools
import warnings
from pathlib import Path

import numpy as np
import pytest

import paillier_utils as pu
from consensus import BOARD_RING, BOARD_X0, EPS, draw_run, simulate
from consensus_encrypted import simulate_encrypted
from consensus_quantized import Q_PAPER, error_bound, simulate_quantized
from weight_check import best_fit

ROOT = Path(__file__).resolve().parents[1]
FIG12 = np.loadtxt(ROOT / "results" / "fig12_points.csv", delimiter=",", skiprows=1)[:, 1:]
SETUP = dict(x0=BOARD_X0, edges=BOARD_RING)


def test_average_matches_the_paper():
    assert round(BOARD_X0.mean(), 2) == 580.67


@pytest.mark.parametrize("seed", range(10))
def test_reaches_the_average(seed):
    for run in (simulate, simulate_quantized):
        states, _ = run(steps=300, seed=seed, **SETUP)
        assert np.allclose(states.mean(axis=1), BOARD_X0.mean(), rtol=0, atol=1e-9)
        assert abs(states[-1] - BOARD_X0.mean()).max() < 1e-4


def test_rounding_error_stays_within_the_limit():
    for seed in range(10):
        plain, _ = simulate(seed=seed, **SETUP)
        rounded, _ = simulate_quantized(seed=seed, **SETUP)
        limit = error_bound(plain, BOARD_RING, draw_run(seed, 30, 6), Q_PAPER)
        assert np.all(abs(rounded - plain).max(axis=1) <= limit + 1e-11)


def test_encrypted_matches_exactly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pu.InsecureKeyWarning)
        keys = [pu.generate_keypair(512) for _ in range(6)]  # INSECURE, the paper's length
    states, replies = simulate_encrypted(keys, state_limit=2000, **SETUP)
    expected_states, expected_replies = simulate_quantized(**SETUP)
    assert replies == expected_replies
    assert np.array_equal(states, expected_states)


def worst_misfit(x, order, steps=range(1, 16)):
    edges = [(order[i], order[(i + 1) % 6]) for i in range(6)]
    return max(best_fit(x[k], x[k + 1], edges, EPS, 0, None)[0] for k in steps)


def test_only_one_ring_order_fits_figure_12():
    rings = [(0,) + p for p in itertools.permutations(range(1, 6)) if p[0] < p[-1]]
    fits = [r for r in rings if worst_misfit(FIG12, r) < 0.01]
    assert fits == [(0, 2, 1, 3, 4, 5)]


def test_ring_check_finds_a_known_ring():
    """Check the method itself on data whose ring we know."""
    x, _ = simulate(steps=16, seed=0, **SETUP)
    assert worst_misfit(x, (0, 2, 1, 3, 4, 5)) < 1e-9
    assert worst_misfit(x, (0, 1, 2, 3, 4, 5)) > 1


def test_no_network_fits_step_8_within_the_papers_weight_rule():
    """The rule keeps eps * weight below 1 / (most neighbours), so below 1/2 here."""
    every_link = list(itertools.combinations(range(6), 2))
    high = 0.5 / EPS
    assert best_fit(FIG12[8], FIG12[9], every_link, EPS, 0, high)[0] > 1
    assert best_fit(FIG12[7], FIG12[8], every_link, EPS, 0, high)[0] < 0.01
