"""Theorem 4: a spy who is Alice's only neighbour recovers her starting state."""

import warnings

import numpy as np
import pytest

import paillier_utils as pu
from attacks import collect_view, theorem4_guess
from consensus import EPS, RING, draw_run
from consensus_encrypted import simulate_encrypted
from consensus_quantized import Q_PAPER, simulate_quantized

CHAIN = [(0, 1), (1, 2), (2, 3)]  # Alice, Eve, and two others
ALICE, EVE = 0, 1


def attack(x0, edges, steps, seed, run=simulate_quantized, eve=EVE):
    states, replies = run(x0=x0, edges=edges, steps=steps, seed=seed)
    factors = draw_run(seed, steps, len(edges))
    view = collect_view(states, factors, replies, edges, eve, ALICE, Q_PAPER, EPS)
    return theorem4_guess(view), states


@pytest.mark.parametrize("seed", range(20))
def test_only_neighbour_recovers_the_starting_state(seed):
    guess, _ = attack([1, 2, 4, 8], CHAIN, 400, seed)
    assert abs(guess[-1] - 1) < 1e-3


@pytest.mark.parametrize("alice_start", [-7.25, 0, 3.14159, 60])
def test_works_whatever_alice_starts_with(alice_start):
    guess, _ = attack([alice_start, 2, 4, 8], CHAIN, 400, seed=0)
    assert abs(guess[-1] - alice_start) < 1e-3


def test_error_equals_the_current_gap_between_eve_and_alice():
    """Why it works: the guess is wrong by exactly x_E[P] - x_A[P], which goes to 0."""
    guess, states = attack([1, 2, 4, 8], CHAIN, 100, seed=0)
    assert np.allclose(guess - 1, states[:, EVE] - states[:, ALICE], rtol=0, atol=1e-12)


def test_first_guess_is_just_eves_own_state():
    guess, _ = attack([1, 2, 4, 8], CHAIN, 1, seed=0)
    assert guess[0] == 2


def test_encryption_does_not_stop_it():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pu.InsecureKeyWarning)
        keys = [pu.generate_keypair(256) for _ in range(4)]  # INSECURE, for speed

    def run(**options):
        return simulate_encrypted(keys, **options)

    encrypted, _ = attack([1, 2, 4, 8], CHAIN, 400, seed=0, run=run)
    plain, _ = attack([1, 2, 4, 8], CHAIN, 400, seed=0)
    assert np.array_equal(encrypted, plain)
    assert abs(encrypted[-1] - 1) < 1e-3


def test_second_neighbour_defeats_this_attack():
    """In the ring, Alice also trades with agent 4, which Eve cannot see."""
    errors = [abs(attack([1, 2, 4, 8], RING, 400, seed)[0][-1] - 1) for seed in range(50)]
    assert np.median(errors) > 0.5


def test_eve_must_be_a_neighbour():
    with pytest.raises(ValueError, match="not neighbours"):
        attack([1, 2, 4, 8], CHAIN, 5, seed=0, eve=2)
