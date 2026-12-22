"""The encrypted version must equal the whole-number version exactly, at every step."""

import warnings

import numpy as np
import pytest

import paillier_utils as pu
from consensus_encrypted import Agent, simulate_encrypted
from consensus_quantized import Q_PAPER, simulate_quantized


def make_keys(bits):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pu.InsecureKeyWarning)
        return [pu.generate_keypair(bits) for _ in range(4)]


@pytest.fixture(scope="module")
def small_keys():
    return make_keys(256)  # INSECURE, the paper's length. Used for speed


def assert_identical(keys, **options):
    states, replies = simulate_encrypted(keys, **options)
    expected_states, expected_replies = simulate_quantized(**options)
    assert replies == expected_replies
    assert np.array_equal(states, expected_states)  # exact, no tolerance


@pytest.mark.parametrize("step0", ["signed", "positive"])
@pytest.mark.parametrize("seed", range(10))
def test_matches_the_whole_number_version_exactly(small_keys, seed, step0):
    assert_identical(small_keys, seed=seed, step0=step0)


@pytest.mark.parametrize("scale", [10, 10**8])
def test_matches_at_other_scales(small_keys, scale):
    assert_identical(small_keys, scale=scale)


def test_matches_with_negative_and_zero_states(small_keys):
    assert_identical(small_keys, x0=[-5.5, 0, 0, 12.25], steps=10)


def test_matches_with_2048_bit_keys():
    keys = make_keys(2048)
    assert all(public.n.bit_length() == 2048 for public, _ in keys)
    assert_identical(keys, steps=3)


def test_worked_example(small_keys):
    """x1=1, x2=2, secrets 0.5 and 0.4: agent 1 unlocks 0.4 and works out 0.2."""
    one, two = Agent(1, small_keys[0]), Agent(2, small_keys[1])
    unlocked = one.open(two.answer(one.request(), 0.4))
    assert pu.dequantize(unlocked, Q_PAPER**2) == 0.4
    assert 0.5 * pu.dequantize(unlocked, Q_PAPER**2) == 0.2


def test_neighbour_cannot_open_a_request(small_keys):
    """Agent 2 holds the wrong key, so agent 1's state stays hidden from it."""
    one, two = Agent(1, small_keys[0]), Agent(2, small_keys[1])
    request = one.request()
    assert one.open(request) == -1 * Q_PAPER
    with pytest.raises(ValueError):
        two.open(request)


def test_public_bounds_do_not_depend_on_the_secrets(small_keys):
    bounds = set()
    for state, factor in [(1, 0.01), (-90, -0.99), (0, 0)]:
        asker, helper = Agent(state, small_keys[0]), Agent(-state, small_keys[1])
        request = asker.request()
        bounds.add((request.max_abs, helper.answer(request, factor).max_abs))
    assert len(bounds) == 1


def test_state_above_the_public_limit_is_stopped(small_keys):
    with pytest.raises(pu.OverflowRiskError):
        simulate_encrypted(small_keys, x0=[1, 2, 4, 101])
