"""Locked arithmetic must match plain integers exactly, or stop with an error."""

import random
from fractions import Fraction

import numpy as np
import pytest

import paillier_utils as pu

TEST_BITS = 256  # INSECURE, chosen so the tests run quickly
VALUES = [0, 1, -1, 7, -7, 12345, -12345, 10**20, -(10**20)]
BOUND = 10**20


@pytest.fixture(scope="module")
def keys():
    with pytest.warns(pu.InsecureKeyWarning):
        return pu.generate_keypair(TEST_BITS)


@pytest.fixture(scope="module")
def lock(keys):
    def _lock(value, max_abs=BOUND, scale=1):
        return pu.encrypt(keys[0], value, max_abs=max_abs, scale=scale)

    return _lock


# --- Exact arithmetic ---


@pytest.mark.parametrize("a", VALUES)
def test_round_trip(keys, lock, a):
    assert pu.decrypt(keys[1], lock(a)) == a


@pytest.mark.parametrize("a", VALUES)
@pytest.mark.parametrize("b", VALUES)
def test_add_subtract_multiply_match_plain_integers(keys, lock, a, b):
    private_key = keys[1]
    assert pu.decrypt(private_key, lock(a) + lock(b)) == a + b
    assert pu.decrypt(private_key, lock(a) - lock(b)) == a - b
    product = pu.multiply(lock(a), b, multiplier_max_abs=BOUND)
    assert pu.decrypt(private_key, product) == a * b


def test_random_chains_match_plain_integers(keys, lock):
    rng = random.Random(1)
    for _ in range(50):
        a, b, c = (rng.randint(-(10**12), 10**12) for _ in range(3))
        k = rng.randint(-(10**6), 10**6)
        locked = pu.multiply(lock(a) - lock(b), k, multiplier_max_abs=10**6) + lock(c)
        assert pu.decrypt(keys[1], locked) == (a - b) * k + c


def test_works_with_a_2048_bit_key():
    public_key, private_key = pu.generate_keypair()
    assert public_key.n.bit_length() == 2048
    a = pu.encrypt(public_key, -3, max_abs=10)
    b = pu.encrypt(public_key, 5, max_abs=10)
    locked = pu.multiply(a - b, -4, multiplier_max_abs=4)
    assert pu.decrypt(private_key, locked) == 32


def test_numpy_integers_work_without_wrapping(keys, lock):
    big = np.int64(2**62)
    locked = pu.multiply(lock(big), big, multiplier_max_abs=2**62)
    assert pu.decrypt(keys[1], locked) == 2**124


# --- Overflow ---


@pytest.mark.parametrize("k", [3, 4])
def test_phe_alone_overflows_silently(keys, k):
    """Why the bound exists. If this fails, phe has changed: review the wrapper."""
    public_key, private_key = keys
    largest = public_key.max_int
    assert private_key.decrypt(public_key.encrypt(largest) * k) != largest * k


@pytest.mark.parametrize("k", [2, 3, 4, -2, -3, -4])
def test_multiply_stops_before_overflow(keys, lock, k):
    limit = pu.safe_limit(keys[0])
    with pytest.raises(pu.OverflowRiskError):
        pu.multiply(lock(limit, limit), k, multiplier_max_abs=abs(k))


def test_limit_is_exact(keys, lock):
    limit = pu.safe_limit(keys[0])
    for value in (limit, -limit):
        assert pu.decrypt(keys[1], lock(value, limit)) == value
    with pytest.raises(pu.OverflowRiskError):
        lock(limit + 1, limit + 1)

    almost = lock(limit - 1, limit - 1)
    one = lock(1, 1)
    assert pu.decrypt(keys[1], almost + one) == limit
    with pytest.raises(pu.OverflowRiskError):
        almost + one + one
    with pytest.raises(pu.OverflowRiskError):
        almost - one - one


def test_bound_uses_the_worst_case_not_the_actual_value(lock):
    small = lock(1, 5)
    assert (small + small).max_abs == 10
    assert (small - small).max_abs == 10
    assert pu.multiply(small, 2, multiplier_max_abs=7).max_abs == 35


def test_repeated_doubling_is_right_until_it_stops(keys, lock):
    locked, plain = lock(1, 1), 1
    with pytest.raises(pu.OverflowRiskError):
        for _ in range(TEST_BITS):
            locked, plain = locked + locked, plain * 2
            assert pu.decrypt(keys[1], locked) == plain
    assert plain <= pu.safe_limit(keys[0]) < plain * 2


def test_broken_promises_are_rejected(lock):
    with pytest.raises(pu.OverflowRiskError):
        lock(-11, 10)
    with pytest.raises(pu.OverflowRiskError):
        pu.multiply(lock(1), -11, multiplier_max_abs=10)


def test_huge_multiplier_of_a_zero_bound_is_rejected(keys, lock):
    too_big = pu.safe_limit(keys[0]) + 1
    with pytest.raises(pu.OverflowRiskError):
        pu.multiply(lock(0, 0), too_big, multiplier_max_abs=too_big)


def test_decrypt_notices_a_false_bound(keys, lock):
    honest = lock(100, 100)
    altered = pu.Encrypted(honest._number, max_abs=10, scale=1)
    with pytest.raises(pu.OverflowRiskError):
        pu.decrypt(keys[1], altered)


# --- Scaling ---


@pytest.mark.parametrize("x", [0, 0.1, -0.1, 3.75, -2.5, 1 / 3, 899.123456789])
@pytest.mark.parametrize("scale", [1, 10**5, 2**40])
def test_quantize_error_is_at_most_half_a_step(x, scale):
    error = abs(Fraction(pu.quantize(x, scale), scale) - Fraction(x))
    assert error <= Fraction(1, 2 * scale)


def test_quantize_is_exact_for_large_scales():
    assert pu.quantize(0.1, 2**100) == Fraction(0.1) * 2**100


@pytest.mark.parametrize("x", [float("nan"), float("inf"), float("-inf")])
def test_quantize_rejects_non_finite_numbers(x):
    with pytest.raises(ValueError):
        pu.quantize(x, 10)


def test_scales_multiply(keys, lock):
    """0.4 * (2 - 1), one step of the exchange in Ruan 2019."""
    q = 10**5
    difference = lock(pu.quantize(2, q), scale=q) - lock(pu.quantize(1, q), scale=q)
    result = pu.multiply(
        difference, pu.quantize(0.4, q), multiplier_max_abs=q, multiplier_scale=q
    )
    assert result.scale == q**2
    assert pu.dequantize(pu.decrypt(keys[1], result), result.scale) == 0.4


def test_different_scales_cannot_be_added(lock):
    for operation in (pu.add, pu.subtract):
        with pytest.raises(ValueError, match="scales differ"):
            operation(lock(1, scale=10), lock(1, scale=100))


# --- Other safeguards ---


def test_floats_and_bools_are_rejected(lock):
    for bad in (1.0, True, "1"):
        with pytest.raises(TypeError):
            lock(bad)
        with pytest.raises(TypeError):
            pu.multiply(lock(1), bad, multiplier_max_abs=10)


def test_different_keys_cannot_be_mixed(lock):
    with pytest.warns(pu.InsecureKeyWarning):
        other_key, _ = pu.generate_keypair(TEST_BITS)
    with pytest.raises(ValueError, match="different public keys"):
        lock(1) + pu.encrypt(other_key, 1, max_abs=BOUND)


def test_same_value_locks_differently_each_time(lock):
    assert lock(5).ciphertext() != lock(5).ciphertext()


def test_multiplying_by_zero_does_not_show(lock):
    zero = pu.multiply(lock(5), 0, multiplier_max_abs=10)
    assert zero.ciphertext() != 1
