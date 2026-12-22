"""The toy example must match the values worked out by hand."""

import pytest

import toy_paillier_INSECURE as toy


def test_key_values():
    assert (toy.N, toy.N_SQUARED, toy.LAMBDA, toy.MU) == (35, 1225, 24, 19)


def test_worked_example():
    locked_3 = toy.encrypt(3, r=2)
    locked_4 = toy.encrypt(4, r=3)
    assert locked_3 == 683
    assert locked_4 == 1062
    assert toy.add(locked_3, locked_4) == 146
    assert toy.decrypt(146) == 7
    assert toy.decrypt(toy.multiply(locked_3, 5)) == 15


def test_every_message_and_random_number_round_trips():
    for message in range(35):
        for r in range(1, 35):
            if r % 5 and r % 7:
                assert toy.decrypt(toy.encrypt(message, r)) == message


@pytest.mark.parametrize("message, r", [(-1, 2), (35, 2), (3, 0), (3, 5), (3, 14), (3, 35)])
def test_bad_inputs_are_rejected(message, r):
    with pytest.raises(ValueError):
        toy.encrypt(message, r)
