"""A tiny Paillier example for learning. NOT SECURE.

The primes are 5 and 7, so anyone can factor n = 35 and read every message.
Use this file to follow the arithmetic by hand. Use paillier_utils.py for
everything else.

Run it to print the worked example:

    python src/toy_paillier_INSECURE.py
"""

from math import gcd

P = 5
Q = 7
N = P * Q  # 35, the public key
N_SQUARED = N * N  # 1225, locked numbers live between 0 and this
G = N + 1  # 36, the usual simple choice of generator


def L(u):
    """The Paillier "L function": (u - 1) / n, which is always a whole number here."""
    return (u - 1) // N


# The private key.
LAMBDA = (P - 1) * (Q - 1)  # 24
MU = pow(L(pow(G, LAMBDA, N_SQUARED)), -1, N)  # 19


def encrypt(message, r):
    """Lock a message from 0 to 34: g^message * r^n mod n^2.

    r is normally a fresh random number. Here the caller picks it, so that the
    result can be checked by hand.
    """
    if not 0 <= message < N:
        raise ValueError(f"message must be from 0 to {N - 1}, got {message}")
    if not 0 < r < N or gcd(r, N) != 1:
        raise ValueError(f"r must be from 1 to {N - 1} and share no factor with {N}")
    return pow(G, message, N_SQUARED) * pow(r, N, N_SQUARED) % N_SQUARED


def decrypt(locked):
    """Unlock a number: L(locked^lambda mod n^2) * mu mod n."""
    return L(pow(locked, LAMBDA, N_SQUARED)) * MU % N


def add(locked_a, locked_b):
    """Multiplying two locked numbers adds the messages inside them."""
    return locked_a * locked_b % N_SQUARED


def multiply(locked, k):
    """Raising a locked number to the power k multiplies its message by k."""
    return pow(locked, k, N_SQUARED)


if __name__ == "__main__":
    locked_3 = encrypt(3, r=2)
    locked_4 = encrypt(4, r=3)
    locked_sum = add(locked_3, locked_4)
    print("TOY EXAMPLE, NOT SECURE")
    print(f"n = {N}, n^2 = {N_SQUARED}, lambda = {LAMBDA}, mu = {MU}")
    print(f"Encrypt 3 with r = 2:      {locked_3}")
    print(f"Encrypt 4 with r = 3:      {locked_4}")
    print(f"Multiply the locked pair:  {locked_sum}")
    print(f"Decrypt it:                {decrypt(locked_sum)}  (3 + 4)")
    print(f"Decrypt 683^5 mod 1225:    {decrypt(multiply(locked_3, 5))}  (5 * 3)")
