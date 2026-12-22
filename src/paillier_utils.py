"""Paillier encryption for scaled integers, with an overflow check.

This wraps the `phe` library. It does not implement any cryptography itself.

Why a wrapper is needed: Paillier arithmetic wraps around, like a clock. `phe`
notices some overflows when it decrypts, but not all of them. Its largest
allowed number times 2 raises an error, while the same number times 3 or 4
decrypts to a wrong value with no error.

So each locked number here carries two extra facts, both readable by anyone:

* max_abs: the largest size the hidden value could have. Every operation
  updates it, and stops with OverflowRiskError before it passes the safe limit.
* scale: the whole number that the real value was multiplied by. A state scaled
  by Q times a weight scaled by Q has scale Q^2.

IMPORTANT: choose max_abs from what is publicly known ("speeds stay below
50 m/s"), never from the secret value itself. abs(value) would reveal the
number's size to everyone. The same goes for multiplier_max_abs.
"""

import operator
import warnings
from dataclasses import dataclass, field
from fractions import Fraction

from phe import paillier

MIN_SECURE_BITS = 2048


class OverflowRiskError(OverflowError):
    """A value is, or could become, too large to decrypt correctly."""


class InsecureKeyWarning(UserWarning):
    """The key is too short to protect real data."""


# --- Real numbers to integers and back ---------------------------------------


def quantize(x, scale):
    """Turn a real number into an integer: round(x * scale).

    The product is computed exactly before rounding, so the error in the real
    number is at most 1 / (2 * scale). Exact ties go to the even integer.
    """
    scale = _positive_int(scale, "scale")
    try:
        return round(Fraction(x) * scale)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"cannot quantize {x}: it is not a finite number") from error


def dequantize(value, scale):
    """Turn a scaled integer back into a real number: value / scale."""
    return _exact_int(value, "value") / _positive_int(scale, "scale")


# --- Keys --------------------------------------------------------------------


def generate_keypair(bits=MIN_SECURE_BITS):
    """Return (public_key, private_key). Short keys work, but give a warning."""
    if bits < MIN_SECURE_BITS:
        warnings.warn(
            f"INSECURE KEY: {bits} bits. Use it for tests and timing only; "
            f"real data needs at least {MIN_SECURE_BITS} bits.",
            InsecureKeyWarning,
            stacklevel=2,
        )
    return paillier.generate_paillier_keypair(n_length=bits)


def safe_limit(public_key):
    """The largest absolute value that is certain to decrypt correctly.

    `phe` reserves the bottom third of the key's range for positive numbers and
    the top third for negative ones, so this is about one third of n.
    """
    return public_key.max_int


# --- Locked numbers ----------------------------------------------------------


@dataclass(frozen=True)
class Encrypted:
    """A locked integer with its public size bound and scale.

    Make one with encrypt(), not directly: encrypt() is what checks that the
    bound is true.
    """

    _number: paillier.EncryptedNumber = field(repr=False)
    max_abs: int
    scale: int

    @property
    def public_key(self):
        return self._number.public_key

    def ciphertext(self):
        """The locked number as an integer, safe to show or send.

        `phe` mixes in fresh randomness first if this is the result of a
        calculation. Without that, multiplying by 0 would give a plain 1.
        """
        return self._number.ciphertext()

    def __add__(self, other):
        if not isinstance(other, Encrypted):
            return NotImplemented
        return add(self, other)

    def __sub__(self, other):
        if not isinstance(other, Encrypted):
            return NotImplemented
        return subtract(self, other)


def encrypt(public_key, value, *, max_abs, scale=1):
    """Lock an integer.

    value:   the integer to hide. For a real number, call quantize() first and
             pass the same scale here.
    max_abs: a public promise that abs(value) never exceeds this. It is on the
             same scale as value. Do not compute it from value.
    """
    value = _exact_int(value, "value")
    max_abs = _bound(max_abs, "max_abs")
    scale = _positive_int(scale, "scale")
    if abs(value) > max_abs:
        raise OverflowRiskError("value is larger than the promised max_abs")
    _check_limit(public_key, max_abs)
    return Encrypted(public_key.encrypt(value), max_abs, scale)


def decrypt(private_key, encrypted):
    """Unlock and return the exact integer. Use dequantize() for a real number."""
    value = int(private_key.decrypt(encrypted._number))
    if abs(value) > encrypted.max_abs:
        raise OverflowRiskError(
            "the decrypted value is larger than its tracked bound, "
            "so the locked number or its bound was altered"
        )
    return value


def add(a, b):
    """Locked a + locked b."""
    max_abs = _combined_bound(a, b)
    return Encrypted(a._number + b._number, max_abs, a.scale)


def subtract(a, b):
    """Locked a - locked b.

    The bounds still add: 5 - (-5) is 10.
    """
    max_abs = _combined_bound(a, b)
    return Encrypted(a._number - b._number, max_abs, a.scale)


def multiply(encrypted, multiplier, *, multiplier_max_abs, multiplier_scale=1):
    """Locked number times a plain integer.

    multiplier_max_abs: a public promise about the size of the multiplier. If
        the multiplier is itself secret, do not use abs(multiplier): the result
        carries this bound, so the receiver could work the multiplier out.
    multiplier_scale: the scale of the multiplier. The two scales multiply.
    """
    multiplier = _exact_int(multiplier, "multiplier")
    multiplier_max_abs = _bound(multiplier_max_abs, "multiplier_max_abs")
    multiplier_scale = _positive_int(multiplier_scale, "multiplier_scale")
    if abs(multiplier) > multiplier_max_abs:
        raise OverflowRiskError(
            "multiplier is larger than the promised multiplier_max_abs"
        )
    max_abs = encrypted.max_abs * multiplier_max_abs
    _check_limit(encrypted.public_key, max_abs)
    # phe also needs the multiplier itself to fit, which matters if max_abs is 0.
    _check_limit(encrypted.public_key, multiplier_max_abs)
    return Encrypted(
        encrypted._number * multiplier, max_abs, encrypted.scale * multiplier_scale
    )


# --- Checks ------------------------------------------------------------------


def _combined_bound(a, b):
    if a.public_key != b.public_key:
        raise ValueError("the two numbers were locked with different public keys")
    if a.scale != b.scale:
        raise ValueError(f"the scales differ: {a.scale} and {b.scale}")
    max_abs = a.max_abs + b.max_abs
    _check_limit(a.public_key, max_abs)
    return max_abs


def _check_limit(public_key, max_abs):
    limit = safe_limit(public_key)
    if max_abs > limit:
        raise OverflowRiskError(
            f"the value could need {max_abs.bit_length()} bits, but this key is "
            f"only safe up to {limit.bit_length()} bits. Use a longer key, a "
            "smaller scale, or tighter bounds."
        )


def _exact_int(value, name):
    """Accept Python and NumPy integers. Reject floats, which phe would accept
    while showing their exponent, a hint at the number's size."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not a bool")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(
            f"{name} must be an integer, not {type(value).__name__}; "
            "use quantize() for real numbers"
        ) from None


def _bound(value, name):
    value = _exact_int(value, name)
    if value < 0:
        raise ValueError(f"{name} cannot be negative")
    return value


def _positive_int(value, name):
    value = _exact_int(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value
