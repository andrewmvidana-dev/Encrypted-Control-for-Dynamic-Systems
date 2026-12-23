"""The spy from Theorem 4 of Ruan 2019.

Eve follows the protocol but writes down everything she sees. If she is Alice's only
neighbour, every change in Alice's state comes from their shared link, and Eve can
work out each change. She adds them up and works backward (eq. 28):

    guess of x_A[0] = x_E[P] + eps * sum over k < P of a_EA * a_AE * (x_A[k] - x_E[k])

Eve breaks no encryption. She uses only her own states, her own secret factors and the
replies she is allowed to unlock.
"""
from dataclasses import dataclass

import numpy as np

from paillier_utils import quantize


@dataclass(frozen=True)
class EveView:
    """Everything the attack may use. Nothing here comes from Alice's private data."""

    states: np.ndarray  # Eve's own states, one more than the number of steps
    factors: np.ndarray  # Eve's own secret factor on the link to Alice, per step
    replies: list  # whole numbers Eve unlocked on that link, scale Q^2
    scale: int
    eps: float


def collect_view(states, factors, replies, edges, eve, alice, scale, eps):
    """Pick Eve's part out of a full run (whole-number or encrypted version)."""
    for e, link in enumerate(edges):
        if set(link) == {eve, alice}:
            side = link.index(eve)
            return EveView(states[:, eve], factors[:, e, side],
                           [step[e][side] for step in replies], scale, eps)
    raise ValueError("Eve and Alice are not neighbours")


def theorem4_guess(view):
    """Eve's guess of Alice's starting state after 0, 1, 2, ... steps (eq. 28)."""
    own = [quantize(a, view.scale) for a in view.factors]
    # Whole-number arithmetic, so the running total has no rounding error of its own.
    total, totals = 0, [0]
    for a, reply in zip(own, view.replies):
        total += a * reply
        totals.append(total)
    return np.array([x + view.eps * (t / view.scale**3)
                     for x, t in zip(view.states, totals)])
