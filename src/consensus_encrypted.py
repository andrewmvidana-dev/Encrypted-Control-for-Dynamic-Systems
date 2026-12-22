"""Ruan 2019 consensus with encrypted messages (Section III, Figure 1).

One exchange. Agent i wants to know how far neighbour j is from it, without either
of them showing its state:

    1. request   i locks -X_i with its own key and sends it to j.
    2. answer    j locks X_j with i's key and adds, giving a locked X_j - X_i.
                 j multiplies by its secret factor A_ji and sends the result back.
    3. open      i unlocks A_ji * (X_j - X_i) and multiplies by its own secret A_ij.

"Locked" means encrypted: anyone can calculate with the number, but only the holder
of the private key can read it. The unlocked replies are the same whole numbers as in
consensus_quantized.py, so the two versions must agree exactly, not just closely.

All agents run inside one program here. Nothing is sent over a network.
"""
import numpy as np

import paillier_utils as pu
from consensus import EPS, RING, X0, draw_run
from consensus_quantized import Q_PAPER, apply_totals

# Public promise: no state is ever larger than this. Choose it from what everyone
# already knows. An agent whose state breaks the promise stops with OverflowRiskError.
STATE_LIMIT = 100
# Public promise: no secret factor is larger than this (the paper's range ends at 0.99).
FACTOR_LIMIT = 1


class Agent:
    """One participant. Names that start with an underscore never leave the agent."""

    def __init__(self, state, keypair, scale=Q_PAPER, state_limit=STATE_LIMIT):
        self.public_key, self._private_key = keypair
        self.state = state
        self.scale = scale
        self.max_state = state_limit * scale

    def _whole_state(self):
        return pu.quantize(self.state, self.scale)

    def request(self):
        """Step 1: my negated state, locked with my own key."""
        return pu.encrypt(self.public_key, -self._whole_state(),
                          max_abs=self.max_state, scale=self.scale)

    def answer(self, request, factor):
        """Step 2: factor * (my state - their state), still locked with their key."""
        mine = pu.encrypt(request.public_key, self._whole_state(),
                          max_abs=self.max_state, scale=self.scale)
        reply = pu.multiply(mine + request, pu.quantize(factor, self.scale),
                            multiplier_max_abs=FACTOR_LIMIT * self.scale,
                            multiplier_scale=self.scale)
        reply.ciphertext()  # mixes in fresh randomness before the reply is sent
        return reply

    def open(self, reply):
        """Step 3, first half: unlock a reply. Returns a whole number, scale Q^2."""
        return pu.decrypt(self._private_key, reply)


def encrypted_step(agents, edges, factors, eps=EPS):
    """One step for every agent. Returns the replies, in the order quantized_step uses."""
    scale = agents[0].scale
    requests = [agent.request() for agent in agents]
    totals = [0] * len(agents)
    replies = []
    for (i, j), (a_i, a_j) in zip(edges, factors):
        to_i = agents[i].open(agents[j].answer(requests[i], a_j))
        to_j = agents[j].open(agents[i].answer(requests[j], a_i))
        totals[i] += pu.quantize(a_i, scale) * to_i
        totals[j] += pu.quantize(a_j, scale) * to_j
        replies.append((to_i, to_j))
    new = apply_totals([agent.state for agent in agents], totals, scale, eps)
    for agent, state in zip(agents, new):
        agent.state = state
    return replies


def simulate_encrypted(keypairs, x0=X0, edges=RING, steps=30, eps=EPS, seed=0,
                       step0="signed", scale=Q_PAPER, state_limit=STATE_LIMIT):
    """Same random factors as the other versions. Each agent keeps one key pair."""
    if len(keypairs) != len(x0):
        raise ValueError("each agent needs its own key pair")
    agents = [Agent(x, keys, scale, state_limit)
              for x, keys in zip(np.asarray(x0, dtype=float), keypairs)]
    states, replies = [np.array([a.state for a in agents])], []
    for factors in draw_run(seed, steps, len(edges), step0):
        replies.append(encrypted_step(agents, edges, factors, eps))
        states.append(np.array([a.state for a in agents]))
    return np.array(states), replies
