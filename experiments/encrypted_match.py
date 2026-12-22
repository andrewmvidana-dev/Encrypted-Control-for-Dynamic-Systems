"""Does the encrypted version match, and how long does an exchange take?

    python experiments/encrypted_match.py

For each key length: runs 30 steps and compares every unlocked message and every state
with the whole-number version, then times single exchanges. Writes
results/encrypted_timing.csv. Times depend on the computer.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import paillier_utils as pu
from consensus_encrypted import Agent, simulate_encrypted
from consensus_quantized import simulate_quantized

KEY_BITS = [256, 512, 1024, 2048]
EXCHANGES = 200


def one_direction(asker, helper, factor):
    return asker.open(helper.answer(asker.request(), factor))


rows = []
for bits in KEY_BITS:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pu.InsecureKeyWarning)  # labelled in the output
        keys = [pu.generate_keypair(bits) for _ in range(4)]

    states, replies = simulate_encrypted(keys)
    expected_states, expected_replies = simulate_quantized()
    messages = sum(len(pair) for step in replies for pair in step)
    match = replies == expected_replies and np.array_equal(states, expected_states)

    one, two = Agent(1, keys[0]), Agent(2, keys[1])
    times = []
    for _ in range(EXCHANGES):
        start = time.perf_counter()
        one_direction(one, two, 0.4)
        one_direction(two, one, 0.5)
        times.append(1000 * (time.perf_counter() - start))
    label = "ok" if bits >= pu.MIN_SECURE_BITS else "INSECURE"
    rows.append((bits, label, messages, match, np.mean(times), np.max(times)))
    print(f"{bits} bits ({label}): {messages} messages, exact match: {match}, "
          f"mean {np.mean(times):.2f} ms, max {np.max(times):.2f} ms", flush=True)

with open(ROOT / "results" / "encrypted_timing.csv", "w") as f:
    f.write("key_bits,key_strength,messages_compared,exact_match,mean_ms,max_ms\n")
    for bits, label, messages, match, mean, worst in rows:
        f.write(f"{bits},{label},{messages},{match},{mean:.2f},{worst:.2f}\n")
if not all(row[3] for row in rows):
    sys.exit("MISMATCH: the encrypted and whole-number versions differ")
