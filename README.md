# Encrypted control for dynamic systems

Python replications of two published papers that run control and estimation
calculations on encrypted numbers:

- Ruan, Gao and Wang, "Secure and Privacy-Preserving Consensus," IEEE TAC 2019.
  [arXiv](https://arxiv.org/abs/1707.04491), [DOI](https://doi.org/10.1109/tac.2019.2890887)
- Alanwar et al., "Privacy-Preserving Set-Based Estimation Using Partially
  Homomorphic Encryption," European Journal of Control 2023.
  [arXiv](https://arxiv.org/abs/2010.11097), [DOI](https://doi.org/10.1016/j.ejcon.2023.100786)

This is an independent replication for study. It is not the authors' code.

## Status

| Milestone | State |
| --- | --- |
| 0. Project setup | Done |
| 1. Paillier tools | Done |
| 2. Ruan 2019 | Plain, whole-number and encrypted versions done, with the Theorem 4 attack, the six-board run and a differential privacy comparison. See [results](docs/ruan2019.md) |
| 3. Alanwar 2023, simplified version first | Not started |

## Setup

Tested on Python 3.13.

```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

## The idea

Paillier encryption lets you calculate with locked numbers. You can add two of
them, subtract them, or multiply one by a plain number, all without the key.
You cannot multiply two locked numbers together.

To see the arithmetic with numbers small enough to check by hand:

```
python src/toy_paillier_INSECURE.py
```

## Using the tools

Run this from the `src` folder:

```python
import paillier_utils as pu

public_key, private_key = pu.generate_keypair()  # 2048 bits

Q = 10**5            # scale: keeps five decimal places
LIMIT = 100 * Q      # public knowledge: these values stay within 100

a = pu.encrypt(public_key, pu.quantize(2.5, Q), max_abs=LIMIT, scale=Q)
b = pu.encrypt(public_key, pu.quantize(-1.25, Q), max_abs=LIMIT, scale=Q)

# (a - b) * 0.4, where the multiplier is known to stay within 1
result = pu.multiply(a - b, pu.quantize(0.4, Q),
                     multiplier_max_abs=Q, multiplier_scale=Q)

print(pu.dequantize(pu.decrypt(private_key, result), result.scale))  # 1.5
```

Two things to know:

- **Overflow.** Paillier numbers wrap around when they get too large, and `phe`
  does not always notice. These tools track the largest possible value and
  raise `OverflowRiskError` before that can happen.
- **`max_abs` is public.** Choose it from what everyone already knows, never
  from the secret value. `max_abs=abs(value)` would give the size away.

## Files

| Path | Contents |
| --- | --- |
| `src/toy_paillier_INSECURE.py` | Teaching example with primes 5 and 7. Not secure |
| `src/paillier_utils.py` | Scaling, encryption, arithmetic and the overflow check |
| `src/zonotope_estimator.py` | Alanwar 2023 set estimator, no encryption |
| `experiments/alanwar_check_bounds.py` | Checks whether the true position stays inside the sets |
| `tests/` | Tests for the files in `src/` |
| `src/consensus.py` | Ruan 2019, plain version |
| `src/consensus_quantized.py` | Ruan 2019 with whole-number messages, and its error limit |
| `src/consensus_encrypted.py` | Ruan 2019 with encrypted messages |
| `src/attacks.py` | The spy from Theorem 4 of Ruan 2019 |
| `src/noise_consensus.py` | Consensus with differential privacy noise, for comparison |
| `src/weight_check.py` | Which weights could explain a step in the paper's Figure 4 |
| `experiments/` | Scripts that make the figures and tables in `results/` |
| `tests/` | Tests for all of the above |
| `docs/ruan2019.md` | Ruan 2019 results and findings |
| `docs/assumptions.md` | Values the papers leave out, and what we use instead |
| `docs/alanwar-noise-bounds.md` | Result of the bounds check |
