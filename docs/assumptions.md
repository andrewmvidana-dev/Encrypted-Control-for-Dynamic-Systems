# Assumptions

When a paper does not state a value, it is marked MISSING here, with the default
we chose. "MISSING" means it was not found in the text of the arXiv version
(1707.04491v4 or 2010.11097v2). The authors' code may contain it.

Change a default here first, then in the code.

## Our own choices

| Item | Choice | Reason |
| --- | --- | --- |
| Library | `phe` 1.5.0 | Established library, so no hand-written cryptography |
| Default key length | 2048 bits | Shorter keys work but give an `InsecureKeyWarning` |
| Key length in most tests | 256 bits, insecure | Speed. One test uses 2048 bits |
| Rounding | Nearest integer, ties to even | Error is at most 1 / (2Q). Ruan's stated bound is the looser 1 / Q |
| Safe limit | `n // 3 - 1` | The largest integer `phe` accepts |
| Size bounds | Public, worst case, given by the caller | A bound computed from the secret value would reveal its size |

### Overflow in phe

Checked with `phe` 1.5.0 at 256 and 2048 bits. M is the largest integer that
`phe` accepts.

| Calculation on locked M | What `phe` returns |
| --- | --- |
| M * 2 | Raises `OverflowError` |
| M * 3 | A wrong, negative number, with no error |
| M * 4 | A wrong number, with no error |
| M * -3, M * -4 | Wrong numbers, with no error |
| M + M + M | A wrong number, with no error |

`phe` leaves the middle third of the key's range empty and raises an error only
if a result lands there. A larger overflow can pass over that gap. This is why
`src/paillier_utils.py` tracks the largest possible value.

## Ruan 2019, simulation

The paper states: 4 agents in an undirected ring, starting values 1, 2, 4, 8,
step size 0.5, weight range 0.01 to 0.99, Q = 10^5, 256-bit keys.

| Value | Paper | Default |
| --- | --- | --- |
| Weight distribution after step 0 | Any distribution in the range is allowed. The one used is MISSING | Uniform |
| Secret factors at step 0 | "Randomly chosen from R". How they were drawn is MISSING | Uniform on -0.99 to 0.99 |
| Random seed | MISSING | 0 |
| Network for the Theorem 4 spy | One link from Alice to Eve, the rest not specified | Chain: Alice, Eve, agent 3, agent 4, with the starting values above |
| Ring order | Not in the text. The legend of Figure 5 implies 1-2-3-4-1 | 1-2-3-4-1 |
| Public limit on the size of a state | Not discussed | 100. Needed for the overflow check, and never computed from the states |
| When rounding happens | States are rounded at each step and turned back into real numbers for the update | Same. Factors are rounded to the same scale |

The step 0 default allows negative values because Figure 4 needs one (see
[ruan2019.md](ruan2019.md)). It is still weaker than the paper's privacy proof,
which needs factors that can be any real number. It is enough to check
convergence, not privacy.

## Ruan 2019, six Raspberry Pi boards

The paper states: starting values 777, 168, 788, 242, 610, 899, average 580.67,
64-byte key.

| Value | Paper | Default |
| --- | --- | --- |
| Which boards are neighbors | MISSING from the text | Undirected ring 1-3-2-4-5-6, the only ring that fits Figure 12 |
| Step size | MISSING | 0.5, as in the simulation |
| Weight range | MISSING | 0.01 to 0.99, as in the simulation |
| Scale Q | MISSING | 10^5, as in the simulation |

With a ring, each board has 2 neighbors, so the paper's rule (upper weight below
1 / sqrt(step size * most neighbors)) gives a limit of 1. A different graph
needs a new weight range or step size.

Public limit on the size of a state: 2,000 (our choice, for the overflow check).

## Differential privacy comparison

| Value | Default | Reason |
| --- | --- | --- |
| Algorithm | Laplace noise once, on the starting state | Smallest error of the algorithms in arXiv 1512.09039 |
| Change that must stay hidden (delta) | 1 | Our choice. The error scales with it |
| Epsilon values | 0.1 to 10 | Our choice |

## Alanwar 2023

The paper states: 1024-bit key, starting region of 8 x 8 m^2, real quadcopter
data. It stores each number as an integer and an exponent, where we use one
fixed scale.

| Value | Paper | Default |
| --- | --- | --- |
| Motion matrix F | MISSING | Identity, as in the authors' code |
| Process noise bound | MISSING | 0.1 m per axis per step, as in the authors' code |
| Measurement noise bounds | MISSING | 0.1 m on x and z, 0.4 m on y, as in the authors' C++ code for Protocol 1 with zonotopes |
| Starting region | 8 x 8 m^2, height not stated | +/-7.5 m on every axis, as in the authors' code |
| Precision of the integer encoding | MISSING | Decide when encryption is added |
| Zonotope order kept after reduction | MISSING | At most 300 generators |

These noise bounds do not hold on the authors' flight data. See
[alanwar-noise-bounds.md](alanwar-noise-bounds.md).
