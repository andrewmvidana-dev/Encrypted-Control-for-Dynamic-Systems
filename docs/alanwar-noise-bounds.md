# Alanwar 2023: does the truth stay inside the set?

**No, not on the authors' flight data.** The paper's guarantee holds only if the
noise stays within the stated bounds, and the measurement noise does not.

A *zonotope* is a box-like region with a center and a size. The *corrected set*
is the region right after the measurements are used, and is the one the paper's
guarantee covers. The *plotted set* adds the 0.1 m motion allowance, and is the
one the authors' code saves.

| Bounds on x and z / y (m) | Used in the authors' code for | Outside plotted set | Outside corrected set |
| --- | --- | --- | --- |
| 0.1 / 0.4 | Protocol 1 zonotope, C++ | 3.18% | 18.44% |
| 0.2 / 0.4 | Protocol 1 zonotope, MATLAB | 0.78% | 2.57% |
| 0.2 / 0.8 | Protocol 1 constrained | 0.78% | 1.70% |
| 0.15 / 0.78 | Protocol 2 zonotope, C++ | 1.66% | 3.40% |
| 0.2 / 0.92 | Protocol 2 constrained | 0.78% | 1.70% |
| 0.8 (x), 0.4 (z) / 0.5 | Fitted to this flight by us | 0% | 0% |

All rows use our Protocol 1 zonotope estimator, so they compare bounds, not
protocols. Each covers 9,911 steps. Another 857 were left out because motion
capture had a gap of 50 ms or more.

## Which bounds to use

- **To replicate the paper:** 0.1 / 0.4. These reproduce the authors' saved sets.
- **To test the guarantee:** simulated noise that stays within those bounds.
- The fitted bounds describe this one flight. They guarantee nothing elsewhere.

## Run it

The authors' repository has no license, so its data is not included here. Clone
it separately and pass its path:

```
git clone https://github.com/aalanwar/Encrypted-set-based-estimation ../alanwar
python experiments/alanwar_check_bounds.py ../alanwar
```
