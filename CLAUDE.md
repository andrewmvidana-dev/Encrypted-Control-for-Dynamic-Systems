# Working rules

**This repository is public.** Never commit planning notes, meeting notes,
unpublished ideas, names from private conversations, or paper PDFs. Link to
papers instead. If unsure whether something is private, ask Andrew.

## How to work

- Plan first. Show the plan and the diff, and get Andrew's approval before
  pushing or opening a pull request.
- Explain as you go: main point first, then steps, in plain language. Define
  coding and cryptography terms the first time you use them.
- Build in layers, each matching the one before: plain floating point, then
  quantized integers, then encrypted with small keys, then encrypted at 2048 bits.
- Tests decide. A milestone is not done until its checks pass. If a test fails,
  find the cause. Do not loosen the test.

## Cryptography

- Use `phe` through `src/paillier_utils.py`. Do not write a custom scheme.
  `src/toy_paillier_INSECURE.py` is the one exception and is for teaching only.
- Encrypt integers, not floats. `phe` shows a float's exponent to everyone.
- `max_abs` and `multiplier_max_abs` are public. Never compute them from a secret.
- Label keys under 2048 bits as insecure in file names, plots and logs.

## Papers

- If a paper does not state a value, do not guess silently. Mark it MISSING in
  `docs/assumptions.md` and record the default.
- Do not copy code from the authors' repositories. No license was found when
  they were checked.
- Do not run the prebuilt binaries (`HW`, `HW_debug`) in the Alanwar repository.

## Commands

```
python -m pytest                       # run the tests
python src/toy_paillier_INSECURE.py    # print the toy example
```
