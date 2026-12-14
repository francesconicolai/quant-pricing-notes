# Seasoned Asian Options, Smile Translations, and Static Bounds

Analysis of the QuantLib 1.44 seasoned arithmetic Asian option strike-lookup defect (`TurnbullWakemanAsianEngine` and `ChoiAsianEngine`), horizontal smile translation validity, sharp model-free error bounds, exact WTI static arbitrage thresholds, and four related algebraic restrictions (SOFR daily collars, convertible discounting, volatility clocks, and 5-currency FX cut inequalities).

## Layout

- `paper/` contains the clean black-and-white LaTeX source (`AsianSeasoning.tex`) and compiled PDF (`AsianSeasoning.pdf`).
- `python/` contains the typed Python package `asian_seasoning` and its unit test suite.
- `lean/` contains the Lean 4 formalization of exact rebooking, the pathwise vanilla hedge, the one-node bound, the WTI static threshold, the SOFR collar identity, and the 5-currency FX cut inequality.

## Python usage

All commands run from `asian-seasoning/python`:

```bash
# Run all numerical checks (Black/TW/Choi reproduction, sharp bounds, WTI threshold, SOFR collar)
python -m asian_seasoning.cli check

# Run the unit test suite
python -m unittest discover -s tests -v
```

## Lean 4 usage

Tested with Lean `v4.36.0` (no external dependencies):

```bash
cd asian-seasoning/lean
lake build
```
