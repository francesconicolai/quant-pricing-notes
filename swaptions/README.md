# When Three Swaption Smiles Cannot Coexist

Cross-strike consistency conditions for three swaption smiles ($S$, $L$, $F$), exact five-option semi-static arbitrage certificates, two-option same-expiry static tests, and sharp state-price LP bounds for midcurve and two-exercise Bermudan swaptions.

## Layout

- `paper/` contains the clean LaTeX source (`Swaptions.tex`) and compiled PDF (`Swaptions.pdf`).
- `data/examples/` contains synthetic JSON quote books (`ticket.json`, `forward.json`, `full.json`, `repaired.json`, `blocks.json`).
- `data/outputs/` contains exact rational tree and LP dual certificates (`exact_trees.json`) and reference logs.
- `python/` contains the typed Python package `swaption_bounds` and its unit/regression test suite.
- `lean/` contains the Lean 4 formalization of the numeraire identities, five-leg pathwise hedge, payment-delay residual, and counterexamples.

## Python usage

All commands run from `swaptions/python` (or after `pip install -e swaptions/python`):

```bash
# Exact rational verification of all examples and all 12 certificates (standard library only)
python -m swaption_bounds.cli verify

# Check a specific JSON book (requires numpy and scipy)
python -m swaption_bounds.cli check-book ../data/examples/ticket.json

# Run HiGHS dual-simplex vs interior-point solver cross-check
python -m swaption_bounds.cli compare-solvers

# Run the full test suite
python -m unittest discover -s tests -v
```

## Lean 4 usage

Tested with Lean `v4.36.0` (no external dependencies):

```bash
cd swaptions/lean
lake build
```
