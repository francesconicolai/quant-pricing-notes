# Autocalls from Finitely Many Option Quotes

Sharp model-free bounds, exact common-support counts ($K + J + 2$), face-reduction closure tests, and exact rational superhedging certificates for finite-state autocallable notes calibrated to finitely many European call quotes.

## Layout

- `paper/` contains the clean LaTeX source (`Autocalls.tex`) and compiled PDF (`Autocalls.pdf`).
- `data/` contains the supplied rational certificate (`static.csv`, `dynamic.csv`) and reference LP output (`results.txt`).
- `python/` contains the typed Python package `autocalls_bounds` and its unit/regression test suite.
- `lean/` contains the Lean 4 formalization of the core theorems and an executable rational certificate verifier.

## Python usage

All commands run from `autocalls/python` (or after `pip install -e autocalls/python`):

```bash
# Exact rational check of the supplied certificate (standard library only)
python -m autocalls_bounds.cli verify

# Exact rational check of the six-level example and 420 (K, J) lower-bound constructions (standard library only)
python -m autocalls_bounds.cli single-autocall

# Run the paper's numerical LP table (requires numpy and scipy)
python -m autocalls_bounds.cli benchmark

# Run the full test suite
python -m unittest discover -s tests -v
```

## Lean 4 usage

Tested with Lean `v4.36.0` (no external dependencies):

```bash
cd autocalls/lean
lake build
lake exe verify-cert ../data/static.csv ../data/dynamic.csv
```
