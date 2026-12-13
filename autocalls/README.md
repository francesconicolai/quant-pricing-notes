# Autocalls from Finitely Many Option Quotes

Sharp model-free price bounds, exact barrier conventions, face-reduction closure tests, and exact rational superhedging certificates for finite-state autocallable notes calibrated to finitely many European call quotes.

## Layout

- `paper/` contains `Autocalls.tex` and `Autocalls.pdf`.
- `data/` contains the supplied rational certificate (`static.csv`, `dynamic.csv`) and reference LP output (`results.txt`).
- `python/` contains the modular Python package `autocalls_bounds` and its test suite.
- `lean/` contains the Lean 4 formalization of the core mathematical results and a standalone rational certificate verifier.
- `NOVELTY.md` summarizes the prior-art audit and positioning.

## Python usage

All commands run from `autocalls/python` (or after `pip install -e autocalls/python`):

```bash
# Exact rational check of the supplied certificate (standard library only)
python -m autocalls_bounds.cli verify

# Run the full paper benchmark table and regression checks (requires numpy and scipy)
python -m autocalls_bounds.cli benchmark

# Run the test suite
python -m unittest discover -s tests -v
```

## Lean 4 usage

Tested with Lean `v4.36.0` (no external Mathlib dependency, builds in seconds):

```bash
cd autocalls/lean
lake build
lake exe verify-cert ../data/static.csv ../data/dynamic.csv
```
