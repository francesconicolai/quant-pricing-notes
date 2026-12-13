# quant-pricing-notes

Private collection of research notes, Python implementations, and Lean 4 formalizations for pricing and bounding structured derivatives.

Each product lives in its own top-level subdirectory with a consistent layout:

- `paper/` contains the LaTeX source and compiled PDF.
- `data/` contains synthetic or reference inputs and exact rational hedge certificates.
- `python/` contains a typed, tested Python package for numerical bounds and certificate verification.
- `lean/` contains Lean 4 proofs of the core theorems and an executable rational certificate verifier.

## Products

| Directory | Topic | Python | Lean 4 |
| --- | --- | --- | --- |
| `autocalls/` | Sharp model-free bounds, exact barrier conventions, and verifiable hedges for autocalls from finitely many option quotes | `autocalls_bounds` (`unittest` / `pytest`) | Core theorems + executable verifier (`lake build`) |

## Quick start

```bash
# Verify the autocalls rational certificate with Python (stdlib only)
python -m autocalls_bounds.cli verify

# Run the Python test suite
cd autocalls/python
python -m unittest discover -s tests -v

# Build and run the Lean 4 formalization and verifier
cd autocalls/lean
lake build
lake exe verify-cert ../data/static.csv ../data/dynamic.csv
```
