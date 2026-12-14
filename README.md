# quant-pricing-notes

Some research notes, Python implementations, and Lean 4 formalizations for pricing and bounding structured derivatives.

Each product lives in its own top-level subdirectory with a consistent layout:

- `paper/` LaTeX source and compiled PDF.
- `data/` synthetic or reference inputs and exact rational hedge .
- `python/` Python package for numerical bounds and certificate verification.
- `lean/` Lean 4 proofs of the core theorems and an executable rational certificate verifier.

## Products

| Directory | Topic | Python | Lean 4 |
| --- | --- | --- | --- |
| `autocalls/` | Sharp model-free bounds, $K + J + 2$ common support, and verifiable hedges for autocalls from finitely many option quotes | `autocalls_bounds` (`unittest`) | Core theorems + executable verifier (`lake build`) |
| `swaptions/` | Three-smile swaption consistency, five-leg arbitrage certificates, and sharp midcurve/Bermudan bounds | `swaption_bounds` (`unittest`) | Numeraire identities, five-leg hedge, counterexamples (`lake build`) |
| `asian-seasoning/` | Seasoned Asian option strike-lookup defect, horizontal smile translations, sharp error bounds, WTI static threshold, SOFR collar, and FX cut bounds | `asian_seasoning` (`unittest`) | Rebooking, vanilla hedge, WTI threshold, SOFR collar, FX cut (`lake build`) |
| `quantlib-audit-1.44/` | QuantLib 1.44 audit (25 issues, 14 high-priority across CIR, G2, Bachelier, Black Greeks, distributions, and copulas) | `quantlib_audit` (`unittest`) | Core algebraic and no-arbitrage invariants (`lake build`) |

## Quick start

```bash
# Autocalls: verify rational certificate and K+J+2 lower-bound constructions (stdlib only)
cd autocalls/python
python -m autocalls_bounds.cli verify
python -m autocalls_bounds.cli single-autocall
python -m unittest discover -s tests -v

# Autocalls: build Lean 4 proofs and run executable verifier
cd ../lean
lake build
lake exe verify-cert ../data/static.csv ../data/dynamic.csv

# Swaptions: verify all exact rational certificates (stdlib only) and run tests
cd ../../swaptions/python
python -m swaption_bounds.cli verify
python -m unittest discover -s tests -v

# Swaptions: build Lean 4 proofs
cd ../lean
lake build

# Asian seasoning: run checks and tests
cd ../../asian-seasoning/python
python -m asian_seasoning.cli check
python -m unittest discover -s tests -v

# Asian seasoning: build Lean 4 proofs
cd ../lean
lake build

# QuantLib 1.44 audit: run reference checks and tests
cd ../../quantlib-audit-1.44/python
python -m quantlib_audit.cli check
python -m unittest discover -s tests -v

# QuantLib 1.44 audit: build Lean 4 proofs
cd ../lean
lake build
```
