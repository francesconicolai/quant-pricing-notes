# QuantLib 1.44 Mathematical and Numerical Audit

Audit of QuantLib 1.44 identifying 25 issues (14 high-priority) across short-rate models, stochastic processes, option calculators, probability distributions, and copulas, together with independent Python reference checks and Lean 4 proofs of the violated algebraic invariants.

## Layout

- `paper/` contains the clean black-and-white LaTeX report (`QuantLibAudit.tex`) and compiled PDF (`QuantLibAudit.pdf`).
- `data/` contains the audit evidence tables (`findings.csv`, `checks.csv`, `experiment.csv`, `native.csv`, `copulas.csv`, `examples.csv`, `grid.csv`, `leads.csv`) and `native.cpp`.
- `python/` contains independent Python reference calculations and unit tests verifying the mathematical ground truth for the headline findings.
- `lean/` contains Lean 4 proofs of the algebraic invariants violated by QuantLib 1.44 (R1, R3, R6, O1/O5, O3, C1/C5).

## Python usage

```bash
cd quantlib-audit-1.44/python
python -m quantlib_audit.cli check
python -m unittest discover -s tests -v
```

## Lean 4 usage

Tested with Lean `v4.36.0` (no external dependencies):

```bash
cd quantlib-audit-1.44/lean
lake build
```
