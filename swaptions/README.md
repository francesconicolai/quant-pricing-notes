# When Three Swaption Smiles Cannot Coexist

## What we show

Even when three European swaption smiles on a single curve are each individually arbitrage-free and pass every same-strike triangle inequality $C_L(K) \le C_S(K) + C_F(K)$, they can still fail to admit any positive-bond term structure model.

- **Exact three-smile consistency test.** Changing to the common tradable numeraire $N = 1 + c P$ turns the early short-tenor smile $S$ and long-tenor smile $L$ into put transforms under one measure. A positive-bond model exists if and only if the later forward-starting smile $F$ clears the comonotonic spread floor $B(z)$ at every strike, which equals the positive variation of a scaled premium difference $D_z(t)$ and extends along any strip of overlapping one- and two-coupon smiles.
- **Counterexample passing every single-threshold test.** An explicit three-point market passes every same-strike and single-threshold inequality across the entire strike continuum while pricing $F$ at `9.80 bp` against a sharp floor of `19.60 bp`. On a 25 bp strike grid, a five-option semi-static ticket (two early payers, two early receivers, one later payer, plus a contingent bond trade) locks in `7.47 bp` at mid or `4.97 bp` after `0.50 bp` half-spreads.
- **Separate two-option same-expiry static violation.** Positivity of the longer bond $Q > 0$ forces $C_L(1 + x) \le C_S(x)$ at unit accruals, producing a `3.50208 bp` static credit at $x = 5\%$ on smiles that satisfy every same-strike triangle with equality.
- **Sharp midcurve and two-exercise Bermudan bounds.** A state-price LP gives sharp bounds on longer swaps (1y into 5y, 1y into 10y, 6y into 5y). On a 15-quote book at a 5% strike, the Bermudan ranges sharply from `52.3252` to `70.1754 bp`, and all twelve mid, bid-ask, and coarse-grid endpoints are certified by exact rational trees and LP duals.

## Files

- `paper/Swaptions.tex` and `paper/Swaptions.pdf` contain the proofs, counterexamples, payment-delay residual identity, and Bermudan tables.
- `data/examples/` contains the synthetic JSON quote books (`ticket.json`, `forward.json`, `full.json`, `repaired.json`, `blocks.json`).
- `data/outputs/exact_trees.json` stores the 12 exact rational tree and LP dual certificates.
- `python/swaption_bounds/` implements the five-leg scanner, state-price LP, solver cross-checks, and standard-library rational verifier.
- `lean/Swaptions/` proves the common-numeraire identities, five-leg pathwise dominance, contingent bond liquidation, coupon settlement, payment-delay residual, same-expiry dominance, the three-point counterexample, and the Bermudan/midcurve outer bounds.

## How to run

```bash
cd python
python -m swaption_bounds.cli verify
python -m swaption_bounds.cli check-book ../data/examples/ticket.json
python -m swaption_bounds.cli compare-solvers
python -m unittest discover -s tests -v

cd ../lean
lake build
```
