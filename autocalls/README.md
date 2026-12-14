# Autocalls from Finitely Many Option Quotes

## What we show

Given bid and ask quotes for finitely many European calls across maturities on one nonnegative asset, we find the sharpest model-free price bounds for a path-dependent autocallable note without assuming a parametric volatility model.

- **Exact common support ($K + J + 2$ levels).** With $K$ distinct positive knots (strikes, barriers, and payoff kinks) and $J$ distinct jumped sides ($0 \le J \le 2K$), every attainable combination of quote prices and expected cash flows can be reproduced on at most $K + J + 2$ spot levels shared across all dates and states. For the 17-knot quarterly autocall with 3 barriers, 22 common spot levels suffice.
- **One autocallable price can force all $K + J + 2$ levels.** In the worst case, European calls plus a single observed autocallable price force the full $K + J + 2$ support size because one note price caps the probability of ever hitting any barrier across all dates. We verify an explicit two-strike, six-level example ($V = 49/160$, support `{0, 37/38, 1, 3/2, 2, 4}`) and 420 general $(K, J)$ constructions for $K = 1, \dots, 20$.
- **Closure, attainment, and quote-spread fragility.** Iteratively enforcing forced linear implications gives the exact closure of attainable prices and tests whether endpoints are attained. The raw LP equals both the cheapest pathwise superhedge cost and the zero-spread limit of calibrated bounds, explaining why flat calendar spreads can shift a digital bound discontinuously from `0.90` to `0`.
- **Greedy local-shadow recursion fails.** A three-date counterexample shows that assigning the least-dispersed (local shadow) distribution to surviving paths at date 2 loses `5/6` per `100` against the true optimum when the date-3 marginal widens (`55/3` vs `35/2`).
- **Exact rational lower hedge.** On a three-year quarterly autocall with 20% synthetic Black-Scholes quotes, 5-point strike spacing, and 1 bp half-spread, a 1.4% quarterly coupon is provably worth at least `112978699169/1125000000` (`100.42551` per `100`), checked across 1,080 exact rational cash-flow inequalities in both Python and Lean 4.

## Files

- `paper/Autocalls.tex` and `paper/Autocalls.pdf` contain the proofs and numerical tables.
- `data/static.csv` and `data/dynamic.csv` store the exact rational 26-call static book and dynamic trading policy.
- `python/autocalls_bounds/` implements the LP solver, face reduction, dual hedge, rational certificate verifier, and single-autocall lower-bound verifier.
- `lean/Autocalls/` proves the $K + J + 2$ support lemmas, face-reduction witness mixing, pathwise superhedging soundness, the local-shadow counterexample, the six-level single-autocall bound, and compiles a standalone Lean 4 rational certificate checker (`verify-cert`).

## How to run

```bash
cd python
python -m autocalls_bounds.cli verify
python -m autocalls_bounds.cli single-autocall
python -m autocalls_bounds.cli benchmark
python -m unittest discover -s tests -v

cd ../lean
lake build
lake exe verify-cert ../data/static.csv ../data/dynamic.csv
```
