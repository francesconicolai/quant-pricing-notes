# QuantLib 1.44 Mathematical and Numerical Audit

## What we show

An audit of QuantLib 1.44 (2,658 C++ files, 585,476 lines) finds 25 concrete mathematical and numerical issues, including 14 high-priority bugs where admissible inputs silently return wrong prices, Greeks, quantiles, or probabilities while all 1,570 upstream QuantLib tests pass.

| Component | Defect | QuantLib 1.44 | Reference |
| --- | --- | ---: | ---: |
| CIR bond option (R1) | Negative put price at $K = 0.80$, $t = 1/365$ | `-0.16092` | `≈ 0` |
| Bachelier calculator (O1) | OTM put priced as ITM call ($F = 110, K = 100, s = 1$) | `9.50000` | `≈ 0` |
| Black volga (O3) | Four-year volatility sensitivity ($\partial\text{vega}/\partial\sigma$) | `3.17653` | `6.35306` |
| G2 process (R6) | Instantaneous covariance ($\sigma = 1\%, \eta = 3\%, \rho = 0.5$) | `0.00005` | `0.00015` |
| Student-$t$ density (M1) | Density at $x = 0$, $\nu = 400$ | `NaN` | `0.39869` |
| Poisson quantile (M2) | Median at mean $\lambda = 200$ | `134` | `200` |
| Clayton copula (C1) | Value at $\theta = -0.5$, $(0.01, 0.01)$ | `0.64000` | `0` |

Additional findings cover CIR Feller constraint staleness (R3), CIR diffusion and conditional variance mismatches (R4), CIR trinomial tree bias (R5), Bachelier nonvanilla payoffs and undiscounted vanna (O2, O4), zero-volatility Black put delta (O5), nonvanilla Black vanna/volga (O9), and boundary/overflow failures in Frank, Plackett, and Marshall-Olkin copulas (C2-C5).

## Files

- `paper/QuantLibAudit.tex` and `paper/QuantLibAudit.pdf` document all 25 findings (R1-R8, O1-O9, M1-M3, C1-C5) and why the upstream test suite missed them.
- `data/` holds the audit evidence tables (`findings.csv`, `checks.csv`, `experiment.csv`, `native.csv`, `copulas.csv`, `examples.csv`, `grid.csv`, `leads.csv`) and `native.cpp`.
- `python/quantlib_audit/` provides independent closed-form and numerically stable reference implementations and unit tests for the headline bugs.
- `lean/QuantLibAudit/` proves the core algebraic and no-arbitrage invariants violated by QuantLib 1.44 (bond-option parity lower bound, Feller condition, G2 covariance matrix, zero-vol OTM put value, and Fréchet-Hoeffding copula bounds).

## How to run

```bash
cd python
python -m quantlib_audit.cli check
python -m unittest discover -s tests -v

cd ../lean
lake build
```
