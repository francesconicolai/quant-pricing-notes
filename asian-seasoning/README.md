# Seasoned Asian Options, Smile Translations, and Static Bounds

## What we show

When past fixings of an arithmetic Asian option are already known, removing them leaves an exact rescaled unseasoned Asian option $A_K = \alpha R_k$ with $\alpha = n/m$ and residual strike $k = (m K - P)/n$. Two QuantLib 1.44 engines break this identity, and we analyze how far the resulting error can go while escaping standard smile checks.

- **Reproducible QuantLib 1.44 strike-lookup error.** Both `TurnbullWakemanAsianEngine` and `ChoiAsianEngine` query the implied volatility surface at the contribution strike $q = \alpha k$ instead of the residual strike $k$. On a two-fixing call with one fixing already at `100` (50% vol at strike `50`, 20% at strike `100`), both engines return `9.870633` against the exact replication value `3.982784` (a `147.83%` overvaluation). With two remaining fixings, the Choi engine also reads correlation at $q$ and marginal variance at $K$, producing seven distinct prices (`200.48` to `256.92`) for the same residual DAX payoff (`204.61` after rebooking).
- **When the wrong smile still passes static validation.** We prove necessary and sufficient conditions for a horizontal smile translation $v(u - L)$ to stay arbitrage-free on its own. Every downward-sloping valid smile (such as $v(u) = 0.20 + 0.05/(1 + e^u)$) passes all single-expiry static checks under every right shift $L > 0$.
- **Sharp model-free error bounds.** At the ATM residual strike with $\alpha = 1/2$, the worst-case overcharge is `19.59%` of the residual forward. Across all strikes and mean-one nonnegative laws, both overcharge and undercharge are bounded by $D F \alpha(1 - \alpha) \le D F / 4$.
- **WTI average-price strip threshold.** On 157 inferred CME WTI October 2026 average-price settlements, a static portfolio extracts a strict credit if and only if per-option execution cost satisfies $h < 17.50(1 - D)$ (`$3.83` per pair at `3.94%` overnight SOFR, below a single `$10` tick).
- **Four related algebraic bounds.** We also record the omitted compounded-SOFR daily collar interaction $U + D - R - B = (U - B)(B - D)/B \ge 0$, convertible tree discounting below the promised-share floor, realized-volatility clock convexity, and a 5-currency (3-vs-2) FX cut inequality.

## Files

- `paper/AsianSeasoning.tex` and `paper/AsianSeasoning.pdf` contain the proofs, engine audit, WTI threshold, and supplementary bounds.
- `python/asian_seasoning/` reproduces the Turnbull-Wakeman and Choi discrepancies, smooth smile checks, sharp ATM overcharge bound, WTI threshold, and SOFR collar identity.
- `lean/AsianSeasoning/` proves exact rebooking, the arbitrary-length pathwise vanilla upper hedge, the one-node pointwise bound, the uniform $\alpha(1-\alpha) \le 1/4$ cap, both directions of the WTI threshold, the SOFR collar identity, and the 5-currency FX cut inequality.

## How to run

```bash
cd python
python -m asian_seasoning.cli check
python -m unittest discover -s tests -v

cd ../lean
lake build
```
