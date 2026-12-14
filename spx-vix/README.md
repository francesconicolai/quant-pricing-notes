# SPX and VIX pricing and hedging

Suppose a desk is short SPX puts and VIX calls. Some strikes are missing, the neighboring options trade in small size, and a client wants a VIX call that pays only when SPX falls. Which quotes can the desk infer, how much can the trigger be worth, and which hedges can it actually get out of?

This project tackles those three decisions separately. **The strongest result is better reconstruction of missing quotes.** Hedge costs matter at least as much as the volatility model. A smile hedge given our execution rules is often competitive.

[Python guide](python/README.md) · [Performance and data](data/README.md) · [Exact example in Lean](lean/SpxVix.lean)

## Run locally

From this directory with Python 3.11 or later, the following works without a market data account. The examples and tests run offline after installation.

```bash
cd python
python -m pip install ".[test]"
spx-vix verify
spx-vix demo --policy protected --market-bounds both --explain
spx-vix evidence ../data --sample single_2025 single_exchange complete_earlier_base complete_offset_base
python -m pytest -q
```

The demo uses a generated market. The `evidence` command checks the published aggregate tables and recomputes comparisons from actual observations. The source quotes and fitted weights are excluded. With one close, [fit on other expiries](python/README.md#work-from-a-single-close). With a history, [fit on earlier dates](python/README.md#learn-from-earlier-prices). Omitting both options gives rounded and projected IV.

## What the comparisons show

Lower error is better. For quotes the unit is an index point. For hedging the unit is a dollar of root mean square (RMS) error on one existing book after modeled costs. Each comparison uses the same contracts and dates on both sides.

| Test | Observations | Simple benchmark | Engine | Error reduction |
| --- | ---: | ---: | ---: | ---: |
| SPX missing strike, Jan–Aug 2025 | 63,088 over 165 days | 0.02911 | 0.02325 | 20.1% |
| VIX missing strike, same dates | 7,987 over 165 days | 0.00423 | 0.00357 | 15.7% |
| SPX, three separate exchange closes | 1,291 | 0.39827 | 0.31766 | 20.2% |
| VIX, same three closes | 155 | 0.00343 | 0.00316 | 7.9% |
| Protected hedge, 2013–19 transfer | 174 starts | $8,547 | $7,265 | 15.0% |
| Protected hedge, 2020–25 shifted starts | 141 starts | $6,925 | $6,491 | 6.3% |
| Simultaneous orders, 20/100 book, 2020–25 | 142 starts | $10,106 | $9,035 | 10.6% |

**How hard is the benchmark?** Price against a straight line in implied volatility on log strike. Rounding that line to the inferred midpoint grid and fitting a convex smile shrinks the 2025 advantage to 11.9% on SPX and 10.5% on VIX. On three exchange closes the corresponding improvements shrink to 3.6% and 2.5%. The VIX gain over the simple line there is about three cents per contract. A lower marking error need not cover a spread.

**[Tight quotes with ten-lot turnover](data/README.md#what-survives-a-turnover-screen)** leave 6,467 strikes on 155 of the same dates. Error falls 17.6% and 15.6% versus linear IV, or 10.5% and 11.4% versus rounded IV. The screen checks recorded daily volume. Displayed depth at the close remains unknown.

On [identical strikes and expiries](data/README.md#all-methods-on-identical-strikes), the historical estimate also beat a rounded, convex local cubic by 5.5% on SPX and 10.9% on VIX over 165 dates. On five exchange dates the gains shrank to 0.7% and 5.4%.

The [one-close version](data/README.md#how-far-can-one-chain-take-us) learns only from other expiries in the same chain. On the 165 historical dates it gained 16.9% and 6.8% over linear IV. On five exchange dates SPX improved by 21.4% and VIX got 1.1% worse.

For hedges, the simple smile uses forward delta, time decay and volatility changes at the money and in the wing. The comparison charges it the same spreads, impact and fees as the engine. **[The 2013–19 win comes from execution costs](data/README.md#does-the-hedge-track-better-before-costs).** With the same trades and no charges, simple smile tracks more closely ($1,623 vs $2,819). Give it the same cost-aware sizing, allowance for partial fills and terminal stress, and its 2013–19 error is **$7,138**, better than the engine. The shifted-start improvement over simple smile is statistically inconclusive. With simultaneous orders the 20/100 book beats simple smile by 10.6% [5.2, 15.3] but matched smile scores $9,000. Allow a second futures trade and simple smile wins by 5.0%. A one-close execution delay can overwhelm the difference. [See the failures, intervals and stronger controls](data/README.md).

**[December 14, 2026, held separately](data/README.md#separate-december-14-2026-check).** We saved the rules during the session, before the close. The historical model cut pricing error by 8.5% on SPX and 10.6% on VIX against linear IV. Against rounded IV it improved SPX by 3.0% and effectively tied on VIX. The large book hit identical hedge limits under every rule. On the smaller protected book, RMS error across 25 strike combinations fell 35.3% against simple smile and 10.1% against equally protected smile. Those combinations share one market move.

## Three decisions

### Fill the missing strike

Hide both the put and the call before inferring the forward or building features. Start with interpolated implied volatility (IV). Learn how far the premium typically misses in local half-spreads, using only earlier dates. Inputs include smile slope, curvature, quoted widths, parity and the local tick grid. Fit nonnegative probabilities and check the joint conditions. The engine also reports the feasible range for a single missing strike and any widening needed to reconcile the visible quotes.

[Masking and features](python/spx_vix/quotes.py) · [Single-close fit](python/spx_vix/peers.py) · [Training](python/spx_vix/learning.py) · [Price checks](python/spx_vix/quote_range.py) · [Calibration](python/spx_vix/engine.py)

### Quote a joint payoff

Let $X$ be SPX at the VIX expiry divided by its forward, $Y$ the same ratio at the linked SPX expiry 30 days later, and $V$ the earlier VIX in points. At every occupied early state the joint law obeys

$$
\mathbb{E}[Y\mid X,V]=X,\qquad
\mathbb{E}[\log(X/Y)\mid X,V]=\frac{30}{2\cdot365}(V/100)^2.
$$

The first condition enforces the martingale. The second ties the 30-day log contract to volatility. The implementation follows the [joint calibration framework](https://cermics.gitlab.enpc.fr/guyon/documents/JulienGuyon_TheJointSPXVIXSmileCalibrationPuzzleSolved_Slides_BFS_OneWorldMathFinanceSeminar_16july2020.pdf#page=38) and uses the 30-day horizon in the [Cboe VIX methodology](https://cdn.cboe.com/api/global/us_indices/governance/VIX_Methodology.pdf). It approximates the index with a finite distribution and interpolates the early SPX slice where necessary. Discrete settlement rules, tails and clocks matter.

**Three vanilla smiles still leave real price risk.** In `spx-vix verify` two models give exactly the same price to every vanilla claim on each of $X$, $V$ and $Y$. Consider a 21-strike VIX call payable only when $X<1$. Its ordinary call value is 1.05695 points. Its triggered value can be zero or the entire 1.05695. Both endpoints are feasible.

In this example $X$ takes $40/41$ and $42/41$ with equal probability. Every ratio between the early and later index nodes is a power of $21/20$. Dividing log moments by $\log(21/20)$ reduces the conditional checks to rational arithmetic. Run `lake build` in [lean/](lean/) to check the algebra. [Python](python/spx_vix/certificate.py) constructs both probability laws and checks the numerical bounds against those exact endpoints.

For a signed book, compare the [range for fixed fitted smiles](python/spx_vix/dependence.py) with the [range across bid and ask bands](python/spx_vix/market_bounds.py). Each end of the range values **all legs together** under one model. The output shows how every leg contributes to that total. The latter uses a linear program with [conditional distributions on at most three nodes](python/spx_vix/conditionals.py) and checks each endpoint against a dual bound. Bounds apply to the selected support and stated assumptions. Run `--refine` to assess support sensitivity. A reference fit outside the bands is flagged. Use `--explain` to see which individual bids and offers determine each limit.

To [reconcile two closes](python/README.md#explain-a-change-in-mark), keep the portfolio fixed and split the change into vanilla price, trigger probability and dependence. The engine also checks whether both a gain and a loss are possible under separate calibrations at the two closes.

The joint fit preserves the two quoted marginal distributions when feasible. It cannot take credit for vanilla improvements already present in the separate fits. Dependence matters for the trigger, a portfolio of triggered claims, and [joint stress P&L](python/spx_vix/portfolio.py). For comparison with a standard parametric model, [the 32-month-end Heston benchmark](data/README.md#parametric-benchmark-five-parameter-heston) shows five-parameter Heston missing held-out quotes by 2.77 SPX points and 0.118 VIX points versus 0.023 and 0.0054 for the refined joint fit.

### Choose and unwind the hedge

Estimate risk from completed paired market moves. Reprice the exact client and hedge options on each move. The protected policy averages this risk with the variance of a static hedge held through expiry in each market separately. It then trades off exposure against entry, rebalancing and exit costs. The risk-neutral joint distribution used for pricing does not forecast these returns.

The simulator starts with an existing short position of 30 SPX puts and 120 VIX calls. Hedge instruments are contracts other than those two client legs, plus ES and VX futures. Requests use preceding volumes. Realized daily volume limits simulated fills. The ledger carries unsold inventory, funding and residual reserves. The general portfolio command prices and stresses signed books. Hedge performance is measured only for the specified vanilla books.

If the desk must submit all orders together, `--policy committed` penalizes dependence on any one option order and assumes no further futures trade at exit. Where a second trade is feasible, [recalculate the futures hedge](python/README.md#revise-a-hedge-after-partial-fills) using a signed execution report or a hypothetical percentage. The command shows how much exposure is left before and after the proposed orders.

[Completed shocks](python/spx_vix/history.py) · [Order sizing](python/spx_vix/execution.py) · [Protection](python/spx_vix/protection.py) · [Cash ledger](python/spx_vix/ledger.py) · [Batch replay](python/spx_vix/backtest.py)

This is an educational model and shadow simulator. It sends no orders. The [repository disclaimer](../README.md) applies.
