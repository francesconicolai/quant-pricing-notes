# Using the SPX and VIX engine

Run these commands from this directory with Python 3.11 or newer. The examples write to `local/`, which Git ignores. Use a fresh output path each time. The package has no order connection. Only `capture` makes network requests.

```bash
python -m pip install ".[test]"
python -m pytest -q
spx-vix verify
spx-vix demo --policy protected --bounds --market-bounds both
spx-vix example local/example
```

The core install `python -m pip install .` supports pricing, simulation and the published error tables. Use `".[learn]"` for training. The test extra includes the learner. The console commands also work as `python -m spx_vix.cli`. Append `--json` to any command for the full result.

## Put a price on a missing strike

```bash
spx-vix quote local/example/options.csv --date 2025-01-27 --spx 4800 --vix 23 --trigger 0.95 --strike 23 --market-bounds both
```

These are three different requests within the same calibration.

* `--spx 4800` masks both sides of SPX strike 4,800 at the later monthly expiry. `--vix 23` does the same at the earlier VIX expiry. Each flag accepts several strikes. A target must lie between visible strikes. The output includes OTM premium, both rights, implied volatility, forward Greeks, individual feasible prices and any available hidden quote. The hidden quote is for evaluation.
* `--trigger 0.95 --strike 23` specifies a separate **hybrid** paying the positive part of VIX minus 23 if SPX is strictly below 95% of its early forward. The price is in VIX points. `--bounds` fixes the fitted distributions. `--market-bounds listed` frees the distributions while requiring agreement with reliable listed quote bands. `proxy` also constrains the interpolated early SPX slice. `both` runs the two tests separately. Add `--refine` to supplement the market-bound support with the constrained strikes, interior payoff kinks and nodes at and one basis point either side of each interior SPX trigger. This leaves the reference and fixed-smile fits unchanged.
* `--expiry YYYY-MM-DD` selects the monthly VIX expiry. The pricing default is the eligible Wednesday nearest 30 days, 7 to 105 days ahead. The SPX expiry must be exactly 30 days later. Estimating early SPX requires usable smiles on both sides, no more than 36 days apart. Weeklies can supply that bracket. Holiday exceptions and VIX weeklies are outside this product.

For the hybrid, `widening_low` and `widening_high` bracket the minimum feasible widening. A value of one adds one local half-spread on each side with a 0.005-point floor. If a relaxation was necessary, `widening_used` adds another 0.0001 half-spreads for numerical stability. `reference_widening` measures what the chosen fit itself needs. A nonzero minimum is a diagnostic conditional on the support, clocks, forward and input filters. Check those assumptions before treating a conflict as economically meaningful.

Use `--explain` with `--market-bounds` to see which five quote sides move each supporting bound most. The full `--json` output gives all nonzero terms in `quote_effects`. The `coefficient` is the change per point of that bid or offer. The `tighter_half` column moves one bid up or one offer down by the floored half-spread. Positive values raise the lower bound. Negative values reduce the upper bound. Widening effects use half-spreads, book effects use dollars and single-trigger effects use points.

The calculation holds support, forward, discount, payoff and width fixed. Add `constant` to the sum of `amount` across all terms to reconstruct the supporting inequality. `constant` includes the numerical correction. After a quote changes another inequality may bind, so re-solve for the actual new range. Coefficients need not be unique. In particular, a weight on an interpolated early SPX quote cannot be traded directly.

## Revalue a book

```bash
spx-vix book local/example/options.csv local/example/positions.csv --date 2025-01-27 --equity 0.05 --vol 1 --bounds --market-bounds both --explain
```

All positions share one monthly pair. The book uses the visible markets, with no training or masking. Each leg has a signed integer quantity and a $100 multiplier. Positive means long. A negative present value is a liability.

```csv
product,quantity,strike,barrier
SPX_PUT,-3,4800,
VIX_CALL,12,23,
VIX_CALL_BELOW,-8,23,4650
```

`SPX_CALL` and `SPX_PUT` pay at the later expiry. `VIX_CALL` and `VIX_PUT` pay at the VIX expiry. `VIX_CALL_BELOW` and `VIX_CALL_AT_OR_ABOVE` are hypothetical VIX calls with an **absolute SPX barrier** observed at the VIX expiry. The trigger stays fixed under shocks. The optimization nets all signed legs in one distribution, so complementary exposures can cancel.

Use `--bounds` to measure dependence risk in dollars. Every fitted marginal is held fixed. The output `fixed_marginals` includes the reference, the lowest and highest values, a feasible distribution's value near each end, and leg contributions at those same two distributions. The `free_low` and `free_high` checks retain early SPX and VIX prices but drop the conditional restrictions on how the later SPX is linked. The signed book range must fit inside that wider interval. Vanilla inventory can shift the range but cannot reduce its width. Use `--market-bounds` to let the marginals move within quote bands. See the [fixed-smile solver](spx_vix/dependence.py) and [tests against unrestricted state enumeration](tests/test_dependence.py).

The stress report moves spot and both SPX forwards proportionally. A VIX shock in **points** reweights VIX states exponentially within each early SPX row until the target forward is reached. It preserves the early SPX marginal and every conditional terminal kernel. This changes the late SPX distribution. The interaction is the simultaneous P&L less the two single-factor P&Ls. Unattainable stresses get an explicit failure reason. These are instantaneous sensitivity scenarios with fixed discounting. They contain no probability forecast, execution charge or passage of time.

## Explain a change in mark

```bash
spx-vix book local/example/options.csv local/example/positions.csv --since 2025-01-27 --date 2025-01-28 --bounds --market-bounds listed
```

Use `--earlier-options PATH` if the first close is in a separate file. Use the same New York observation time for both dates. The program chooses the expiry pair at the first date or uses `--expiry`. The second valuation must have the same contracts. It cannot roll to a new pair.

For a triggered call let $p$ be the risk-neutral probability of the event, $c$ the discounted vanilla call value and $d$ the discounted covariance of the event indicator and call payoff. Its value is $pc+d$. The [change in mark](spx_vix/change.py) has three additive parts per contract.

| Column | Amount |
| --- | --- |
| `vanilla` | Average event probability times the change in vanilla value. Plain options contribute their full change here. |
| `probability` | Average vanilla value times the change in event probability. |
| `dependence` | Change in the discounted covariance. |

This is an exact accounting identity for the two fitted models. The dependence term can move with either smile. It does not measure a pure correlation shock. The example book gains $4,066.69 in value, of which $4,050.42 comes from vanilla prices, $2.01 from trigger probabilities and $14.27 from the covariance. The components are rounded separately. These are changes in mark before hedge trades and financing.

With `--bounds`, the lowest change is bounded below by the second low less the first high. The upper limit reverses the endpoints. With `--market-bounds` the same calculation allows feasible changes in the smiles. `both signs` requires **attainable** positive and negative differences, using the two dates' separate witness models. The endpoints may come from different models. The calculation does not claim a common stochastic path between closes. Check `reference_feasible`, both widening amounts and support sensitivity before using either interval.

## Work from a single close

Use this route when the only data available are today's chains. The `learn` extra is required. The generated file `one_day.csv` contains extra monthly expiries.

```bash
spx-vix quote local/example/one_day.csv --date 2025-01-27 --spx 4800 --vix 23 --peers --bounds
spx-vix score local/example/one_day.csv --first 2025-01-27 --peers --run 3 --output local/peer_errors.csv
```

`--peers` removes both priced expiries from the training set in **both** markets. It uses up to four other standard expiries per asset, 7–135 days away and closest in calendar time to the target. Each requested market needs two other usable expiries with at least 24 training observations in total. This option and `--models` are mutually exclusive. Use `--run 3` for three missing adjacent strikes. The two commands default to single missing strikes.

On those other smiles the program temporarily hides strikes in five groups and measures the errors of local rules. It fits a nonnegative blend for SPX. Any unused weight stays on linear IV. VIX usually offers fewer strikes, so it takes the median of five estimates of curvature. A small tree model learns the remaining error in local half-spreads for each market. The final price uses the inferred midpoint grid and joint calibration. `quote --json` includes the chosen expiries, training counts and blend weights under `pricing.solver.other_expiries`.

[Estimator](spx_vix/peers.py) · [Tests for hidden-quote leakage](tests/test_peers.py)

## Learn from earlier prices

```bash
spx-vix train local/example/options.csv local/fit --through 2025-01-17 --iterations 64
spx-vix quote local/example/options.csv --models local/fit --date 2025-01-27 --spx 4800 --vix 23
spx-vix score local/example/options.csv --models local/fit --first 2025-01-27 --last 2025-01-27 --output local/errors.csv
spx-vix walk local/example/options.csv --first 2025-01-27 --last 2025-01-27 --run 3 --iterations 32
```

The short tree counts above are for smoke tests. Omit `--iterations` for the study settings. Use `train --blocks` with `score --run 3` for holes of three neighboring strikes. A plain `quote` without `--peers` or saved weights uses IV interpolation, inferred midpoint rounding and convex projection. It does not reproduce the learned correction. Only load trusted model directories.

`walk` accepts several nonoverlapping quote files or one multiday panel. It fits from every strictly earlier available date for each test date. A five-fold reconstruction hides both rights by listed strike rank, then computes parity, features, the early smile and the joint law. Selection for scoring uses the hidden data only after the targets have been specified. Endpoints outside visible support are counted separately. A forward-in-time training split still evaluates **current missing premiums**.

## Check liquidity after pricing

```bash
spx-vix score local/example/options.csv --first 2025-01-27 --last 2025-01-27 --liquid-lots 10
```

The optional `--liquid-lots` check restricts the scored sample to strikes with narrow spreads and sufficient historical and current turnover. It runs after the five masked fits. It requires ten prior sessions in the input, including dates before `--first`. Use one to 25 lots. See the [exact filters and retained coverage](../data/README.md#what-survives-a-turnover-screen). If no date qualifies the command reports why. Files with no reported option volume cannot pass this check.

## Replay a hedge

```bash
spx-vix hedge local/example/options.csv local/example/futures.csv --date 2025-01-27 --spx 4800 --vix 23 --minimum 8 --policy protected
spx-vix replay local/example/options.csv local/example/futures.csv --date 2025-01-27 --spx 4800 --vix 23 --minimum 8 --policy protected --orders local/orders.csv
spx-vix batch local/example/options.csv local/example/deliveries.csv --first 2025-01-27 --warmup 10 --minimum 8 --stress --policy protected --controls --directory local/batch
```

These commands cover an existing SPX put and a VIX call. Use signed `--puts` and `--calls`, default −30 and −120. They use the two specific client contracts throughout. Neither contract can trade as a hedge. Positions from the general `book` command are valued and stressed separately. The replay does not simulate execution of exotic contracts.

* `hedge` stops at the decision date. It proposes initial orders and reports expected lots, estimated cost, historical full-repricing RMS and 97.5% expected shortfall assuming the requested portfolio fills. These are forecasts. It sends no orders.
* `replay` starts flat in hedges, marks the existing client book at midpoint, holds for five sessions by default and attempts exit on up to five observations. A truncated file can shorten the exit. The JSON includes orders, cash, remaining lots and reserves. Use `--delay 1` to postpone hedge requests by one close. `--clip 10` lowers the absolute limits. `--participation 0.5 --cost 2` stresses turnover and charges. `--futures-only` excludes option hedges.
* `batch` selects the OTM options nearest 30 absolute delta in a monthly pair nearest 45 days, between 21 and 90 days. It selects the nearest ES with at least 21 days left. It starts a new book every tenth observation, requires the full exit window, and records scheduled failures. Use the default 252-session warm-up and 60 completed shocks for the historical protocol. The small example relaxes both because it has only a few weeks of observations. `--stress` adds thin markets, smaller clips and a one-close delay.

| Policy | How exposure enters the decision |
| --- | --- |
| `base` | Historical scenarios and an allowance for incomplete fills. Request all hedges together. |
| `protected` | Blend the historical risk matrix equally with a static terminal hedge variance. After an option shortfall, resize futures once. Hedge unsold options during liquidation. |
| `impact` | Protected policy with a low-cost alternative strike in each group, a smoothed exit spread and square-root impact for each integer order. |
| `diversified` | Start from `impact`. Penalize reliance on a single strike and assume no futures help when sizing exit risk. A follow-up futures order is still permitted when the market allows it. |
| `committed` | The same sizing as `diversified`. Submit one basket at a time with no adjustment after option fills, including on exit. |
| `simultaneous` | Keep the terminal variance. Submit the original orders without reacting to fills. |
| `reactive` | React to partial fills and unsold contracts without adding the terminal variance. |

Full repricing and the matched smile share the terminal overlay where enabled. Simple smile gets the same instruments, actual fees, caps and opportunity to update futures after a shortfall. It ignores charges in its initial sizing. Delta uses only ES and VX. The one-close delay disables contingent futures. The historical comparison and cost assumptions are in [the data guide](../data/README.md).

Use `batch --policy protected --controls` for all six rules in the main evidence. For the order-size comparison use `batch --policy impact --controls`. Both run the same six strategies within each menu. The `--controls` flag adds `Cost smile` and `Historical`, which remove the terminal component from matched smile and Full respectively and retain the same execution logic. With `--stress` this also tests simultaneous orders without contingent trades and a second tick of slippage on contingent futures. One failed rule leaves the entire comparison for that date and case out of the scores. The coverage record still reports the failure.

To test a desk that has to commit all orders before observing fills, run the next example. Replace the generated data, drop `--warmup 10 --minimum 8` and use the desired first date to run the historical specification on your own feed.

```bash
spx-vix batch local/example/options.csv local/example/deliveries.csv --first 2025-01-27 --warmup 10 --minimum 8 --puts -20 --calls -100 --delta 0.25 --policy committed --controls --directory local/committed --cost-scale 0 0.5 1 2
```

In `batch --policy diversified --controls --stress` the `simultaneous` row is the base case for `committed`. For each hedge option the additional penalty uses its daily second moment in dollars times the sum of squared order lots and squared inventory lots. Multiply by $2/(n+1)$ for $n$ preceding turnover observations and divide by remaining sessions. The weight is a stress assumption chosen on development dates. There is no extra fee in the realized ledger. Neither strategy assumes future help in sizing that penalty.

## Revise a hedge after partial fills

Only the `protected`, `impact`, `diversified` and `reactive` policies allow a contingent futures request. Use a new folder to keep the original decision and its blank option confirmation form.

```bash
spx-vix hedge local/example/options.csv local/example/futures.csv --date 2025-01-27 --spx 4800 --vix 23 --minimum 8 --policy protected --stage local/plan
spx-vix after-fills local/example/options.csv local/example/futures.csv local/plan --fraction 0.4 --orders local/revised.csv
```

This generated example fills 40% of each option request rounded toward zero. It estimates charges at prior capacity. The initial futures estimates are provisional. With a shortfall, the engine proposes a single revised ES and VX trade. A complete option fill keeps the original futures request. The three one-step risk estimates cover the carried portfolio, the portfolio after the option executions, and the portfolio if the proposed futures also execute. No futures fill is assumed in the current holdings.

To use real execution reports, copy `local/plan/option_requests.csv` and complete every row. Preserve `decision,date,name,previous,requested` and supply signed whole `filled` lots, average `price` in points and total nonnegative dollar `fee` for the series. A zero fill requires zero fee and a zero or blank price. Give the copy to `after-fills` with `--fills path/to/report.csv` in place of `--fraction 0.4`. Actual charges use the signed difference from midpoint times 100 plus reported fees. The hypothetical spread and impact are never added to a reported execution.

Use `hedge --positions path/to/holdings.csv --paid 420` to carry prior signed hedge lots and $420 of accrued charges into sizing. A holdings file has `name,lots` rows. Use the exact names in a previous decision, same option and futures delivery dates and only confirmed quantities. If a reduction has not filled, check the gross limit before adding another position. An impossible post-fill inventory stops the calculation. The risk forecasts include new trading charges and exclude historical charges already paid.

The local receipt checks the proposal, market data, earlier turnover and positions when read back. Preserve the same installed code and market inputs for a decision. The receipt does not authenticate the sender. These commands have no broker connection.

## Recalculate the published results

```bash
spx-vix evidence ../data --sample single_2025 single_exchange complete_earlier_base complete_offset_base
spx-vix evidence ../data --sample peers_single_2025 diversified_modern_simultaneous --influence
spx-vix evidence ../data --sample complete_earlier_base --cost-scale 0 0.5 1 2
spx-vix evidence ../data --sample history_single_2025 history_blocks_2025
```

Omit `--sample` for all tests. Before selecting any rows this command checks the schedules, duplicate keys, paired errors, RMS amounts, fee totals and fill counts. Use `--influence` for the shares of total error and the range of gains after removing each date once. Premium reports show how often the estimate falls inside the spread and the average distance outside it. Add `--json` to include execution and coverage details. The offline check reproduces the statistics from aggregate error series. It cannot recover the private tapes required to reconstruct individual trades.

The `batch` and `evidence` commands accept `--cost-scale`. Multiply each book's total charges by the requested numbers, retaining the original inventory and fills. Zero gives gross tracking and one recovers net tracking. Each nonnegative multiplier that makes the full and comparison RMS errors equal is reported separately. Two intersections are possible. Check signed losses as well, because a fee can offset a positive residual. The supplied tables include cost moments for groups with at least ten starts. Your own batch can be checked at any size.

## Supply market data

One manual capture reads the current [Cboe exchange marking file](https://www.cboe.com/markets/us/options/market-statistics/product-data/proprietary-index-marking-prices) and a [Treasury curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?field_tdr_date_value=2026&type=daily_treasury_yield_curve). Replace `YYYY-MM-DD` with the actual posted session. These files roll over. A date selects the expected clock, it cannot retrieve a past file by date.

```bash
spx-vix capture local/close --date YYYY-MM-DD --kind regular
spx-vix check-capture local/close
spx-vix convert mark.csv treasury.csv local/options.csv --date YYYY-MM-DD
```

Use `--kind late` for 16:15 New York or `--kind month` for the posted 16:00 month end. For a local late file use `convert --late`. The converter reads the last disseminated bid and offer, ignores indicative values and placeholder sizes, verifies identifiers and clock, and uses a prior short yield curve. A local rates file should include the preceding year at the start of January. The receipt checks local integrity. Save separate captures before testing with `walk`. These files have **no option turnover**, so both volume fields are zero. They support quote testing. A simulation on them cannot demonstrate option fills.

For other feeds, supply paired CSV rows. The generated example has the exact headers and valid dates.

| File | Required columns |
| --- | --- |
| `options.csv` | `date,ticker,exdate,k,spot,rate,Cbid,Cask,Pbid,Pask,Cvolume,Pvolume`. Optional `minute` is 960 or 975 in New York. |
| `futures.csv` | `date,es_expiry,vx_expiry,es,vx,es_volume,vx_volume` for the chosen deliveries. |
| `deliveries.csv` | `date,asset,expiry,px,volume` for every eligible ES and VX delivery. |

Use dates in YYYY-MM-DD, decimal continuously compounded rates by expiry, index-point premiums, actual SPX spot and nonnegative lots. Supply `SPX` for standard AM, `SPXW` for PM and `VIX` for standard AM. Map old Saturday SPX labels to the actual Friday and match VX to the VIX settlement date. Exclude nonstandard multipliers. Keep both rights and one row per strike, expiry, ticker and session. Risk requires regular closes only and synchronized outright futures. Missing series, crossed quotes or a roll in an open book need review. Use your feed's actual trading calendar. A short gap cannot distinguish a missing observation from an exchange holiday.
