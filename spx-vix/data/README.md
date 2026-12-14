# What the error tables measure

We ask two separate questions. Can we reconstruct a premium that we deliberately hid? Can we reduce the after-cost change in value of an existing book? Neither test measures returns on capital.

From [python/](../python/README.md), run the comparison directly.

```bash
spx-vix evidence ../data --sample single_2025 blocks_2025 single_exchange
spx-vix evidence ../data --sample peers_single_2025 peers_blocks_exchange
spx-vix evidence ../data --sample history_single_2025 history_blocks_2025 history_single_exchange
spx-vix evidence ../data --sample single_clip10_2025 single_clip25_2025
spx-vix evidence ../data --sample diversified_modern_simultaneous diversified_modern_base --influence
spx-vix evidence ../data --sample complete_earlier_base complete_earlier_thin complete_earlier_late
spx-vix evidence ../data --sample complete_offset_base complete_offset_simultaneous
spx-vix evidence ../data --sample complete_earlier_base diversified_modern_simultaneous --cost-scale 0 0.5 1 2
spx-vix evidence ../data --sample impact_earlier_shift_base reference_earlier_shift_base impact_offset_thin
```

Omit `--sample` to see every comparison. Use `--json` to include costs and coverage. Each table has a distinct purpose.

| File | Row | Units |
| --- | --- | --- |
| [pricing_errors.csv](pricing_errors.csv) | Sample, date and market | Mean absolute premium errors in points over the same `count` hidden strikes |
| [hedge_errors.csv](hedge_errors.csv) | Sample and book start | Absolute net tracking error in dollars by hedge rule |
| [execution_summary.csv](execution_summary.csv) | Sample and rule | RMS error, largest loss, average cost components, totals for lots and missing fills |
| [coverage.csv](coverage.csv) | Batch schedule and execution case | Scheduled, complete, unavailable and failed starts |

Empty cells indicate a comparison or field that was not collected. The [audit](../python/spx_vix/evidence.py) checks keys, pairing, RMS, costs, lots and scheduled counts before displaying any subset. It cannot validate raw source quotes or fills from these summaries. Signed outcomes were retained privately to compute loss statistics. The published absolute errors are enough to recompute every RMS ratio. The `tail` column is mean loss in the worst 2.5% of books rounded up, provided at least 40 books are available.

## Missing premiums

Use five folds by strike within each date and expiry. Hide both rights, recompute parity and the observable features, then price the out-of-the-money right. A scored strike must be bracketed, have an eligible quote and have spread at most half its midpoint. This is an interpolation test. Extrapolation, tomorrow's price and the cost of trading the client option are separate questions.

`linear_iv` interpolates implied volatility on log strike and converts it to a premium. `limited_iv` clips that premium to the single-strike bounds from the other quoted contracts. `rounded_iv` rounds the plain estimate to the inferred midpoint grid and projects to a convex smile. `model` additionally learns errors in local half-spreads on earlier observations and reports the final joint mark. The block estimator uses neighboring runs and local curvature. Comparing to `rounded_iv` removes the benefit of simple rounding and convex repair. The additional controls include shape-preserving cubic interpolation (`pchip_iv`) and a local quadratic in IV (`quadratic_iv`).

| Sample | Dates | Hidden SPX / VIX | MAE reduction vs linear IV, SPX / VIX | vs rounded IV |
| --- | ---: | ---: | ---: | ---: |
| `single_2025` | 165 | 63,088 / 7,987 | 20.1% / 15.7% | 11.9% / 10.5% |
| `blocks_2025` | 165 | 62,396 / 10,224 | 25.0% / 33.1% | 20.5% / 31.2% |
| `single_delayed` | 17 | 7,670 / 712 | 18.0% / 6.7% | 9.7% / 2.0% |
| `blocks_delayed` | 17 | 9,200 / 1,075 | 23.7% / 28.8% | 18.3% / 27.6% |
| `single_exchange` | 3 | 1,291 / 155 | 20.2% / 7.9% | 3.6% / 2.5% |
| `blocks_exchange` | 3 | 3,878 / 513 | 19.0% / 20.6% | 3.7% / 17.9% |
| `exchange_fit_single_earlier` | 4 | 1,719 / 191 | 17.7% / 10.6% | 1.6% / 6.4% |
| `exchange_fit_blocks_earlier` | 4 | 1,719 / 190 | 16.0% / 15.1% | 3.6% / 8.8% |

* The first six rows use weights fitted on 2017–24. The 2025 dates run from January through August. The fitted weights never see a later label, though calendar dates were reused for research. The 2025 single-strike reductions have paired 95% intervals of [16.4, 24.2]% and [13.8, 18.0]%. The block intervals are [19.1, 31.9]% and [27.2, 38.7]%.
* Single strikes use the near monthly pair. Three-strike blocks for the 2025 and delayed studies use the eligible VIX expiries 66–105 days out. Exchange-file block tests in `blocks_exchange` use all eligible monthly pairs. The two `exchange_fit` studies use the nearest pair. Changing expiries changes the problem.
* For the [delayed snapshots](https://github.com/navnoorthapar/vol-system-dashboard/tree/1952f1fdb867a0da36d1a65c0fe09ae11c9aa396/data_store/options/cboe), 17 of 19 candidate pairs from October 27 to November 18, 2026 met the five-minute clock tolerance and market-state check. Fourteen were overnight. Two were rejected for 51- and 113-minute gaps. Session labels can precede the UTC dates.
* Three previously unscored [exchange files](https://www.cboe.com/markets/us/options/market-statistics/product-data/proprietary-index-marking-prices) cover [October 10, 2025](https://web.archive.org/web/20251011144455id_/https://cdn.cboe.com/resources/marking_prices/eod_marking_prices_late_list.csv) at 16:15 New York, November 30 and December 11, 2026 at 16:00. We use the last disseminated bid and offer, exclude indicative fields, set unavailable volume to zero and use an earlier [Treasury curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?field_tdr_date_value=2026&type=daily_treasury_yield_curve). Wide spreads on November 30 contribute much of the dollar gain. Excluding that date gives 9.1% for SPX and 9.0% for VIX against linear IV.
* The two `exchange_fit` rows refit with public data only. Start with the October 2025 file. Test on October 30, November 13, November 30 and December 11, 2026, adding each completed date to training before the next fit. This is a retrospective check on overlapping dates. The [walk command](../python/README.md#learn-from-earlier-prices) implements this procedure. Exchange files roll forward, so preserve local copies.

### What survives a turnover screen?

Apply the [volume check](../python/spx_vix/liquidity.py) **after** the forecasts have been made. Require a full spread of at most 10% of midpoint. For a ten-lot order, at 10% participation, require at least 100 contracts both in that day's turnover and in the lower quartile over the preceding ten trading sessions. Match expiry, right and strike exactly. Missing past contracts contribute zero. Keep pairs with at least ten qualifying hidden strikes in each market. These are retrospective subsets of the same 2025 holdout.

| Single-strike sample | Dates / 165 | SPX / VIX strikes | Gain vs linear IV | Gain vs rounded IV |
| --- | ---: | ---: | ---: | ---: |
| `single_clip1_2025` | 165 | 8,417 / 4,304 | 18.6% / 14.9% | 10.4% / 10.4% |
| `single_clip10_2025` | 155 | 3,359 / 3,108 | 17.6% / 15.6% | 10.5% / 11.4% |
| `single_clip25_2025` | 101 | 1,604 / 1,746 | 16.6% / 14.4% | 10.1% / 9.8% |

For ten lots the paired 95% intervals against linear IV are [15.0, 20.5]% on SPX and [12.7, 18.4]% on VIX. Against rounded IV they are [7.8, 13.2]% and [8.7, 14.4]%. Only 6,467 of the original 71,075 prices survive the ten-lot rule. The engine moves 99.67% to 99.78% of SPX marks inside the spread and 95.71% to 97.64% of VIX marks.

Far fewer later expiries qualify for the block experiment. At one, ten and 25 lots, `blocks_clip` covers 143, 20 and eight dates. We make no inference on the latter two. Daily turnover and a tight spread still cannot establish actual size at the close.

### How far can one chain take us?

The [single-close estimator](../python/spx_vix/peers.py) needs no price history. Exclude both target expiries from training. Hide strikes on up to four other expiries per market and fit the error of a local curve there. Then reconstruct the masked target. We selected the curve and tree structure on 23 dates in 2024. The dates below were already used to evaluate other methods. This is an out-of-expiry comparison on reused markets.

| Sample | Dates | Hidden SPX / VIX | Gain vs linear IV | vs rounded IV | vs rounded cubic |
| --- | ---: | ---: | ---: | ---: | ---: |
| `peers_single_2025` | 165 | 63,024 / 7,954 | 16.9% / 6.8% | 8.3% / 1.5% | 1.6% / 2.1% |
| `peers_blocks_2025` | 165 | 62,999 / 7,917 | 18.4% / 16.6% | 11.8% / 14.4% | 4.4% / −2.9% |
| `peers_single_exchange` | 5 | 2,098 / 247 | 21.4% / −1.1% | 6.8% / −7.7% | 4.3% / −4.8% |
| `peers_blocks_exchange` | 5 | 2,097 / 245 | 20.6% / 9.3% | 9.4% / 1.3% | 8.3% / −11.5% |

Both masks now target the near monthly pair. All 170 dates completed. The loader rejects malformed pairs before making folds, which changes the strike counts slightly. The five files are the October 2025 starting file and the four subsequent public training checks. The stronger `rounded_cubic` benchmark fits up to eleven neighbors, then rounds and projects. The 2025 single-strike intervals against linear IV are [14.4, 19.7]% for SPX and [4.6, 9.4]% for VIX. Neither market meets the 5% rule against rounded cubic. On the five exchange dates, VIX single-strike error rises even against linear IV.

### All methods on identical strikes

The earlier training comparison and the single-close comparison use slightly different import filters and block maturities. To isolate the estimator, apply the 2017–24 weights again to the exact near-expiry contracts, masks and filters in the `peers_` rows. The [audit](../python/spx_vix/evidence.py) pairs every daily series and checks that the count, average half-spread and all common control errors agree. This follow-up uses the same dates a second time. It supplies no new independent observations.

| Sample | Gain vs linear IV, SPX / VIX | vs rounded IV | vs rounded cubic | vs single-close fit |
| --- | ---: | ---: | ---: | ---: |
| `history_single_2025` | 20.3% / 15.3% | 12.0% / 10.4% | 5.5% / 10.9% | 4.0% / 9.0% |
| `history_blocks_2025` | 20.0% / 26.6% | 13.6% / 24.7% | 6.3% / 9.4% | 2.0% / 12.0% |
| `history_single_exchange` | 18.4% / 8.8% | 3.3% / 2.8% | 0.7% / 5.4% | −3.7% / 9.7% |
| `history_blocks_exchange` | 15.7% / 21.0% | 3.8% / 14.1% | 2.7% / 3.0% | −6.1% / 13.0% |

Against rounded cubic on 165 dates the single-strike 95% intervals are [4.3, 7.0]% and [8.4, 13.3]%. The three-strike intervals are [5.5, 7.4]% and [6.6, 12.5]%. In the five exchange files the single-close estimator gives lower SPX error than the longer training fit. The two estimators also use different features and fitting methods.

**Where does the gain enter?** `raw` is the estimated premium before rounding and projection. `standalone` fits each smile separately. On the 165 dates the final joint fit improved on the raw single-strike estimate by 1.1% for SPX and 1.5% for VIX. With three-strike gaps SPX got 1.1% worse. The difference from `standalone` was below 0.000001% in each case. The historical estimator does the work on vanilla marks. Dependence constrains payoffs on both indices.

### Is the improvement large compared with the spread?

On `single_2025` the trained mark fell inside the held-out bid and ask 99.86% of the time on SPX versus 99.81% for linear IV. For VIX the figures were 98.01% and 96.46%. A fall in average midpoint error has little direct trading value if a simpler mark already lies inside most spreads.

Columns ending in `_inside` are fractions, averaged first over strikes and then over dates. `_outside` is the mean distance to the nearer edge, counting zero inside. `_p95` is the 95th percentile of absolute premium error on that date. The single-close test also reports `mean_half`, the average half-spread in points. On `peers_single_2025` VIX, error improved by 0.00029 points against a typical daily mean half-spread of 0.02225 points. Average daily 95th-percentile error was 0.01135 for the model versus 0.01130 for linear IV.

### Parametric benchmark: five-parameter Heston

To illustrate why a standard parametric stochastic-volatility model struggles to fit SPX and VIX jointly, we compared the discrete joint calibration against a five-parameter Heston model (`v0, theta, kappa, xi, rho`) fitted jointly to the three smiles (with a VX forward penalty) across 32 month-ends from January 2023 through August 2025, withholding one-fifth of listed strikes on both VIX at $T$ and SPX at $T + 30$ days.

| Same hidden quotes (32 month-ends) | SPX MAE (2,187 quotes) | VIX MAE (237 quotes) |
| --- | ---: | ---: |
| Five-parameter Heston | 2.770863 | 0.117775 |
| Base discrete joint fit | 0.036966 | 0.010504 |
| Refined discrete joint fit | 0.023117 | 0.005368 |
| Linear IV in each market | 0.021511 | 0.005239 |

Even with extreme mean reversion and volatility of volatility (see [heston_parameters.csv](heston_parameters.csv)), the five-parameter Heston fit misses held-out SPX quotes by 2.77 index points and VIX quotes by 0.12 points. The refined nonparametric joint fit cuts error by more than an order of magnitude to within 0.0016 points of linear IV on SPX and 0.00013 points on VIX while preserving a single joint martingale law. Linear IV still edges out the joint fit on standalone vanilla point estimates; the joint law is for contingent payoffs, conditional quantities, and cross-market consistency checks.

## Hedge simulation

The main `complete_` rows use `batch --policy protected --controls --stress`. Start an independent book every tenth trading day. Hold the same short 30 SPX puts and short 120 VIX calls for five close-to-close intervals. At entry choose the two out-of-the-money strikes nearest 30 absolute delta. Use the eligible monthly VIX expiry nearest 45 days, the SPX expiry exactly 30 days later, the matching VX and the nearest ES with at least 21 days to go. The client book is already on the desk at midpoint. No client spread or commission is earned. No trading in either client contract is allowed.

| Rule | Risk estimate and execution |
| --- | --- |
| `full` | Reprice fixed strikes on paired completed shocks. Add the static terminal protection and account for costs and uncertain fills. |
| `smile` | Forward delta, time decay and a two-point approximation to volatility changes. Ignore costs in initial sizing. Pay the same execution costs. |
| `matched_smile` | Smile approximation with the same cost, fill and terminal protection machinery as `full`. |
| `cost_smile` | Matched smile without the static terminal component. |
| `historical` | Full historical revaluation without that component. |
| `delta` | Round the two forward delta offsets to feasible whole ES and VX contracts. |

Use 252 prior sessions and at least 60 usable completed transitions. Skip shocks across contract rolls. Static protection blends the historical second moment equally with the variance of the terminal payoff in each market separately, under a lognormal forward with current ATM volatility. Divide each terminal variance by its remaining trading days. The 50% weight was chosen using 2020–25 development results. These stress variances are a sizing assumption.

### Execution assumptions

| Instrument | Half-spread per lot in dollars | Fee per side | Participation | Maximum lots |
| --- | ---: | ---: | ---: | ---: |
| SPX put | Observed | $1.25 | 10% | 25 |
| VIX call | Observed | $1.50 | 10% | 25 |
| ES future | $6.25 | $2.00 | 0.1% | 50 |
| VX future | $25.00 | $2.50 | 2% | 10 |

The option multiplier is $100. [ES](https://www.cmegroup.com/trading/equity-index/eminifaq.html) and [VX](https://www.cboe.com/tradable_products/vix/vix_futures/specifications) use $50 and $1,000 per point. Half ticks for futures, the fees and the impact rule are assumptions. Realized volume and option quotes are observed. We do not observe the depth available at the mark or an actual dealer fill.

1. Decide using today's quotes and the lower quartile of each contract's volume over the preceding ten sessions. Require at least five earlier sessions in the linked option pair. Count a missing series as zero volume. A cap below one lot permits no order. Constrain gross positions in each option sleeve to the absolute client quantity and only take the offsetting side.
2. Limit actual fills by that day's turnover and absolute cap, in whole lots. Each filled lot costs the half-spread plus the fee plus 40% of the half-spread times the square root of filled lots divided by available capacity.
3. After an option shortfall a strategy may revise its net futures request once, using only its own fills. Charge an additional full tick on these futures and on futures covering unsold options during exit. This assumes sequential access near one mark.
4. Accrue cash, track fixed contracts and attempt sales on up to five exit observations. Reserve unclosed positions and report the error in dollars at the client end date. Flag a positive but unreliable cash mark, use the curve for risk only, and prohibit trades at that mark. An absent price cannot be silently replaced.

`thin` halves participation and doubles costs. `small` lowers option and VX caps to 10 and 5, and ES to 25. `late` delays opening and rebalancing requests one close. `simultaneous` prevents contingent adjustments and cover during exit. `extra_tick` charges two additional ticks in place of one on contingent futures. These tests resize orders. They do not assume limitless execution at closing prices.

### Results on the same client terms

| Sample | Starts | Full | Simple smile | Matched smile | Cost smile | Gain vs simple, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `complete_crisis_base` | 100 | $10,817 | $14,696 | $10,754 | $8,828 | 26.4% [22.9, 30.0] |
| `complete_earlier_base` | 174 | $7,265 | $8,547 | $7,138 | $7,705 | 15.0% [9.1, 21.6] |
| `complete_development_base` | 142 | $5,723 | $7,082 | $5,793 | $7,715 | 19.2% [3.0, 29.4] |
| `complete_offset_base` | 141 | $6,491 | $6,925 | $6,651 | $11,480 | 6.3% [−9.6, 17.6] |

**Which dates were new?** The original schedule starts on January 2, 2020 and ends with full unwinds available by August 29, 2025. Development used that schedule. The offset schedule begins five sessions later. It can share boundary marks and liquidation days. Earlier starts run from February 2013 through December 2019. The crisis schedule covers 2008–11. The two older tests measure transfer of a rule chosen on later dates. All four use past-only information at each decision, and none is an independent test of a live trading strategy.

**Costs and tails change the conclusion.** For the 174 earlier books, full repricing beat simple smile on 146 dates. Average trading costs were $5,813 and 1,486 of 38,482 requested lots failed to fill. Against matched smile, full repricing won on 47 dates, lost on 113 and tied on 14 at the published precision. The full hedge's largest loss was $35,646 on the February 2, 2018 start, compared with $33,489 for simple smile. In 2008–11, paying $9,010 on average for the protected hedge helped explain why cost smile at $4,905 did better.

| Change to the protected test | 2013–19 gain vs simple | Shifted 2020–25 gain vs simple |
| --- | ---: | ---: |
| Double costs and half participation | 28.1% | 7.2% |
| Smaller clips | 12.8% | 16.7% |
| Extra contingent slippage | 14.3% | 5.6% |
| Simultaneous orders, no adjustment | 11.9% | −57.4% |
| Orders arrive one close late | 3.2% | 0.7% |

The last two rows matter for deployment. On the shifted sample, requiring simultaneous orders increased the engine's RMS error to $17,228 versus $10,945 for smile. A one-close delay took both above $58,000. Confirm what the desk can execute before relying on any same-close comparison.

### Does sizing each order for impact help?

The [impact policy](../python/spx_vix/impact.py) offers each rule a cheaper alternative strike in each delta group. When sizing orders the cost-aware rules now calculate square-root impact at the proposed quantity. They project the exit spread halfway between today's spread and its median over the last ten observations, requiring five valid earlier marks. Execution charges and capacity are unchanged. These choices came from comparing five variants on the 142 development starts.

| Sample | Complete / scheduled | Full | Simple smile | Matched smile | Cost smile | Gain vs simple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `impact_earlier_shift_base` | 172 / 173 | $5,907 | $7,786 | $5,789 | $4,170 | 24.1% [20.9, 27.0] |
| `impact_crisis_shift_base` | 98 / 100 | $11,672 | $14,385 | $11,560 | $10,882 | 18.9% |
| `impact_gap_base` | 27 / 27 | $6,939 | $10,566 | $6,732 | $4,438 | 34.3% |
| `impact_development_base` | 142 / 142 | $5,540 | $7,115 | $6,002 | $7,546 | 22.1% [2.4, 35.6] |
| `impact_offset_base` | 141 / 141 | $6,444 | $6,812 | $6,496 | $9,445 | 5.4% [−9.7, 15.4] |

The first two schedules start five sessions after the earlier 2013–19 and crisis 2008–11 starts. The gap covers 2012 through January 2013. Each uses new start dates on historical markets. They may share closing and unwinding prices with other tests. One earlier start had under five prior observations. Two crisis books lost a usable cash mark. The same start is excluded from every method in that comparison. The 2007 inception check completed only two of 19 starts due to missing deliveries, incomplete risk histories and short listings. Its errors are included for audit only.

**Most of the gain over simple smile was already present.** On the 172 common earlier starts the original protected hedge (`reference_earlier_shift_base`) scored $5,949, a difference of just 0.7% [−2.1, 2.9] in favor of the new rule. Full revaluation lost to matched smile by 2.0% [0.5, 4.0] and cost smile did better than either. On the recent offset schedule under doubled costs and half participation the new hedge gained 16.4% [8.9, 25.8] against simple smile. Under simultaneous orders it lost 54.0%. A cheaper menu and a more accurate cost estimate cannot guarantee access to a second trade.

### What if every order has to go in together?

The July 23, 2024 start in the shifted schedule lost $164,887 under the simultaneous impact policy. An order for 22 SPX puts went completely unfilled. Ten prior volume observations had understated that risk. The [committed policy](../python/spx_vix/execution.py) charges a risk penalty for losing one order and for carrying unsold inventory. It assumes no later futures trade to cover that inventory. Actual cash costs stay unchanged. We chose the penalty on the 142 development books. The motivating shifted schedule is a diagnostic.

The primary comparison here is a different book. Short 20 SPX puts and 100 VIX calls at 25 absolute delta. Start on January 6, 2020 and every tenth trading day through August 15, 2025. Orders go in at once at each rebalancing and exit. These are new starts on reused market dates. The two older windows use the same specification.

| Sample | Complete / scheduled | Full | Simple smile | Matched smile | Gain vs simple |
| --- | ---: | ---: | ---: | ---: | ---: |
| `diversified_modern_simultaneous` | 142 / 142 | $9,035 | $10,106 | $9,000 | 10.6% [5.2, 15.3] |
| `diversified_earlier_simultaneous` | 173 / 173 | $5,285 | $6,221 | $5,339 | 15.0% [−7.7, 41.7] |
| `diversified_crisis_simultaneous` | 99 / 100 | $7,424 | $11,200 | $7,295 | 33.7% |

Full beat simple smile on 97 of the 142 modern starts. Costs averaged $3,049 vs $3,642. Of 32,862 requested lots, 1,023 went unfilled and one remained open across all unwinds. Largest loss was $15,511 vs $22,795. A positive residual on the March 4, 2020 start accounts for 80.6% of the model's squared error. Dropping that start gives $3,993 vs $4,727, a 15.5% improvement. Dropping **any** single start leaves at least a 9.8% gain against simple smile and a loss against matched smile.

**Execution changes the ranking.** On those 142 starts, historical revaluation alone scored $7,977 and cost smile $8,455. The prior impact policy (`original_modern_simultaneous`) scored $10,231. The new policy's 11.7% gain over the prior policy has an interval of [−4.3, 14.9]%. Allow a second futures order (`diversified_modern_base`) and all three primary errors fall to $4,083 full, $3,887 simple and $3,699 matched. Full now loses 5.0% to simple and 10.4% to matched. The committed comparison supports a gain against ordinary smile under specific execution constraints. It gives no general advantage over a cost-aware smile.

The `development` and `offset` rows still use the larger 30/120 book and 30 delta. On `diversified_offset_simultaneous`, error falls to $9,737 from $17,159 with the previous policy. Its gain against smile is 12.6% [−12.9, 29.8]%. One 2008 start in the separate crisis schedule lost a required VIX cash mark and was removed for every rule.

### Does the hedge track better before costs?

The answer changes with the book. Keep each strategy's actual simulated orders, missed fills, timing and exposure fixed. Set all recorded expenses and reserves to zero, then raise them to their modeled values. This isolates the effect of the bill after each strategy has chosen its trades.

| Book | Gross RMS full / smile | Net RMS full / smile | Equal RMS at this fraction of recorded charges |
| --- | ---: | ---: | ---: |
| `complete_crisis_base` | $5,505 / $5,233 | $10,817 / $14,696 | 19.3% |
| `complete_earlier_base` | $2,819 / $1,623 | $7,265 / $8,547 | 49.6% |
| `complete_offset_base` | $3,415 / $2,014 | $6,491 / $6,925 | 70.3% |
| `diversified_modern_simultaneous` | $9,478 / $10,530 | $9,035 / $10,106 | No crossing |

In the first three rows **simple smile tracks better before costs**. The engine saved enough trading expense to reverse the ranking. For simultaneous orders, the engine also has lower gross error. Charging costs reduces that row's RMS because the largest residual is a gain. Downside RMS, which counts losses only and divides by all starts, is $3,956 full, $4,600 simple and $3,829 matched. There is no client revenue in these comparisons.

For gross residual $G$, charge $C$ and cost multiple $s$, the [calculation](../python/spx_vix/cash.py) uses

$$
\mathbb E[(G-sC)^2] = \mathbb E[G^2] - 2s\,\mathbb E[GC] + s^2\,\mathbb E[C^2].
$$

The execution table includes `gross_rms`, `cost_rms` and `mean_gross_cost` for samples of at least ten starts. It also gives mean signed net change, the fraction with a loss and downside RMS at the recorded costs. Multipliers apply to all charges together and hold the trading path fixed. Use `thin` to test re-optimization with different costs **and** capacity.

### Selection and repairs

The audit keeps the original and corrected schedules visible.

* `portable_` runs the initial compact rule without terminal protection or contingent futures. `protected_development_` and `protected_offset_` are the original, stricter implementations of protection.
* `protected_uncorrected_` completed only 103 of 174 earlier starts. Seventy openings were unavailable, principally because older Saturday SPX expiry labels failed to match Friday AM settlement. One additional book failed. Correcting the labels lifted `protected_earlier_` to 171.
* The remaining three starts are included in `complete_earlier_`. Two series had seven and eight previous observations. The five-session minimum and missing-volume rule apply everywhere. For the February 2, 2018 book a February 5 VIX quote admitted no usable implied volatility. The simulator keeps the observed premium and blocks trade. The 171-start gain of 17.5% falls to 15.0% after including these cases. The choice to repair coverage followed inspection of the earlier test.

### Other books and public market checks

Some earlier experiments use a different code path and larger client positions. Their purpose here is to show how the ranking changes. The rule names identify the more complete method and its controls *within each experiment*. The compact `batch` command covers the protected, impact and committed experiments above.

| Sample | What changes | Outcome vs simple smile |
| --- | --- | --- |
| `initial_2023_25`, `daily_netting` | A 45-day target and a fresh one-step mark on 662 dates. First close and replace each hedge, then allow usable inventory to carry across marks. | The initial rule loses 30.2%. Netting gains 56.7%, but only 0.5% against smile with netting. |
| `initial_delayed` | Option hedges only over 16 observed intervals. | 56.1% gain, with 102 lots still open across two books. |
| `partial_2023_25_` | Five sessions on a larger short book, 30-delta options at the next linked maturity, nearby strikes and modeled rationing. | The base case gains 20.5% over 125 starts. Smaller clips leave 0.8%. |
| `partial_delayed_` | Same experiment on the sparse delayed observations, without synchronized futures. | 15.2% base gain over 12 starts, 73 open lots. Under stressed costs and participation the engine loses 9.7%. |
| `longer_2023_25` | Later expiry with 25-delta clients. | Loses 13.1%. |
| `futures_2020_25` | Only ES and the matching VX. Value the client at the two endpoints and update risk between them. | 0.05% gain over 133 starts. |
| `etf_exchange` | 100 short SPX puts and 500 short VIX calls. Three successive intervals between October 30, November 13, November 30 and December 11, 2026. | $89,742 vs $104,022. Delta alone was better at $37,583. |

No option orders are simulated from Cboe marking files because they lack turnover. The last experiment trades [SPY](https://stockanalysis.com/etf/spy/history/) in hundreds of shares and the exact [CFE VX delivery](https://www.cboe.com/us/futures/market_statistics/historical_data/). SPY uses 0.1% of share volume and a 25,000-share cap, $0.50 of half-spread and $0.50 of fees per hundred shares. Charge cash financing plus a 50 bp annual spread on the absolute position. VX uses 2% and ten contracts. Apply impact to both. Sparse option marks, settlement timing and ETF basis limit these comparisons.

## Separate December 14, 2026 check

The check uses the 16:00 New York exchange file on December 14 and keeps this date separate from all earlier samples. The rules and simulated orders were saved **during the session**, after trading had started and before the close. The order inputs stop at December 11. These local records are change detectors, not authenticated order timestamps.

* **Missing strikes.** Compare the 2017–24 estimator with linear IV at the nearest eligible monthly pair. Hide both rights and rotate five strike folds. Check the rounded control, triple gaps across eligible pairs and a 60-second quote-age filter. Separately run the five-date expanding public fit and the same-close estimator, each on the near pair for both gap sizes.
* **One interval of hedging.** Carry the 25-delta client contracts selected on December 11 to December 14. Use SPY and the matching January VX. No option orders. The principal client has 100 short puts and 500 short calls. Retain the smaller book and the opposite VIX position. Check the usual and tighter limits. A one-close delay leaves the original book unhedged.
* **Separate stress comparison.** Cross the 10, 20, 30, 40 and 50 delta targets in each market. The primary comparison uses 20 short puts, 100 short calls and the usual limits. Evaluate the protected hedge against simple and matched smile. All 25 combinations share a single move. No pooling, standard errors or claim that all books could trade together.

The 30 original requests were tied to the plan saved at 16:15 UTC. Their private CSV has SHA-256 `981265926b3e13263f428aa4022bf126ffd2376b3fd84be5100377b677babc42`. The 18:43 UTC stress plan includes 3,640 requests, SHA-256 `fea1a6bfa00d29fd4aacfde622e73a8c8d623118c4c3e7978c3e8324883c9d8d`. They include controls and reconciliation cases. None were routed to a broker.

### What happened at the close

The original rule reconstructed 450 SPX and 53 VIX premiums on the nearest pair. Against linear IV it saved **$0.35 per SPX contract and $0.035 per VIX contract** in average absolute midpoint error. Linear IV and the 2017–24 model each placed 449 of 450 SPX marks and 52 of 53 VIX marks inside the hidden spread. Rounded IV got all 53 VIX marks inside. The economic size of the difference matters.

| Estimate | SPX MAE | VIX MAE | Gain vs linear IV, SPX / VIX | Gain vs rounded IV |
| --- | ---: | ---: | ---: | ---: |
| Linear IV | 0.040738 | 0.003272 | — | — |
| Rounded and projected IV | 0.038412 | 0.002923 | — | — |
| Trained on 2017–24 | 0.037277 | 0.002924 | 8.5% / 10.6% | 3.0% / −0.03% |
| Trained on five earlier exchange files | 0.038470 | 0.002643 | 5.6% / 19.2% | −0.2% / 9.6% |
| Trained on other expiries at this close | 0.036962 | 0.003007 | 9.3% / 8.1% | 3.8% / −2.9% |

Against the rounded cubic, the 2017–24 fit gained 3.6% and 2.7%. Excluding quotes older than 60 seconds left all 450 SPX strikes and 52 VIX strikes. The VIX gain over linear IV fell to 9.0%, with a 3.3% loss to rounded IV. Hiding three adjacent strikes across all three monthly pairs gave 11.7% and 30.2% gains over linear IV on 1,214 and 152 strikes. As before, the fitted standalone smiles gave the same vanilla errors as the joint valuation.

Run these from [python/](../python/README.md). The near-pair experiments use identical folds. The all-monthly block result uses `blocks_dec14`.

```bash
spx-vix evidence ../data --sample single_dec14 blocks_dec14 history_single_dec14 history_blocks_dec14
spx-vix evidence ../data --sample exchange_fit_single_dec14 exchange_fit_blocks_dec14 peers_single_dec14 peers_blocks_dec14
spx-vix evidence ../data --sample etf_dec14_short etf_dec14_small etf_dec14_insured
```

### How much did the hedge miss by?

For the 25-delta book of 100 short puts and 500 short calls, **all five rules tied**. They shorted 25,000 SPY shares and bought ten January VX in the simulation. The unhedged change was −$151,323. Hedging left +$54,380 after $2,075 of costs. The hedge overshot. Doubling costs and halving limits gave −$49,146. Waiting until the next close left no time to trade.

| 25-delta positions | Revaluation | Simple smile | Cost-aware smile | Delta |
| --- | ---: | ---: | ---: | ---: |
| Short 100 puts, short 500 calls | $54,380 | $54,380 | $54,380 | $54,380 |
| Short 20 puts, short 100 calls | $14,388 | $15,999 | $15,999 | $11,715 |
| Short 100 puts, long 500 calls | $56,842 | $56,842 | $56,842 | $46,590 |

These are absolute net changes on the December 11 start. This first set uses paired shock revaluation without terminal protection. The CSV indexes each hedge by the start date. All client quotes come from the two regular closes.

**Separate protected hedge.** Across the 25 delta combinations for 20 short puts and 100 short calls, the protected engine had **$9,741** of net RMS error. That is 35.3% lower than simple smile ($15,063), 10.1% lower than smile given the same protection ($10,840) and 7.3% lower than delta ($10,507). Revaluation without protection scored $12,538. With no hedge, the error was $44,114.

The protected orders averaged 5,536 shares short and 7.8 VX long against 6,120 and ten for simple smile. Mean charges were $852 and $1,063. Both hedges overshot on all 25 combinations. Smaller positions helped on this move. The protected rule beat simple smile in all 25 cases, beat protected smile in 17 with eight ties and beat delta in 15. Those counts describe sensitivity to client strikes on **one date**. The requests were simulated separately, with no competition for liquidity across books.

| Short puts / short calls | Protected | Simple smile | Protected smile | Protected with thin liquidity | Simple smile with thin liquidity |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 / 25 | $2,466 | $2,963 | $2,683 | $2,273 | $2,598 |
| 10 / 50 | $4,845 | $5,883 | $5,363 | $4,460 | $7,155 |
| 20 / 100 | $9,741 | $15,063 | $10,840 | $9,005 | $16,506 |
| 50 / 250 | $23,477 | $41,291 | $26,483 | $34,380 | $40,655 |
| 100 / 500 | $68,160 | $81,125 | $68,458 | $136,939 | $138,878 |

With 20 short puts and **100 long calls**, the respective base errors were $7,970, $10,862 and $9,320. The table summarizes the separate stress run. The three `etf_dec14` series cover only the 25-delta clients. The stress combinations are kept out of the time series.

**Data and timing.** We used the 16:00 [Cboe file](https://www.cboe.com/markets/us/options/market-statistics/product-data/proprietary-index-marking-prices) with the preceding Treasury curve. The file's SHA-256 is `aa1a5be163950df6b967de5a8484fe59074103fb55e3a2812d9a198a0c5e98d8`. For the exit, the [January VX settlement](https://www.cboe.com/markets/us/futures/market-statistics/settlement/futures/daily) and [SPY close](https://stockanalysis.com/etf/spy/history/) were available before the historical contract file updated. We used the [exchange's contract volume](https://www.cboe.com/tradable-products/vix/vix-futures) and reported SPY volume at 21:49 UTC. Both exceeded the 500 contracts and 25 million shares needed to reach the limits. Replacing both volumes with those thresholds left every simulated fill, charge and result unchanged. These were post-settlement counts. Closing depth and actual fills remain unknown.

### A four-leg valuation example

Take an illustrative book of January 20, 2027 VIX and February 19, 2027 SPX options. Use the same positions, strikes and barriers at both closes. The triggered contracts are hypothetical. No quoted hybrid trade or hedge enters this example.

```csv
product,quantity,strike,barrier
VIX_CALL_BELOW,-30,23,6800
VIX_CALL,12,23,
VIX_CALL_BELOW,20,21,6600
SPX_PUT,5,6500,
```

At the December 11 regular close the reference value was **$45,537**. Keeping the three fitted smiles fixed gave $42,886 to $47,671. Allowing the two listed smiles to move within bid and ask gave $39,048 to $48,214 on the original grid. The refined support gave $38,984 to $48,214. Adding the interpolated early SPX constraints gave $39,917 to $48,151 on the original grid and $38,999 to $48,157 after refinement. Neither calculation required widening the bands. Grid choice alone moved one of the limits by more than $900.

At the December 14 close the reference value rose to **$51,183**. Of the $5,647 change, $5,688 came from the values of the underlying vanilla options, −$171 from trigger probabilities and $130 from dependence. Holding each day's fitted smiles fixed, the possible changes ran from **+$295 to +$10,582**. On the refined grid the listed bid and ask constraints allowed **−$3,963 to +$15,072**. Adding the early SPX proxy narrowed that range to −$3,813 to +$15,009. Thus, even the sign of the gain depends on whether the desk treats the fitted smiles as exact. These are valuation ranges across separate calibrations at the two dates. They do not bound the proceeds of trading the book.

To check two closes, supply the [two snapshots and these positions](../python/README.md#explain-a-change-in-mark), use `--expiry 2027-01-20 --since 2026-12-11 --date 2026-12-14 --bounds --market-bounds both`, and repeat with `--refine`. The fixed-smile test always uses the fitted support. The refined test adds all constrained strikes, the interior payoff strikes and both sides of the two barriers.

## Reading the statistics

Compute one mean absolute premium error per date for each market. Give each date equal weight. For hedging, take the square root of mean squared net P&L without subtracting the mean. Large gains and losses both count. Report the percentage reduction as $100(1-E_{model}/E_{control})$. A positive number favors the engine. `wins` counts strictly smaller errors.

Use `--influence` to remove one date at a time. The largest share is the contribution to total absolute premium error or squared hedge error. `gain_without` drops the largest model observation from both series. `min_gain` and `max_gain` cover all single-date exclusions. Zero denominators are counted as undefined. The range is a check on concentration. It has no confidence level.

[The calculation](../python/spx_vix/evaluation.py) draws 4,000 paired circular blocks with seed 177, keeping each date's strategies together. Default blocks contain ten dates or book starts. The `clear` flag requires a point estimate of at least 5%, a positive lower 95% endpoint, at least 30 observations and at least ten blocks. With the default this needs 100 dates. Try `--block 21` for a longer dependence window. The flag measures sampling uncertainty for one comparison. It cannot remove model selection, repeated use of dates or dependence between studies.

Historical panels used [OptionMetrics](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/optionmetrics/) options and Datastream futures through August 29, 2025. This repository provides aggregate errors, generated examples and executable code. Running the same contracts from scratch needs a compatible feed. The tables exclude dealer revenue, capital, margin, taxes and a cost for acquiring the client position. Observed volume is a daily limit. It provides no assurance that an order could fill at the displayed price at the close.
