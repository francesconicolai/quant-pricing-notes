"""Run a generated example, fit quote corrections, or replay a supplied book."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import cboe, portfolio, synthetic
from .engine import value
from .evaluation import comparisons, price_errors
from .execution import RULES, Limits
from .history import tape
from .learning import Models, train
from .ledger import simulate
from .market import quotes, session
from .protection import POLICIES


def _plain(x):
    if isinstance(x, dict):
        return {key: _plain(v) for key, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _write(df, path):
    if path is not None:
        df.to_csv(path, index=False, mode="x", date_format="%Y-%m-%d", float_format="%.16g")


def _table(rows, keys=None):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    if keys:
        frame = frame[keys.split()]
    print(frame.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:,.6g}"))


def _show(report):
    if report.get("synthetic"):
        print("Generated example. These numbers do not measure performance on market data.")
    if "portfolio" in report:
        d = report["portfolio"]
        print(
            f"{d['date']}   VIX {d['vix_expiry']}   SPX {d['spx_expiry']}   signed value USD {d['pv']:,.2f}"
        )
        _table(d["legs"], "product quantity strike barrier unit pv")
        if "mark_change" in d:
            change = d["mark_change"]
            print(
                "Change in mark since",
                change["start"],
                "in USD with the same contracts. No hedge trades or financing.",
            )
            _table(change["legs"], "leg product first last change vanilla probability dependence")
            print("Whole book")
            _table([change["totals"]], "first last change vanilla probability dependence")
            if change["intervals"]:
                print("Limits on mark change, allowing separate laws at the two dates")
                _table(
                    change["intervals"],
                    "scope low reference high direction first_widening last_widening reference_feasible",
                )
        print("Joint revaluation in USD with unchanged time to expiry")
        _table(d["scenarios"])
        if "fixed_marginals" in d:
            f = d["fixed_marginals"]
            print("Dependence risk in USD with the three fitted smiles held fixed")
            _table([f], "free_low low reference high free_high max_dual_gap")
            print("Leg contributions at the two extremes of the whole book")
            _table(
                f["attribution"],
                "leg product quantity strike barrier change_at_low mark change_at_high",
            )
    if "pricing" in report:
        r = report["pricing"]
        print(f"{r['date']}   VIX {r['vix_expiry']}   SPX {r['spx_expiry']}   {r['method']}")
        print(f"Premiums in points. Correction method = {r['correction']}")
        _table(
            r["quotes"],
            "asset strike right linear_iv rounded_iv model low high widening withheld_mid",
        )
        if any(x["widening"] > 0 for x in r["quotes"]):
            print("The visible markets conflict. Widening is in local half-spreads per side.")
        if any(x["model_gap"] > 1e-7 for x in r["quotes"]):
            print("Review any model mark outside its single-strike price limits.")
        a = r["audit"]
        print(
            f"Conditional errors   martingale {a['martingale_l1']:.1e}   variance {a['log_l1']:.1e}"
        )
        print("VIX call conditional on SPX below the trigger at VIX expiry")
        _table([r["hybrid"]], "threshold strike premium vanilla probability")
        if "fixed_marginals" in r:
            print("Joint payoff limits with fitted marginals fixed")
            _table([r["fixed_marginals"]], "low reference high max_dual_gap")
    if "pricing" in report or "portfolio" in report:
        r = report["pricing"] if "pricing" in report else report["portfolio"]
        if "quote_bands" in r:
            print("Hybrid range across market bands. Proxy includes interpolated early SPX.")
            _table(
                r["quote_bands"],
                "proxy quotes widening_used low reference high reference_widening max_dual_gap",
            )
            for v in r["quote_bands"]:
                if v["widening_used"] > 0:
                    print(
                        "Feasibility required wider quotes on this support. See the JSON for the minimum."
                    )
                if not v["reference_within_bands"]:
                    print("The reference distribution violates one or more bands.")
                for edge, effect in v.get("quote_effects", {}).items():
                    print(
                        f"{edge} bound in {effect['units']}. Largest effects from tightening one side by a half-spread."
                    )
                    if effect["terms"]:
                        _table(
                            effect["terms"][:5],
                            "source strike right side effective coefficient tighter_half",
                        )
                    else:
                        print("No quote contributes to this bound.")
    if "policy" in report:
        print("Hedge policy =", report["policy"])
    if "ledgers" in report:
        print("Hedge P&L in USD. Net and charges at the client end date include residual reserves.")
        _table(
            [v["summary"] for v in report["ledgers"]],
            "start end mode net_at_end costs_at_end requested filled residual mark_only_observations",
        )
    if "receipt" in report:
        print("Staged option requests. Futures are provisional. Receipt", report["receipt"])
    if "response" in report:
        r = report["response"]
        print(r["date"], r["source"], "option fills. Futures remain proposals.")
        _table(r["options"])
        _table(r["futures"])
        print("One-step full-revaluation risk in USD including today's respective costs")
        _table(r["scenarios"])
    if "ticket" in report:
        print("Indicative orders only. Current volume is hidden.")
        if report.get("mark_only"):
            print("Non-tradable mark. Risk uses the smile on", ", ".join(report["mark_only"]))
        _table(report["ticket"])
        print("One-step full-revaluation risk in USD, assuming requested lots fill")
        _table(
            [report["risk"]],
            "through scenarios unhedged_rms hedged_rms entry_cost expected_shortfall worst_loss",
        )
    if "execution" in report:
        a = report["audit"]
        print(
            f"Reconciled {a['executions']} execution summaries and {a['schedules']} coverage rows."
        )
    if "counts" in report:
        _table(report["counts"])
    for label in ("pricing_scores", "hedge_scores"):
        if label in report:
            print(
                "Equal-date comparison. Positive gain means lower error. Intervals require 10 blocks and 30 dates."
            )
            _table(report[label])
    if "fixed_costs" in report:
        print(
            "Cost sensitivity in USD. Fills and inventory are fixed. Scale one is the recorded ledger."
        )
        _table(report["fixed_costs"], "sample control scale model baseline gain")
        if report["equal_rms"]:
            print("Multipliers giving equal RMS. Dashes mean no nonnegative intersection.")
            _table(
                [
                    dict(
                        sample=r["sample"],
                        control=r["control"],
                        scale="all"
                        if r["same_at_all_scales"]
                        else ", ".join(f"{x:.6g}" for x in r["equal_rms_at"]) or "-",
                    )
                    for r in report["equal_rms"]
                ]
            )
        if report["no_cost_moments"]:
            print("No aggregate cost moments for", ", ".join(report["no_cost_moments"]))
    if "quote_bands" in report:
        print("Fraction inside the held-out spread and mean distance outside, in points")
        _table(report["quote_bands"], "sample asset model dates inside distance mae")
    for label in ("pricing_influence", "hedge_influence"):
        if report.get(label):
            print(
                "Leave one date out. Gain without the largest model error and range over all deletions."
            )
            keys = "sample asset" if label == "pricing_influence" else "sample"
            _table(
                report[label],
                keys
                + " control largest_date largest_share gain_without min_gain max_gain undefined",
            )
    if not set(report) & {
        "pricing",
        "portfolio",
        "ledgers",
        "ticket",
        "response",
        "pricing_scores",
        "hedge_scores",
    }:
        print(json.dumps(report, indent=2, allow_nan=False))


def _at(days, d):
    stamp = session(d)
    for i, day in enumerate(days):
        if day.date == stamp:
            return i
    raise ValueError(f"Missing date {d}")


def _pricing(result, args, trigger=0.95, strike=25.0, book=None):
    if book is None:
        report = result.summary(trigger, strike)
        if args.bounds:
            from .dependence import trigger_range

            report["fixed_marginals"] = trigger_range(result.law, trigger, strike)
    else:
        report = book.report(result.law, args.equity, args.vol)
        report["method"] = result.method
        if args.bounds:
            from .dependence import envelope as fixed_range

            report["fixed_marginals"] = fixed_range(result.law, book).summary
    if (args.refine or args.explain) and not args.market_bounds:
        raise ValueError("Refinement and attribution require --market-bounds")
    if args.market_bounds:
        from .market_bounds import envelope

        scopes = {"listed": [False], "proxy": [True], "both": [False, True]}
        report["quote_bands"] = [
            envelope(
                result.law,
                trigger,
                strike,
                proxy=proxy,
                refine=args.refine,
                book=book,
                explain=args.explain,
            ).summary
            for proxy in scopes[args.market_bounds]
        ]
    return report


def _book(panel, args):
    holdings = portfolio.Book.from_frame(pd.read_csv(args.positions))
    end = session(args.date)
    day = panel[panel.date.eq(end)]
    prior = None
    expiry = args.expiry
    if args.earlier_options is not None and args.since is None:
        raise ValueError("--earlier-options requires --since")
    if args.since is not None:
        start = session(args.since)
        if start >= end:
            raise ValueError("Use an earlier observation for --since")
        previous = quotes(pd.read_csv(args.earlier_options)) if args.earlier_options else panel
        prev = previous[previous.date.eq(start)]
        if (
            prev.empty
            or day.empty
            or set(prev.minute) != set(day.minute)
            or prev.minute.nunique() != 1
        ):
            raise ValueError("Provide both dates at the same New York marking time")
        prior = value(prev, expiry, rho=args.rho)
        # Select using the first date, and hold that pair through the second.
        expiry = prior.law.w.expiry
    result = value(day, expiry, rho=args.rho)
    report = _pricing(result, args, book=holdings)
    if prior is not None:
        from .change import explain, interval

        change = explain(prior.law, result.law, holdings)
        limits = []
        if "fixed_marginals" in report:
            from .dependence import envelope as fixed_range

            b = fixed_range(prior.law, holdings).summary
            limits.append(interval(b, report["fixed_marginals"], "fixed"))
        for bound in report.get("quote_bands", []):
            from .market_bounds import envelope

            b = envelope(prior.law, book=holdings, proxy=bound["proxy"], refine=args.refine).summary
            limits.append(interval(b, bound, "proxy" if bound["proxy"] else "listed"))
        report["mark_change"] = dict(**change, intervals=limits)
    return dict(portfolio=report)


def _demo(args):
    inputs, futures = synthetic.example()
    panel = quotes(inputs)
    day = panel[panel.date.eq(synthetic.ASOF)]
    models = train(panel, "2025-01-17", iterations=64) if args.learn else None
    result = value(day, synthetic.EXPIRY, [synthetic.SPX], [synthetic.VIX], models)
    days = tape(panel, futures)
    i = _at(days, synthetic.ASOF)
    ledgers = [
        vars(
            simulate(
                days,
                i,
                synthetic.SPX,
                synthetic.VIX,
                mode=mode,
                minimum=8,
                policy=POLICIES[args.policy],
            )
        )
        for mode in RULES
    ]
    return dict(
        synthetic=True,
        pricing=_pricing(result, args, 0.95, synthetic.VIX),
        ledgers=ledgers,
    )


def _risk(panel, args):
    limits = Limits(
        args.clip, args.participation, args.cost, args.delay if args.command == "replay" else 0
    )
    through = session(args.date)
    futures = pd.read_csv(args.futures)
    if args.command == "hedge":
        panel = panel[panel.date <= through]
        futures = futures[pd.to_datetime(futures.date, format="%Y-%m-%d") <= through]
    days = tape(panel, futures)
    i = _at(days, through)
    qty = (args.puts, args.calls)
    policy = POLICIES[args.policy]
    if args.command == "hedge":
        from .tickets import Instructions, positions, propose

        carry = positions(pd.read_csv(args.positions)) if args.positions else {}
        terms = Instructions(
            str(through.date()),
            args.spx,
            args.vix,
            args.puts,
            args.calls,
            args.policy,
            args.mode,
            args.horizon,
            args.minimum,
            args.clip,
            args.participation,
            args.cost,
            args.futures_only,
            args.paid,
            carry,
        )
        opening = propose(days, terms)
        result = opening.decision
        review = set(opening.client) | set(opening.held)
        report = dict(
            ticket=result.rows,
            risk=result.risk,
            mark_only=[days[i].get(k).name for k in sorted(review) if days[i].get(k).mark_only],
            prior=carry,
            paid=args.paid,
        )
        if args.stage and args.orders:
            raise ValueError("Choose an indicative order CSV or a staged package")
        if args.stage:
            report["receipt"] = opening.stage(days, args.stage)
        _write(pd.DataFrame(result.rows), args.orders)
        return report
    ledgers = [
        vars(
            simulate(
                days,
                i,
                args.spx,
                args.vix,
                qty,
                args.horizon,
                mode,
                limits,
                args.minimum,
                not args.futures_only,
                policy=policy,
            )
        )
        for mode in RULES
    ]
    _write(
        pd.DataFrame(
            [dict(mode=row["summary"]["mode"], **fill) for row in ledgers for fill in row["orders"]]
        ),
        args.orders,
    )
    return dict(ledgers=ledgers)


def _batch(args):
    from .backtest import CASES, STUDY_CASES, STUDY_RULES, History, evaluate, starts

    history = History(quotes(pd.read_csv(args.options)), pd.read_csv(args.futures))
    ids = starts(history, args.first, args.last, args.step)
    results, audit = evaluate(
        history,
        ids,
        qty=(args.puts, args.calls),
        cases=(STUDY_CASES if args.controls and args.policy != "committed" else tuple(CASES))
        if args.stress
        else ("base",),
        controls=args.controls,
        warmup=args.warmup,
        minimum=args.minimum,
        target=args.delta,
        policy=POLICIES[args.policy],
        options=not args.futures_only,
    )
    if args.directory:
        args.directory.mkdir(parents=True, exist_ok=False)
        _write(audit, args.directory / "coverage.csv")
        _write(results, args.directory / "books.csv")
    if results.empty:
        raise ValueError(f"No complete comparisons. First issue was {audit.reason.iat[0]}")
    labels = {name: name.lower().replace(" ", "_") for name in STUDY_RULES}
    losses = (
        results.pivot(index=["date", "case"], columns="mode", values="net_at_end")
        .rename(columns=labels)
        .reset_index()
    )
    counts = audit.groupby(["case", "status"]).size().rename("starts").reset_index()
    extra = {}
    if args.cost_scale is not None:
        from .cash import from_books

        extra = from_books(results, args.cost_scale)
    return dict(
        hedge_scores=comparisons(
            losses.rename(columns={"case": "sample"}), True, args.block
        ).to_dict("records"),
        counts=counts.to_dict("records"),
        coverage=audit.to_dict("records"),
        books=results.to_dict("records"),
        **extra,
    )


def run(args):
    cmd = args.command
    if getattr(args, "cost_scale", None) is not None:
        from .cash import cost_multiples

        cost_multiples(args.cost_scale)
    if cmd == "verify":
        from .certificate import verify

        return verify()
    if cmd == "demo":
        return _demo(args)
    if cmd == "example":
        data, f = synthetic.example()
        args.directory.mkdir(parents=True, exist_ok=False)
        _write(data, args.directory / "options.csv")
        _write(f, args.directory / "futures.csv")
        _write(synthetic.peer_example(data, f), args.directory / "one_day.csv")
        _write(synthetic.deliveries(f), args.directory / "deliveries.csv")
        _write(portfolio.example(), args.directory / "positions.csv")
        return dict(synthetic=True, sessions=len(f), pairs=len(data), folder=str(args.directory))
    if cmd in ("capture", "check-capture"):
        from .snapshot import capture, check

        return (
            capture(args.directory, args.date, args.kind)
            if cmd == "capture"
            else check(args.directory)
        )
    if cmd == "convert":
        frame, meta = cboe.convert(args.mark, args.rates, args.date, args.late)
        _write(frame, args.output)
        return meta
    if cmd == "evidence":
        from .evidence import check

        return check(
            args.directory,
            args.block,
            args.sample,
            with_influence=args.influence,
            cost_scales=args.cost_scale,
        )
    if cmd == "batch":
        return _batch(args)
    if cmd == "walk":
        from .evaluation import walk_forward

        data = quotes(pd.concat([pd.read_csv(p) for p in args.files], ignore_index=True))
        errors, coverage = walk_forward(data, args.first, args.last, args.run, args.iterations)
        errors["sample"] = "walk"
        _write(errors, args.output)
        return dict(
            pricing_scores=comparisons(errors, block=args.block).to_dict("records"),
            daily=errors.to_dict("records"),
            coverage=coverage.to_dict("records"),
        )
    panel = quotes(pd.read_csv(args.options))
    if cmd == "after-fills":
        from .tickets import load, respond

        receipt, terms = load(args.stage)
        through = session(terms.date)
        f = pd.read_csv(args.futures)
        days = tape(
            panel[panel.date <= through], f[pd.to_datetime(f.date, format="%Y-%m-%d") <= through]
        )
        fills = pd.read_csv(args.fills) if args.fills else None
        result = respond(days, receipt, fills, args.fraction)
        _write(pd.DataFrame(result["futures"]), args.orders)
        return dict(response=result)
    if cmd == "train":
        models = train(panel, args.through, args.blocks, args.iterations)
        models.save(args.directory)
        return dict(
            through=models.through,
            blocks=models.blocks,
            training_rows=models.examples,
            folder=str(args.directory),
        )
    if cmd in ("hedge", "replay"):
        return _risk(panel, args)
    if cmd == "book":
        return _book(panel, args)
    models = Models.load(args.models) if args.models else None
    if cmd == "quote":
        day = panel[panel.date.eq(session(args.date))]
        if args.peers:
            from .peers import train as train_peers

            assets = [name for name, ks in (("SPX", args.spx), ("VIX", args.vix)) if ks]
            models = train_peers(day, args.expiry, args.run, assets)
        elif args.run != 1:
            raise ValueError("The quote --run option is for --peers")
        result = value(day, args.expiry, args.spx, args.vix, models, args.rho, not args.reference)
        return dict(pricing=_pricing(result, args, args.trigger, args.strike))
    if cmd == "score":
        errors, coverage = price_errors(
            panel,
            models,
            args.expiry,
            args.run,
            args.first,
            args.last,
            peers=args.peers,
            liquid_lots=args.liquid_lots,
        )
        extra = {}
        if args.liquid_lots is not None:
            names = "date lots total eligible_spx eligible_vix status".split()
            days = coverage[names].drop_duplicates()
            extra["counts"] = days.to_dict("records")
            if errors.empty:
                raise ValueError(
                    "No days available after the capacity check. "
                    + str(days.status.value_counts().to_dict())
                )
        errors["sample"] = "local"
        _write(errors, args.output)
        return dict(
            pricing_scores=comparisons(errors, block=args.block).to_dict("records"),
            coverage=coverage.to_dict("records"),
            **extra,
        )
    raise ValueError("Unknown command")


def parser():
    root = argparse.ArgumentParser(prog="spx-vix", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    def add(name, help_text):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--json", action="store_true", help="Write a full JSON report to standard output"
        )
        return cmd

    add("verify", "Check an exact two-model example and the numerical payoff limits")
    demo = add("demo", "Run one deterministic generated example")
    demo.add_argument(
        "--learn", action="store_true", help="Train a small correction on earlier synthetic dates"
    )
    example = add("example", "Write a generated options and futures panel in a new folder")
    example.add_argument("directory", type=Path)
    capture = add("capture", "Download one current static exchange file and prior Treasury rates")
    capture.add_argument("directory", type=Path)
    capture.add_argument("--date", required=True)
    capture.add_argument("--kind", choices=("regular", "month", "late"), default="regular")
    check = add("check-capture", "Check local capture hashes and reconstruct the panel offline")
    check.add_argument("directory", type=Path)
    convert = add("convert", "Read actual bids and asks from a local Cboe marking file")
    convert.add_argument("mark", type=Path)
    convert.add_argument("rates", type=Path, help="US Treasury daily yield curve CSV")
    convert.add_argument("output", type=Path)
    convert.add_argument("--late", action="store_true", help="Use the 16:15 New York file")
    training = add("train", "Fit strike corrections and save weights in a new directory")
    training.add_argument("--through", required=True)
    training.add_argument("--blocks", action="store_true")
    training.add_argument(
        "--iterations", type=int, help="Override default tree counts for smoke tests"
    )
    book = add("book", "Price a signed portfolio and apply joint SPX and VIX stresses")
    book.add_argument("options", type=Path)
    book.add_argument("positions", type=Path, help="CSV with product, quantity, strike and barrier")
    book.add_argument("--date", required=True)
    book.add_argument("--expiry", help="VIX monthly expiry")
    book.add_argument(
        "--since", help="Explain the change in mark from this earlier session without rolling"
    )
    book.add_argument(
        "--earlier-options", type=Path, help="Earlier option CSV for --since if separate"
    )
    book.add_argument("--rho", type=float, default=-0.72)
    book.add_argument("--equity", type=float, default=0.05, help="Absolute proportional SPX move")
    book.add_argument("--vol", type=float, default=1.0, help="Absolute VIX forward move in points")
    quote = add("quote", "Withhold requested strikes and fit the monthly joint law")
    quote.add_argument(
        "--run", type=int, choices=(1, 3), default=1, help="Training gap size for --peers"
    )
    quote.add_argument("--spx", nargs="+", type=float, default=())
    quote.add_argument("--vix", nargs="+", type=float, default=())
    quote.add_argument("--strike", type=float, default=25.0, help="VIX strike of the joint payoff")
    quote.add_argument(
        "--trigger", type=float, default=0.95, help="SPX trigger relative to the early forward"
    )
    quote.add_argument("--rho", type=float, default=-0.72, help="Joint prior correlation")
    quote.add_argument("--reference", action="store_true", help="Disable the structured solver")
    score = add("score", "Run a paired five-fold hidden quote comparison")
    score.add_argument(
        "--liquid-lots",
        type=int,
        choices=range(1, 26),
        metavar="N",
        help="After pricing, require tight spreads and turnover for 1-25 lots",
    )
    walk = add("walk", "Refit from earlier quotes and test each later monthly pair")
    walk.add_argument(
        "files", nargs="+", type=Path, help="One paired panel or several non-overlapping files"
    )
    walk.add_argument("--iterations", type=int, help="Shorten a smoke test")
    for cmd in (walk, score):
        cmd.add_argument("--first", required=True)
        cmd.add_argument("--last")
        cmd.add_argument("--run", type=int, choices=(1, 3), default=1)
        cmd.add_argument("--output", type=Path, help="A new CSV for daily errors")
    evidence = add("evidence", "Recompute comparisons from date-level aggregate errors")
    evidence.add_argument("directory", type=Path)
    evidence.add_argument(
        "--influence",
        action="store_true",
        help="Show how much removing a single date changes the result",
    )
    evidence.add_argument(
        "--sample", nargs="+", help="Display selected samples after checking all four tables"
    )
    hedge = add("hedge", "Propose an initial hedge for an existing client position")
    hedge.add_argument("--mode", choices=RULES, default="Full")
    hedge.add_argument(
        "--positions", type=Path, help="Existing signed hedge positions in a name,lots CSV"
    )
    hedge.add_argument(
        "--paid",
        type=float,
        default=0.0,
        help="Nonnegative carried cash charges in USD at this mark",
    )
    hedge.add_argument(
        "--stage", type=Path, help="Save a new proposal receipt and an option fill template"
    )
    after = add("after-fills", "Revise the futures proposal after option executions")
    after.add_argument("options", type=Path)
    after.add_argument("futures", type=Path)
    after.add_argument("stage", type=Path, help="Directory created by hedge --stage")
    source = after.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--fills",
        type=Path,
        help="Completed option report with signed quantities and actual prices",
    )
    source.add_argument(
        "--fraction", type=float, help="Hypothetical option execution fraction from zero to one"
    )
    after.add_argument("--orders", type=Path, help="Write revised futures proposals to a new CSV")
    replay = add("replay", "Compare the four policies on the same fixed book")
    replay.add_argument("--delay", type=int, choices=(0, 1), default=0)
    batch = add("batch", "Schedule non-overlapping books from multi-expiry histories")
    batch.add_argument("options", type=Path)
    batch.add_argument("futures", type=Path, help="Long form with date, asset, expiry, px, volume")
    batch.add_argument("--first", required=True)
    batch.add_argument("--last")
    batch.add_argument("--warmup", type=int, default=252)
    batch.add_argument("--minimum", type=int, default=60)
    batch.add_argument("--step", type=int, default=10)
    batch.add_argument("--puts", type=int, default=-30)
    batch.add_argument("--calls", type=int, default=-120)
    batch.add_argument("--delta", type=float, default=0.30, help="Target absolute client delta")
    batch.add_argument(
        "--stress", action="store_true", help="Also test smaller caps, worse liquidity and a delay"
    )
    batch.add_argument(
        "--controls",
        action="store_true",
        help="Run six rules with protected, impact, diversified or committed. With --stress, test contingent orders where applicable.",
    )
    batch.add_argument("--futures-only", action="store_true")
    batch.add_argument(
        "--directory", type=Path, help="Save book results and coverage in a new folder"
    )
    for cmd in (demo, hedge, replay, batch):
        cmd.add_argument(
            "--policy",
            choices=tuple(POLICIES),
            default="base",
            help="Choose protected risk, order-specific impact, diversified strikes (committed disables feedback), simultaneous orders or reactive futures",
        )
    for cmd in (batch, evidence):
        cmd.add_argument(
            "--cost-scale",
            type=float,
            nargs="+",
            help="Revalue recorded fills at each multiple of all cash charges",
        )
    for cmd in (score, evidence, walk, batch):
        cmd.add_argument("--block", type=int, default=10, help="Paired bootstrap block length")
    for cmd in (demo, quote, book):
        cmd.add_argument(
            "--bounds",
            action="store_true",
            help="Compute payoff bounds with all three fitted marginal distributions fixed",
        )
    for cmd in (demo, quote, book):
        cmd.add_argument(
            "--market-bounds",
            choices=("listed", "proxy", "both"),
            help="Vary marginal prices within quote bands. Proxy adds an interpolated early SPX smile.",
        )
        cmd.add_argument(
            "--explain",
            action="store_true",
            help="Identify which quote boundaries support the market limits",
        )
        cmd.add_argument(
            "--refine",
            action="store_true",
            help="Add constrained strikes, payoff kinks and both sides of SPX triggers to market bounds",
        )
    for cmd in (quote, score):
        cmd.add_argument(
            "--expiry", help="VIX expiry. Defaults to the eligible monthly pair nearest 30 days"
        )
        source = cmd.add_mutually_exclusive_group()
        source.add_argument(
            "--models", type=Path, help="Trusted correction folder, trained on earlier dates"
        )
        source.add_argument(
            "--peers",
            action="store_true",
            help="Fit from other expiries at this close. Without either option use tick-rounded IV.",
        )
    for cmd in (quote, convert, hedge, replay):
        cmd.add_argument("--date", required=True)
    for cmd in (quote, score, training, hedge, replay):
        cmd.add_argument("options", type=Path, help="Local paired quote CSV")
    training.add_argument("directory", type=Path)
    for cmd in (hedge, replay):
        cmd.add_argument("futures", type=Path)
        cmd.add_argument("--spx", type=float, required=True, help="SPX put strike")
        cmd.add_argument("--vix", type=float, required=True, help="VIX call strike")
        cmd.add_argument("--puts", type=int, default=-30)
        cmd.add_argument("--calls", type=int, default=-120)
        cmd.add_argument("--horizon", type=int, choices=range(1, 6), default=5)
        cmd.add_argument("--clip", type=int, choices=(10, 25), default=25)
        cmd.add_argument("--participation", type=float, default=1.0)
        cmd.add_argument("--cost", type=float, default=1.0)
        cmd.add_argument(
            "--minimum",
            type=int,
            default=60,
            help="Minimum completed return observations, at least five",
        )
        cmd.add_argument("--futures-only", action="store_true")
        cmd.add_argument(
            "--orders", type=Path, help="Save a new CSV with orders and any simulated fills"
        )
    return root


def main(argv=None):
    cmd = parser()
    args = cmd.parse_args(argv)
    try:
        with threadpool_limits(limits=1):
            report = _plain(run(args))
            if hasattr(args, "policy"):
                report["policy"] = args.policy
        if args.json:
            print(json.dumps(report, allow_nan=False, indent=2))
        else:
            _show(report)
    except (ValueError, KeyError, ArithmeticError, RuntimeError, OSError, ImportError) as exc:
        cmd.error(str(exc))


if __name__ == "__main__":
    main()
