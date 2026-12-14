"""Paired date-level diagnostics. Individual strikes are never independent dates."""

import numpy as np
import pandas as pd

from .engine import fit, hide
from .execution import RULES, Limits
from .ledger import simulate
from .market import session

PRICE_MODELS = [
    "linear_iv",
    "limited_iv",
    "rounded_iv",
    "pchip_iv",
    "quadratic_iv",
    "rounded_cubic",
    "raw",
    "standalone",
    "model",
]


def compare(a, b, power=1, block=10, reps=4000, seed=177):
    """Percent error reduction. Circular blocks keep strategies and neighboring dates together."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or not len(a)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or power not in (1, 2)
        or not isinstance(block, int)
        or block < 1
        or not isinstance(reps, int)
        or reps <= 0
    ):
        raise ValueError("Use aligned finite losses and a positive block length")
    n = len(a)
    x, y = np.abs(a) ** power, np.abs(b) ** power
    model = x.mean() ** (1 / power)
    baseline = y.mean() ** (1 / power)
    result = dict(
        n=n,
        model=model,
        baseline=baseline,
        gain=None if baseline == 0 else 100 * (1 - model / baseline),
        wins=int((x < y).sum()),
        block=block,
        lo=None,
        hi=None,
        clear=False,
    )
    if n < max(30, 10 * block) or baseline == 0:
        return result
    rng = np.random.default_rng(seed)
    scores = []
    # Limit the temporary array for a large panel.
    for offset in range(0, reps, 128):
        count = min(128, reps - offset)
        starts = rng.integers(0, n, (count, (n + block - 1) // block))
        idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(count, -1)[:, :n]
        sums = y[idx].sum(axis=1)
        if (sums == 0).any():
            return result
        scores.extend(100 * (1 - (x[idx].sum(axis=1) / sums) ** (1 / power)))
    lo, hi = np.quantile(scores, [0.025, 0.975])
    result.update(lo=lo, hi=hi, clear=bool(lo > 0 and result["gain"] >= 5))
    return result


def price_errors(
    panel,
    models=None,
    expiry=None,
    run=1,
    first=None,
    last=None,
    fast=True,
    peers=False,
    *,
    liquid_lots=None,
):
    """Five disjoint folds on each requested day. A failed date stops the comparison."""
    if run not in (1, 3):
        raise ValueError("Hide either one strike or a run of three")
    data = panel
    if first is not None:
        data = data.loc[data.date >= session(first)]
    if last is not None:
        data = data.loc[data.date <= session(last)]
    if data.empty:
        raise ValueError("No requested observation")
    if peers and models is not None:
        raise ValueError("Choose either saved models or same-session expiries")
    if models and data.date.min() <= models.through:
        raise ValueError("Cannot test on training dates")
    rows = []
    coverage = []
    turnover = None
    if liquid_lots is not None:
        from .liquidity import Turnover

        turnover = Turnover.from_panel(panel)
    for d, day in data.groupby("date"):
        fitted = models
        if peers:
            from .peers import train

            fitted = train(day, expiry, run)
        parts = []
        for fold in range(5):
            req, n = hide(day, expiry, fold, run)
            priced = fit(req, fitted, fast=fast)
            quotes = priced.prices
            coverage.append(
                dict(
                    date=d,
                    fold=fold,
                    expiry=req.w.expiry,
                    wings=n,
                    inside=len(quotes),
                    scored=int(quotes.scored.sum()),
                    method=priced.method,
                    **(
                        {a.lower() + "_examples": m.rows for a, m in fitted.models.items()}
                        if peers
                        else {}
                    ),
                )
            )
            parts.append(quotes[quotes.scored])
        scored = pd.concat(parts, ignore_index=True)
        if scored.duplicated(["asset", "strike"]).any() or set(scored.asset) != {"SPX", "VIX"}:
            raise ArithmeticError("Need both markets and one prediction per test strike")
        if turnover is not None:
            expiry_date = coverage[-1]["expiry"]
            if any(r["expiry"] != expiry_date for r in coverage[-5:]):
                raise ArithmeticError("Different option pair selected across masks")
            scored, counts = turnover.filter(scored, d, expiry_date, liquid_lots)
            for row in coverage[-5:]:
                row.update(counts)
            if scored.empty:
                continue
        for k, g in scored.groupby("asset"):
            errors = g[PRICE_MODELS].sub(g.withheld_mid, axis=0).abs()
            if not np.isfinite(errors.to_numpy()).all():
                raise ArithmeticError("Unusable or unpaired estimate")
            half = (g.ask - g.bid) * 0.5
            extra = {"mean_half": float(half.mean())}
            for label in ("model", "linear_iv", "rounded_iv", "rounded_cubic"):
                e = errors[label]
                outside = (e - half).clip(lower=0.0)
                extra[label + "_outside"] = float(outside.mean())
                extra[label + "_inside"] = float((outside <= 1e-7).mean())
                extra[label + "_p95"] = float(e.quantile(0.95))
            rows.append(
                dict(
                    date=d,
                    asset=k,
                    **extra,
                    count=len(g),
                    **errors.mean().to_dict(),
                    inside=float((errors.model <= 0.5 * (g.ask - g.bid) + 1e-7).mean()),
                    repaired=int((g.widening > 0).sum()),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def hedge_errors(days, starts, put, call, qty, h=5, setting=Limits(), minimum=60, options=True):
    """Same start, expiry, client, size and fill rules for every competitor."""
    index = {day.date: i for i, day in enumerate(days)}
    if not len(starts) or len({session(d) for d in starts}) != len(starts):
        raise ValueError("Select unique test dates")
    rows = []
    audits = []
    for d in sorted(map(session, starts)):
        if d not in index:
            raise ValueError(f"No start for {d.date()}")
        row = dict(date=d)
        for mode in RULES:
            run = simulate(days, index[d], put, call, qty, h, mode, setting, minimum, options)
            info = run.summary
            label = mode.lower().replace(" ", "_")
            row[label] = info["net_at_end"]
            row[label + "_cost"] = info["costs_at_end"]
            row[label + "_open"] = info["residual"]
            audits.append(info)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(audits)


def comparisons(frame, hedges=False, block=10):
    rows = []
    group = ["sample"] + ([] if hedges else ["asset"])
    candidate = "full" if hedges else "model"
    others = (
        ("smile", "matched_smile", "delta", "cost_smile", "historical")
        if hedges
        else (
            "linear_iv",
            "rounded_iv",
            "limited_iv",
            "pchip_iv",
            "quadratic_iv",
            "rounded_cubic",
            "same_close",
            "raw",
            "standalone",
        )
    )
    for key, g in frame.groupby(group):
        g = g.sort_values("date")
        if g.date.duplicated().any():
            raise ValueError("Dates must be unique within a sample")
        for name in others:
            if name not in g or g[name].isna().all():
                continue
            row = dict(zip(group, key, strict=True))
            if not hedges:
                row["contracts"] = int(g["count"].sum())
            row.update(control=name, **compare(g[candidate], g[name], 2 if hedges else 1, block))
            rows.append(row)
    if not rows:
        raise ValueError("Missing comparison series")
    return pd.DataFrame(rows)


def walk_forward(panel, first, last=None, run=1, iterations=None):
    """Refit from all strictly earlier dates, then mask the nearest monthly pair.

    Accept one clock per session. Do not use multiple copies of a close to
    increase the number of test sessions. The optional tree count is intended
    for quick code checks.
    """
    from .learning import train

    labels = []
    coverage = []
    for date in sorted(panel.date.drop_duplicates()):
        if date < session(first) or (last is not None and date > session(last)):
            continue
        prior = panel[panel.date < date]
        if prior.empty:
            raise ValueError("Need an earlier training session for every test date")
        models = train(prior, prior.date.max(), blocks=run == 3, iterations=iterations, threads=1)
        day = panel[panel.date == date]
        daily, folds = price_errors(day, models, run=run)
        labels.append(
            daily.assign(
                through=models.through,
                training_dates=prior.date.nunique(),
                training_rows=daily.asset.map(models.examples),
                run=run,
            )
        )
        coverage.append(folds.assign(through=models.through, run=run))
    if not labels:
        raise ValueError("No requested evaluation dates")
    return pd.concat(labels, ignore_index=True), pd.concat(coverage, ignore_index=True)
