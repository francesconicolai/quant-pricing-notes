"""Select fixed books from a multi-expiry panel, with one audit row per scheduled start."""

from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .execution import RULES, Limits
from .history import _ReplayWindow, _surface
from .ledger import simulate
from .market import numeric, session, validate_dates
from .protection import POLICIES

DELIVERIES = ["date", "asset", "expiry", "px", "volume"]
CASES = {
    "base": Limits(),
    "thin": Limits(cost=2.0, fraction=0.5),
    "late": Limits(delay=1),
    "small": Limits(clip=10),
}


STUDY_CASES = (*CASES, "simultaneous", "extra_tick")
STUDY_RULES = (*RULES, "Cost smile", "Historical")


def _spec(tag, mode, policy):
    """Hold the fill rules fixed when removing the terminal variance."""
    if tag == "simultaneous":
        policy = replace(policy, respond=False, cover=False)
    elif tag == "extra_tick":
        policy = replace(policy, ticks=2)
    if mode in ("Cost smile", "Historical"):
        policy = replace(policy, weight=0.0)
        mode = "Matched smile" if mode == "Cost smile" else "Full"
    return mode, CASES.get(tag, CASES["base"]), policy


def contracts(frame):
    if frame.empty or not set(DELIVERIES) <= set(frame):
        raise ValueError(f"Supply listed monthly VX and quarterly ES futures with {DELIVERIES}")
    a = frame[DELIVERIES].copy()
    validate_dates(a, ["date", "expiry"])
    numeric(a, ["px", "volume"])
    if (
        a.duplicated(["date", "asset", "expiry"]).any()
        or not a.asset.isin(["ES", "VX"]).all()
        or (a.expiry <= a.date).any()
        or (a.px <= 0).any()
        or (a.volume < 0).any()
        or (a.volume % 1 != 0).any()
    ):
        raise ValueError("Duplicate or invalid futures series")
    return a.sort_values(["date", "asset", "expiry"])


def customer(day, target=0.30):
    """Select liquid, out-of-the-money client terms using contemporaneous quotes only."""
    chosen = []
    for root, cp in (("SPX", -1), ("VIX", 1)):
        f = day.curves[root].f
        candidates = [
            x
            for x in day.records.values()
            if x.root == root
            and not x.mark_only
            and cp * (x.strike - f) >= 0
            and abs(abs(x.delta) - target) <= 0.10
            and 2 * x.half <= 0.5 * x.mid
        ]
        if not candidates:
            raise ValueError(f"No eligible client {root} option")
        chosen.append(
            min(candidates, key=lambda x: (abs(abs(x.delta) - target), x.half, x.strike)).strike
        )
    return tuple(chosen)


class History:
    """A rolling history with an exact-series window around each client start.

    Use up to ten preceding sessions in the exact pair. Require five.
    Only a missing listing before that history can shorten it. The holding
    and exit deliveries never roll. Older shocks use the nearest eligible pair on
    each earlier day. Transitions across a roll are excluded in shocks().
    """

    def __init__(self, panel, listed):
        if (panel.minute != 960).any():
            raise ValueError("Use regular closes only")
        f = contracts(listed)
        self.groups = panel.groupby("date", sort=True).indices
        self.calendar = list(self.groups)
        if set(self.calendar) != set(f.date):
            raise ValueError("Options and futures calendars differ")
        self.options = panel
        self.prices = {
            d: {(row.asset, row.expiry): row for row in g.itertuples()}
            for d, g in f.groupby("date")
        }
        self.pick = lru_cache(maxsize=640)(self._pick)
        self.snapshot = lru_cache(maxsize=360)(self._lookup)

    def _pick(self, d):
        terms = self.prices[d]
        options = self.options.iloc[self.groups[d]]
        expiries = set(zip(options.ticker, options.exdate))
        vx = [
            e
            for root, e in terms
            if root == "VX"
            and e.weekday() == 2
            and 21 <= (e - d).days <= 90
            and ("VIX", e) in expiries
            and ("SPX", e + pd.Timedelta(days=30)) in expiries
        ]
        es = [e for root, e in terms if root == "ES" and (e - d).days >= 21]
        if not vx or not es:
            raise ValueError("Missing linked expiry or eligible ES")
        return min(es), min(vx, key=lambda e: (abs((e - d).days - 45), e))

    def _lookup(self, d, es, vx):
        available = self.prices[d]
        if ("ES", es) not in available or ("VX", vx) not in available:
            raise ValueError(f"Missing delivery on {d.date()}")
        x = available["ES", es]
        v = available["VX", vx]
        row = SimpleNamespace(
            date=d,
            es_expiry=es,
            vx_expiry=vx,
            es=x.px,
            vx=v.px,
            es_volume=x.volume,
            vx_volume=v.volume,
        )
        return _surface(self.options.iloc[self.groups[d]], row)

    def window(self, i, warmup=252, target=0.30, h=5):
        if (
            not 10 <= warmup <= 756
            or i < warmup
            or h not in range(1, 6)
            or i + h + 4 >= len(self.calendar)
        ):
            raise ValueError("Incomplete history or exit window")
        if not np.isfinite(target) or not 0.10 <= target <= 0.50:
            raise ValueError("Use an absolute client delta between 0.10 and 0.50")
        d = self.calendar[i]
        es, vx = self.pick(d)
        entry = self.snapshot(d, es, vx)
        put, call = customer(entry, target)
        # When the fixed SPX series has not started trading yet, an
        # earlier listed pair supplies the shock history. The missing
        # contracts still contribute zero to the ten-session volume sample.
        first = i - 10
        while first < i:
            past = self.calendar[first]
            q = self.options.iloc[self.groups[past]]
            if (q.ticker.eq("SPX") & q.exdate.eq(vx + pd.Timedelta(days=30))).any() and (
                q.ticker.eq("VIX") & q.exdate.eq(vx)
            ).any():
                break
            first += 1
        if i - first < 5:
            raise ValueError("Fewer than five previous observations of the linked pair")
        earlier = [self.snapshot(t, *self.pick(t)) for t in self.calendar[i - warmup : first]]
        fixed = [self.snapshot(t, es, vx) for t in self.calendar[first : i + h + 5]]
        return earlier + fixed, put, call


def evaluate(
    history,
    indices,
    qty=(-30, -120),
    cases=("base",),
    warmup=252,
    minimum=60,
    target=0.30,
    h=5,
    options=True,
    policy=None,
    controls=False,
):
    """Every policy must finish before any result contributes to a comparison."""
    if controls and policy not in (
        POLICIES["protected"],
        POLICIES["impact"],
        POLICIES["diversified"],
        POLICIES["committed"],
    ):
        raise ValueError(
            "Additional controls require the protected, impact, diversified or committed policy"
        )
    modes = STUDY_RULES if controls else RULES
    allowed = STUDY_CASES if controls and policy != POLICIES["committed"] else CASES
    rows = []
    checks = []
    indices = list(indices)
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(i < 0 or i >= len(history.calendar) for i in indices)
    ):
        raise ValueError("Supply unique scheduled session indices")
    if (
        not cases
        or len(set(cases)) != len(cases)
        or not set(cases) <= set(allowed)
        or not 5 <= minimum <= warmup <= 756
        or warmup < 10
        or len(qty) != 2
        or not np.isfinite(qty).all()
        or (np.array(qty) % 1 != 0).any()
        or not any(qty)
        or not 0.1 <= target <= 0.5
        or h not in range(1, 6)
    ):
        raise ValueError("Check the evaluation parameters")
    with threadpool_limits(limits=1):
        for i in sorted(indices):
            d = history.calendar[i]
            label = dict(date=str(d.date()))
            try:
                days, put, call = history.window(i, warmup, target, h)
            except ValueError as exc:
                checks.extend(
                    dict(**label, case=tag, status="unavailable", reason=str(exc)) for tag in cases
                )
                continue
            days = _ReplayWindow(days)
            for tag in cases:
                info = dict(
                    **label, case=tag, put=put, call=call, vx_expiry=str(days[warmup].e.date())
                )
                bundle = []
                try:
                    for mode in modes:
                        strategy, setting, treatment = _spec(tag, mode, policy)
                        result = simulate(
                            days,
                            warmup,
                            put,
                            call,
                            qty,
                            h,
                            strategy,
                            setting,
                            minimum,
                            options,
                            policy=treatment,
                        )
                        row = {**info, **result.summary, "mode": mode}
                        for phase in ("contingent", "cover"):
                            row[phase] = sum(
                                abs(r["filled"]) for r in result.orders if r["phase"] == phase
                            )
                        row["extra"] = sum(r.get("slippage", 0.0) for r in result.orders)
                        bundle.append(row)
                except (ArithmeticError, ValueError, RuntimeError) as exc:
                    checks.append(dict(**info, status="failed", reason=str(exc), policy=mode))
                else:
                    checks.append(dict(**info, status="ok", reason=""))
                    rows.extend(bundle)
    return pd.DataFrame(rows), pd.DataFrame(checks)


def starts(history, first, last=None, step=10, h=5):
    if not isinstance(step, int) or step < h + 5:
        raise ValueError("Starts must leave room for the holding period and five exit observations")
    dates = history.calendar
    selected = [
        i
        for i, d in enumerate(dates)
        if d >= session(first) and (last is None or d <= session(last)) and i + h + 4 < len(dates)
    ]
    return selected[::step]
