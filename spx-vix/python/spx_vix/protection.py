"""Control exposure to option curvature and to delayed liquidation.

The additional stress asks what happens if each sleeve must hedge itself
until its option expiry. The execution rule can react to its own fills. It
never sees current futures volume or unrequested option turnover.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ndtr

from .execution import decide, lagged, limits
from .history import FEES, ROOTS, pnl, shocks
from .ledger import execute


def payoff_covariance(f, total_vol, strikes, signs, slopes):
    """Covariance of piecewise linear terminal values under one Black marginal.

    R has mean one with log standard deviation total_vol. A call is
    slope * (R-K/F)+. A put is slope * (K/F-R)+. A future is slope * R
    up to an irrelevant additive constant. Use sign zero for a future.
    Integrate each segment separately, using survival probabilities in
    the right tail. The 0th, 1st and 2nd truncated moments suffice.
    """
    k, cp, scale = (np.asarray(x, float) for x in (strikes, signs, slopes))
    s = float(total_vol)
    if not (
        np.isfinite([f, s]).all()
        and f > 0
        and 0 < s < 4.0
        and k.ndim == 1
        and len(k) > 0
        and cp.shape == k.shape == scale.shape
        and np.isfinite([k, cp, scale]).all()
        and (scale > 0).all()
        and np.isin(cp, [-1, 0, 1]).all()
        and (k[cp != 0] > 0).all()
        and (k[cp == 0] == 0).all()
    ):
        raise ValueError("Invalid common lognormal marginal")
    knots = np.unique(k[cp != 0] / f)
    cuts = np.r_[-np.inf, np.log(knots), np.inf]
    moments = []
    for n in range(3):
        z = (cuts + (0.5 - n) * s * s) / s
        a, b = z[:-1], z[1:]
        prob = np.where(a > 0, ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))
        moments.append(prob * np.exp(0.5 * n * (n - 1) * s * s))
    p, m, q = moments
    # Determine exercise without choosing an arbitrary point beyond the last knot.
    pos = np.searchsorted(knots, k / f)
    calls = np.arange(len(p))[:, None] > pos
    itm = np.where(cp == 0, True, np.where(cp > 0, calls, ~calls))
    a = itm * np.where(cp == 0, 1.0, cp) * scale
    b = -a * (k / f)
    mean = m @ a + p @ b
    b = b - mean
    cov = (a.T * q) @ a + (a.T * m) @ b + (b.T * m) @ a + (b.T * p) @ b
    return (cov + cov.T) * 0.5


def terminal(day, legs):
    """Daily equivalent of separate static hedge variances through expiry.

    The option and same-market future share a proportional forward shock
    in this stress only. Actual cash and historical shocks retain basis risk.
    No equity-volatility offset is assumed in the extra term.
    """
    a = np.zeros((len(legs), len(legs)))
    for root, future, cp in zip(ROOTS, ("ES", "VX"), (-1, 1), strict=True):
        c = day.curves[root]
        ids = [j for j, x in enumerate(legs) if x.root in (root, future)]
        if not ids:
            continue
        items = [legs[j] for j in ids]
        var = payoff_covariance(
            c.f,
            c.atm * np.sqrt(c.t),
            [x.strike for x in items],
            [0 if x.future else cp for x in items],
            [x.value if x.future else c.df * c.f * 100 for x in items],
        )
        a[np.ix_(ids, ids)] = var / max(1.0, 252.0 * c.t)
    return a


def future_request(days, i, exposure, held, setting, minimum, mode, ticks=0.0):
    """A single ES/VX adjustment conditional on observed option holdings.

    Exposure includes the client only while the mandate is active. Charge
    round trips, restrict to whole contracts and use preceding volumes.
    """
    day = days[i]
    keys = day.futures
    old = np.array([held.get(k, 0) for k in keys], int)
    # Do not use day.get(k).volume or an impact estimate backed out of a fill.
    cap = np.quantile(lagged(days, i, keys), 0.25, axis=0)
    names = [replace(day.get(k), volume=amount) for k, amount in zip(keys, cap, strict=True)]
    trade = np.array([leg.capacity(setting) for leg in names])
    lo, hi = limits(old, trade, trade)
    active = sorted(k for k, n in exposure.items() if n)
    if not active:
        return {k: -int(v) for k, v in zip(keys, old, strict=True) if v}
    if any(k[0] not in ROOTS for k in active):
        raise ValueError("Only option inventory may enter the residual risk")
    hist = shocks(days, i, minimum)
    full, smile = pnl(day, hist, [*active, *keys])
    moves = full if mode == "Full" else smile
    left = moves[:, :-2] @ np.array([exposure[k] for k in active])
    futures = moves[:, -2:]
    g = (futures.T * hist.weight) @ futures
    b = futures.T @ (hist.weight * left)
    lots = np.stack(
        np.meshgrid(
            *(np.arange(low, high + 1) for low, high in zip(lo, hi, strict=True)), indexing="ij"
        ),
        axis=-1,
    ).reshape(-1, 2)
    turnover = np.abs(lots - old)
    width = np.array([leg.cash_spread for leg in names])
    fee = np.array([FEES[leg.root] for leg in names])
    start = turnover @ (width * (1 + 2 * ticks) + fee)
    impact = 0.4 * (turnover * np.sqrt(turnover / np.maximum(trade, 1))) @ width
    later = np.abs(lots) @ (width * 1.4 + fee)
    penalties = (setting.cost * (start + impact + later)) ** 2
    risk = np.sum((lots @ g + 2 * b) * lots, axis=1)
    best = lots[np.argmin(risk + penalties)]
    return {k: int(n) for k, n in zip(keys, best - old, strict=True) if n}


def _executed(day, orders, held, client, qty, setting, phase, ticks):
    post, rows = execute(day, day.date, orders, held, client, qty, setting)
    for row in rows:
        row["phase"] = phase
        extra = (
            ticks
            * setting.cost
            * abs(row["filled"])
            * 2
            * day.get(next(k for k in day.futures if k[0] == row["root"])).cash_spread
        )
        row["impact"] += extra
        row["slippage"] = extra
    return post, rows


@dataclass(frozen=True)
class Protection:
    """Optional risk policy. Keep the old four-policy replay as the default.

    Exit backup is off in the delayed scenario and at the last permitted
    exit. A replacement future is subject to the same fill cap and fees.
    Entry feedback is optional and only follows an observed option shortfall.
    """

    weight: float = 0.5
    respond: bool = True
    ticks: float = 1.0
    stress_smile: bool = True
    cover: bool = True
    impact: bool = False
    diversify: bool = False

    def __post_init__(self):
        if not 0 <= self.weight <= 1 or not np.isfinite(self.ticks) or self.ticks < 0:
            raise ValueError("Use a stress weight between zero and one, and nonnegative slippage")

    def moment(self, day, legs, mat, mode):
        if self.weight and (mode == "Full" or (self.stress_smile and mode == "Matched smile")):
            return (1 - self.weight) * mat + self.weight * terminal(day, legs)
        return mat

    def decide(self, *args, **kwargs):
        return decide(
            *args, **kwargs, moment=self.moment, impact=self.impact, diversify=self.diversify
        )

    def enter(self, days, i, choice, held, client, qty, setting, minimum, mode):
        day = days[i]
        orders = choice.changes
        if not self.respond:
            return execute(day, day.date, orders, held, client, qty, setting)
        options = {k: n for k, n in orders.items() if k[0] in ROOTS}
        post, rows = execute(day, day.date, options, held, client, qty, setting)
        requested = {k: n for k, n in orders.items() if k[0] not in ROOTS}
        missed = any(r["filled"] != r["requested"] for r in rows)
        if missed:
            exposure = {k: n for k, n in post.items() if k[0] in ROOTS}
            exposure.update(dict(zip(client, qty, strict=True)))
            requested = future_request(days, i, exposure, post, setting, minimum, mode, self.ticks)
        post, fills = _executed(
            day,
            requested,
            post,
            client,
            qty,
            setting,
            "contingent" if missed else "hedge",
            self.ticks if missed else 0.0,
        )
        return post, rows + fills

    def unwind(self, days, i, held, client, qty, setting, minimum, mode):
        day = days[i]
        if not self.cover:
            return execute(
                day, day.date, {k: -n for k, n in held.items()}, held, client, qty, setting, True
            )
        options = {k: -n for k, n in held.items() if k[0] in ROOTS}
        post, rows = execute(day, day.date, options, held, client, qty, setting)
        for r in rows:
            r["phase"] = "exit"
        residual = {k: n for k, n in post.items() if k[0] in ROOTS}
        requests = future_request(days, i, residual, post, setting, minimum, mode, self.ticks)
        post, fills = _executed(
            day,
            requests,
            post,
            client,
            qty,
            setting,
            "cover" if residual else "exit",
            self.ticks if residual else 0.0,
        )
        return post, rows + fills


POLICIES = {
    "base": None,
    "protected": Protection(),
    "impact": Protection(impact=True),
    "diversified": Protection(impact=True, diversify=True),
    "committed": Protection(impact=True, diversify=True, respond=False, cover=False),
    "simultaneous": Protection(respond=False, cover=False),
    "reactive": Protection(weight=0),
}
