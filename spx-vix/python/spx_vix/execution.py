"""Order sizing from a continuous relaxation and whole-lot local search.

Two client legs come first in each moment matrix. Hedging with either client
contract is prohibited. Expected partial fills enter the first interval.
The ledger separately rations the actual orders against realized turnover.
"""

from dataclasses import dataclass, replace

import clarabel
import numpy as np
from scipy import sparse as sp

from .history import CLIPS, FEES, PART, Instrument, Key

RULES = ("Full", "Smile", "Matched smile", "Delta")


@dataclass(frozen=True)
class Limits:
    clip: int = 25
    fraction: float = 1.0
    cost: float = 1.0
    delay: int = 0

    def __post_init__(self):
        if (
            self.clip not in CLIPS
            or not 0 < self.fraction <= 1
            or not np.isfinite(self.cost)
            or self.cost < 0
            or self.delay not in (0, 1)
        ):
            raise ValueError(
                "Use 10 or 25 lot clips, a participation multiplier in (0,1], nonnegative cost and zero or one session delay"
            )


@dataclass
class Menu:
    legs: list[Instrument]
    active: set[Key]


def limits(previous, entry, market):
    """Constrain net order size and prevent new exposure beyond the entry cap."""
    old = np.asarray(previous, dtype=int)
    entry, market = np.asarray(entry, dtype=int), np.asarray(market, dtype=int)
    lower = np.maximum(old - market, np.minimum(-entry, old))
    upper = np.minimum(old + market, np.maximum(entry, old))
    if (lower > upper).any() or (lower > old).any() or (upper < old).any():
        raise ValueError("Empty position bounds")
    return lower, upper


@dataclass
class OrderSet:
    old: np.ndarray
    low: np.ndarray
    high: np.ndarray
    entry: np.ndarray
    trade: np.ndarray
    budgets: np.ndarray
    index: np.ndarray
    charge: np.ndarray


def restrictions(fr, qty, held, setting):
    names = fr.legs[2:]
    old = np.array([held.get(x.key, 0) for x in names])
    if set(held) - {x.key for x in names}:
        raise ValueError("Unknown held instrument")
    if np.any(old % 1) or len(qty) != 2 or not np.isfinite(qty).all() or np.any(np.array(qty) % 1):
        raise ValueError("Use whole signed quantities")
    entry = np.array([x.capacity(setting) if x.key in fr.active else 0 for x in names])
    trade = np.array([x.capacity(setting) for x in names])
    low, high = limits(old, entry, trade)
    group = np.array([[x.root == r for x in names] for r in ("SPX", "VIX")], int)
    # Each option sleeve may only offset its client and its total gross lots
    # cannot exceed the client's. Larger existing positions can only shrink.
    budgets = np.maximum(np.abs(qty), group @ np.abs(old)).astype(int)
    for j, n in enumerate(qty):
        idx = group[j].astype(bool)
        if n <= 0:
            low[idx] = np.maximum(low[idx], np.minimum(old[idx], 0))
        if n >= 0:
            high[idx] = np.minimum(high[idx], np.maximum(old[idx], 0))
    charges = (
        np.array([FEES[x.root] + x.cash_spread * (1 + 0.4 * np.sqrt(0.5)) for x in names])
        * setting.cost
    )
    return OrderSet(old.astype(int), low, high, entry, trade, budgets, group, charges)


def continuous(g, b, limits, c, e):
    """Minimize x'Gx + 2 b'x + (c |x - old| + e |x|)^2 with gross and local bounds."""
    old = limits.old
    n = len(old)
    if not (limits.high > limits.low).any():
        return old.copy()
    scale = max(1.0, np.sqrt(np.max(np.diag(g))))
    eye = sp.eye(n, format="csc")
    # Variables are post-trade lots, absolute turnover, absolute lots and
    # the forecast charge in scaled dollars.
    mat = sp.bmat(
        [
            [eye, None, None, None],
            [-eye, None, None, None],
            [eye, -eye, None, None],
            [-eye, -eye, None, None],
            [eye, None, -eye, None],
            [-eye, None, -eye, None],
            [None, None, sp.csc_matrix(limits.index), None],
            [
                None,
                sp.csc_matrix(c[None, :] / scale),
                sp.csc_matrix(e[None, :] / scale),
                -sp.eye(1),
            ],
        ],
        format="csc",
    )
    rhs = np.r_[limits.high, -limits.low, old, -old, np.zeros(2 * n), limits.budgets, 0.0]
    p = sp.block_diag(
        (sp.csc_matrix(2 * g / scale**2), sp.csc_matrix((2 * n, 2 * n)), sp.csc_matrix([[2.0]])),
        format="csc",
    )
    q = np.r_[2 * b / scale**2, np.full(2 * n, 1.0e-10), 0.0]
    opts = clarabel.DefaultSettings()
    opts.verbose = False
    opts.max_threads = 1
    opts.max_iter = 150
    opts.tol_gap_abs = 1.0e-8
    opts.tol_gap_rel = 1.0e-10
    sol = clarabel.DefaultSolver(
        sp.triu(p, format="csc"), q, mat, rhs, [clarabel.NonnegativeConeT(len(rhs))], opts
    ).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise ArithmeticError("Trade solve " + str(sol.status))
    return np.asarray(sol.x[:n])


def discrete(g, b, q, c, e, seed, amounts=None):
    """Round toward zero. Permit single-lot moves and exact pair swaps."""
    x = np.clip(np.trunc(seed + 1.0e-6 * np.sign(seed)).astype(int), q.low, q.high)
    n = len(x)

    def charge(y):
        if amounts is not None:
            return amounts(y).sum()
        return abs(y - q.old) @ c + abs(y) @ e

    def value(y):
        return (g @ y + 2 * b) @ y + charge(y) ** 2

    if (q.index @ abs(x) > q.budgets).any() or value(x) > value(q.old):
        x = q.old.copy()
    # Rank all legal single adjustments and pairs using objective differences.
    for _ in range(80):
        j = np.flatnonzero(np.r_[x < q.high, x > q.low])
        if not len(j):
            break
        d = np.where(j < n, 1, -1)
        j = j % n
        fee = charge(x)
        use = q.index @ abs(x)
        change = abs(x[j] + d) - abs(x[j])
        groups = q.index[:, j] * change
        if amounts is None:
            z = (abs(x[j] + d - q.old[j]) - abs(x[j] - q.old[j])) * c[j] + e[j] * change
        else:
            z = amounts(x[j] + d, j) - amounts(x[j], j)
        single = 2 * d * (g @ x + b)[j] + np.diag(g)[j] + z * (2 * fee + z)
        both = (
            single[:, None]
            + single[None, :]
            + 2 * (np.outer(d, d) * g[np.ix_(j, j)] + np.outer(z, z))
        )
        both[j[:, None] == j[None, :]] = np.inf
        feasible = q.budgets - use
        for m, room in zip(groups, feasible):
            single[m > room] = np.inf
            both[m[:, None] + m[None, :] > room] = np.inf
        i = single.argmin()
        k, other = np.unravel_index(both.argmin(), both.shape)
        if min(single[i], both[k, other]) >= -1.0e-6:
            break
        if single[i] <= both[k, other]:
            x[j[i]] += d[i]
        else:
            x[j[k]] += d[k]
            x[j[other]] += d[other]
    if (
        (x < q.low).any()
        or (x > q.high).any()
        or (q.index @ abs(x) > q.budgets).any()
        or (abs(x - q.old) > q.trade).any()
    ):
        raise ArithmeticError("Whole-lot limits violated")
    if value(x) > value(q.old) + 1.0e-5 * max(1.0, abs(value(q.old))):
        raise ArithmeticError("Feasible old holdings dominate the proposed trade")
    return x


def alternatives(volumes, names, rule, nominal):
    """Earlier days are joint shocks to turnover across all listed series.

    At the nominal clip estimate the fraction that would fill. For the
    unwinding penalty, retain the fraction still outstanding after each
    of up to four subsequent sales. A circular window keeps each starting
    day equally likely and is used only to size risk.
    """
    v = np.asarray(volumes, float)
    n = len(names)
    if v.ndim != 2 or v.shape[1] != n or len(v) == 0 or np.any(v < 0) or not np.isfinite(v).all():
        raise ValueError("Missing volume scenarios")
    live = np.array([not x.future for x in names])
    clips = np.array([CLIPS[rule.clip][x.root] for x in names])
    part = np.array([PART[x.root] for x in names])
    cap = np.minimum(clips, np.floor(v * part * rule.fraction + 1e-9))
    raw = cap / np.maximum(1.0, nominal)
    rate = np.minimum(1.0, raw)
    rate[:, ~live] = 1.0
    total = np.zeros((n, n))
    left = np.ones_like(rate)
    left[:, ~live] = 0.0
    for step in range(4):
        left = np.maximum(0.0, left - np.roll(raw, -step, axis=0))
        total += left.T @ left / len(v)
    return rate, total


def revised(m, qty, old, rate, stranded, recourse, h):
    """Expected squared error after uncertain fills plus post-expiry residual exposure.

    For each turnover state r, actual positions are r*x + (1-r)*old.
    Replace only the first of the h trading risks with this random exposure.
    Future reductions at exit can use ES and the original client VX. The
    conditional residual is risk after an ideal continuous futures hedge.
    """
    z = np.asarray(qty, float)
    h = int(h)
    if not 1 <= h <= 5 or rate.shape[1] != len(old) or m.shape != (2 + len(old),) * 2:
        raise ValueError("Mismatched dimensions or horizon")
    g = m[2:, 2:]
    b = m[2:, :2]
    if not np.any(z) or (rate < 0).any() or (rate > 1).any():
        raise ValueError("Missing exposure or invalid fill ratio")
    common = rate.T @ rate / len(rate)
    missed = (1 - rate) * old
    w = np.mean(rate * (missed @ g), axis=0)
    change = (rate.mean(axis=0)[:, None] - 1) * b + np.outer(w, z) / (z @ z)
    y = g.copy()
    if len(recourse):
        # Orthogonal projection in the risk metric, symmetric even in a thin market.
        parts = g[:, recourse]
        y -= parts @ (np.linalg.pinv(g[np.ix_(recourse, recourse)], hermitian=True) @ parts.T)
    ans = m.copy()
    ans[2:, 2:] += ((common - 1) * g + stranded * y) / h
    ans[2:, :2] += change / h
    ans[:2, 2:] = ans[2:, :2].T
    # The top-left block is constant in the hedge decision and is unused.
    # Restore it too, for direct cash-level replication against the sampled fills.
    intercept = missed @ (b @ z)
    adjustment = np.mean(2 * intercept + np.sum((missed @ g) * missed, axis=1))
    ans[:2, :2] += adjustment * np.outer(z, z) / ((z @ z) ** 2 * h)
    return 0.5 * (ans + ans.T)


def concentration_charge(m, qty, q, h, observations):
    """Second moment of one missed order or one additional overnight position.

    For each option j penalize its per-lot second moment times the squared
    change and the squared inventory. This prices the *incremental* risk of
    losing that series, separately at entry and exit. Futures do not pay it.
    It is a stress penalty, not a fitted probability. The client coordinates
    encode the linear and constant terms for the existing inventory.
    """
    if h not in range(1, 6) or observations not in range(5, 11):
        raise ValueError("Expected a 1-5 session horizon and 5-10 preceding observations")
    z = np.asarray(qty, float)
    if z.shape != (2,) or not np.isfinite(z).all() or not z.any():
        raise ValueError("Expected a nonzero client book")
    scale = 2.0 / (observations + 1)
    risk = scale * np.diag(m)[2:] * q.index.sum(axis=0) / h
    penalty = np.zeros_like(m, dtype=float)
    penalty[2:, 2:] = np.diag(2 * risk)
    penalty[2:, :2] = -np.outer(q.old * risk, z) / (z @ z)
    penalty[:2, 2:] = penalty[2:, :2].T
    penalty[:2, :2] = np.outer(z, z) * (q.old**2 @ risk) / (z @ z) ** 2
    return penalty


def forecast(fr, m, qty, held, rule, h, history, diversify=False):
    names = fr.legs[2:]
    q = restrictions(fr, qty, held, rule)
    nominal = np.maximum(q.trade, abs(q.old))
    rate, stranded = alternatives(history, names, rule, nominal)
    recourse = [
        i
        for i, x in enumerate(names)
        if x.future and (x.root == "ES" or x.expiry == fr.legs[1].expiry) and q.entry[i] > 0
    ]
    if diversify:
        # Plan for unsold positions without assuming futures can be added.
        base = revised(m, qty, q.old, rate, stranded, [], h)
        return base + concentration_charge(m, qty, q, h, len(history))
    return revised(m, qty, q.old, rate, stranded, recourse, h)


def augment(q):
    # A fixed column of one carries cumulative cash into the square of
    # projected costs. No change to the option budgets or trade bounds.
    return replace(
        q,
        old=np.r_[q.old, 1],
        low=np.r_[q.low, 1],
        high=np.r_[q.high, 1],
        trade=np.r_[q.trade, 0],
        entry=np.r_[q.entry, 1],
        charge=np.r_[q.charge, 0.0],
        index=np.pad(q.index, ((0, 0), (0, 1))),
    )


def order(fr, qty, held, setting, mode, h, m, paid, forecast_cost=None):
    """Same lot limits in every mode. Simple smile ignores costs when placing orders."""
    if not np.isfinite(paid) or paid < 0 or h not in range(1, 6) or mode not in RULES:
        raise ValueError("Check policy, charges and horizon (one to five sessions)")
    q = restrictions(fr, qty, held, setting)
    if mode == "Delta":
        if any(not x.future for x in fr.legs[2:]):
            raise ValueError("Delta control trades only ES and VX")
        desired = {}
        for i, opt in enumerate(fr.legs[:2]):
            fut = fr.legs[i + 2]
            n = -opt.delta * qty[i] * 100 / (50 if i == 0 else 1000)
            n = int(np.clip(np.rint(n), q.low[i], q.high[i]))
            if n:
                desired[fut.key] = n
        return desired, q

    charge = mode != "Smile"
    extra = augment(q)
    g = np.pad(m[2:, 2:], ((0, 1), (0, 1)))
    b = np.r_[m[2:, :2] @ np.asarray(qty, float), 0.0]
    c = np.r_[q.charge, 0.0] / np.sqrt(h) if charge else np.zeros(len(b))
    e = np.r_[q.charge, paid] / np.sqrt(h) if charge else np.zeros(len(b))
    amounts = None
    if charge and forecast_cost is not None:
        charges, c, e = forecast_cost(q)
        amounts = charges.amounts
    seed = continuous(g, b, extra, c, e)
    lots = discrete(g, b, extra, c, e, seed, amounts)
    if lots[-1] != 1:
        raise ArithmeticError("Lost accrued fee column")
    return {leg.key: int(n) for leg, n in zip(fr.legs[2:], lots[:-1], strict=True) if n}, q


def lagged(days, i, keys):
    """Exact-series history, with zero capacity on missing days. Do not read day i."""
    if i < 5 or i >= len(days):
        raise ValueError("Need at least five preceding observations")
    prior = days[max(0, i - 10) : i]
    if any(d.date >= days[i].date for d in prior):
        raise ValueError("Liquidity history crosses the order time")
    return np.array(
        [[day.records[k].volume if k in day.records else 0.0 for k in keys] for day in prior]
    )


def menu(days, i, client, held, setting, options, alternatives=False):
    day = days[i]
    if (
        set(held) & set(client)
        or any(k not in day.records for k in held)
        or any(k[0] in ("ES", "VX") and k not in day.futures for k in held)
    ):
        raise ValueError("Hedge overlaps the client or refers to an unavailable instrument")
    keys = list(day.records)
    hist = lagged(days, i, keys)
    prior = np.quantile(hist, 0.25, axis=0)
    # Replace current volume before ranking, deciding eligibility or costing a request.
    estimates = {k: replace(day.get(k), volume=n) for k, n in zip(keys, prior, strict=True)}
    active = list(day.futures)
    extra = []
    if options:
        for key in client:
            a = day.get(key)
            nearby = [[], []]
            remote = [[], []]
            for k, x in estimates.items():
                if (
                    k in client
                    or x.root != a.root
                    or x.expiry != a.expiry
                    or x.capacity(setting) < 1
                ):
                    continue
                if not 0.06 <= abs(x.delta) <= 0.65 or 2 * x.half > 0.75 * x.mid:
                    continue
                dist = abs(x.delta) - abs(a.delta)
                bucket = nearby if abs(dist) < 0.07 else remote
                score = (-x.capacity(setting), abs(dist), x.half / x.mid, x.strike)
                bucket[int(dist > 0)].append((score, k))
            for group in (nearby, remote):
                for side in group:
                    active.extend(k for _, k in sorted(side)[:2])
            if alternatives:
                from .impact import cheaper

                for pair in (nearby, remote):
                    extra.extend(cheaper(side, estimates, setting) for side in pair if side)
    names = active + sorted(set(held) - set(active))
    for k in extra:
        if k not in active:
            active.append(k)
            if k not in held:
                names.append(k)
    if len(set(names)) != len(names) or set(names) & set(client):
        raise ArithmeticError("Ambiguous hedge")
    positions = {k: j for j, k in enumerate(keys)}
    return Menu([estimates[k] for k in (*client, *names)], set(active)), hist[
        :, [positions[k] for k in names]
    ]


def expected_shortfall(pnl, w, level=0.975):
    """Weighted mean loss in the worst 1-level fraction of outcomes."""
    if len(w) != len(pnl) or not np.isclose(np.sum(w), 1) or np.any(w < 0) or not 0 < level < 1:
        raise ValueError("Invalid probability weights or level")
    take = np.argsort(pnl)
    mass = w[take]
    frac = np.minimum(mass, np.maximum(0.0, (1 - level) - (np.cumsum(mass) - mass)))
    return float(-(pnl[take] @ frac) / (1 - level))


@dataclass
class Decision:
    target: dict
    changes: dict
    rows: list
    risk: dict


def decide(
    days,
    i,
    client,
    qty,
    held=None,
    setting=Limits(),
    mode="Full",
    h=1,
    paid=0.0,
    minimum=60,
    options=True,
    moment=None,
    impact=False,
    diversify=False,
):
    """Forecast a hedge. No order placement or current-day volume enters this function."""
    from .history import pnl, shocks

    day = days[i]
    if (
        len(client) != 2
        or [k[0] for k in client] != ["SPX", "VIX"]
        or day.client(client[0][2], client[1][2]) != tuple(client)
        or len(qty) != 2
        or not np.isfinite(qty).all()
        or np.any(np.asarray(qty) % 1)
        or not np.any(qty)
        or h not in range(1, 6)
    ):
        raise ValueError(
            "Require a linked SPX put and VIX call, whole quantities and one to five sessions"
        )
    held = {} if held is None else dict(held)
    hist = shocks(days, i, minimum)
    fr, volumes = menu(days, i, client, held, setting, options and mode != "Delta", impact)
    keys = [x.key for x in fr.legs]
    full, smile = pnl(day, hist, keys)
    moves = full if mode == "Full" else smile
    mat = (moves.T * hist.weight) @ moves
    if moment is not None:
        mat = moment(day, fr.legs, mat, mode)
    # Stabilize the same near-collinear directions for every optimization.
    mat += np.diag(np.diag(mat) * 0.0002)
    if mode in ("Full", "Matched smile"):
        mat = forecast(fr, mat, qty, held, setting, h, volumes, diversify)
    forecast_cost = None
    if impact and mode in ("Full", "Matched smile"):
        from functools import partial

        from .impact import forecast_charges

        forecast_cost = partial(
            forecast_charges, days, i, fr.legs[2:], setting=setting, h=h, paid=paid
        )
    target, sets = order(fr, qty, held, setting, mode, h, mat, paid, forecast_cost)
    change = difference(held, target)
    rows = []
    spend = 0.0
    for j, x in enumerate(fr.legs[2:]):
        n = change.get(x.key, 0)
        if not n:
            continue
        cost = x.costs(n, setting).sum()
        realized = np.minimum(
            CLIPS[setting.clip][x.root],
            np.floor(volumes[:, j] * PART[x.root] * setting.fraction + 1.0e-9),
        )
        rows.append(
            dict(
                name=x.name,
                lots=n,
                prior_volume=x.volume,
                cap=int(sets.trade[j]),
                expected_lots=float(np.minimum(np.abs(n), realized).mean()),
                estimated_cost=cost,
            )
        )
        spend += cost
    naked = full[:, :2] @ qty
    covered = naked + full[:, 2:] @ np.array([target.get(k, 0) for k in keys[2:]])
    risk = dict(
        through=str(hist.through.date()),
        scenarios=len(hist.dt),
        entry_cost=spend,
        unhedged_rms=float(np.sqrt(hist.weight @ (naked**2))),
        hedged_rms=float(np.sqrt(hist.weight @ ((covered - spend) ** 2))),
        expected_shortfall=expected_shortfall(covered - spend, hist.weight),
        worst_loss=float(np.max(spend - covered)),
        edge_fraction=float(hist.edge.mean()),
    )
    return Decision(target, change, rows, risk)


def difference(old, new):
    return {
        k: int(new.get(k, 0) - old.get(k, 0))
        for k in sorted(set(old) | set(new))
        if new.get(k, 0) != old.get(k, 0)
    }
