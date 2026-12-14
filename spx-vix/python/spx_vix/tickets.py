"""Carry an existing hedge and revise a futures request after confirmed option fills.

A local receipt binds the proposal to its input history, sign conventions
and exact deliveries. Its digest detects mismatches, not the author. No
connection to a broker, no assumed futures fill and no execution at stale IV.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .execution import RULES, Decision, Limits, decide, expected_shortfall, lagged
from .history import CLIPS, ROOTS, pnl, shocks
from .protection import POLICIES, future_request

FORM = ["decision", "date", "name", "previous", "requested", "filled", "price", "fee"]


def _encoded(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _digest(days):
    """Use prices and risk inputs through the decision, volumes strictly before it."""
    h = hashlib.sha256()
    for i, d in enumerate(days):
        h.update(_encoded([str(d.date), str(d.e), d.rate]))
        for root in ROOTS:
            c = d.curves[root]
            h.update(
                _encoded([root, c.f, c.t, c.df, c.atm, c.log_strikes.tolist(), c.vol.tolist()])
            )
        # The selected future and right are part of each series name.
        rows = [
            [
                x.root,
                str(x.expiry),
                float(x.strike),
                float(x.mid),
                float(x.half),
                float(x.iv),
                float(x.delta),
                bool(x.mark_only),
                None if i == len(days) - 1 else float(x.volume),
            ]
            for x in (d.get(k) for k in sorted(d.records))
        ]
        h.update(_encoded(rows))
    return h.hexdigest()


def _whole(value):
    if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) % 1:
        raise ValueError("Expected finite whole lots")
    return int(value)


def positions(frame):
    if list(frame) != ["name", "lots"] or frame.name.duplicated().any() or frame.isna().any().any():
        raise ValueError("Supply unique name,lots rows")
    return {r.name: _whole(r.lots) for r in frame.itertuples()}


def _check(day, client, qty, held, setting, options):
    if set(client) & set(held):
        raise ValueError("Client series cannot enter the hedge")
    for k, n in held.items():
        x = day.get(k)
        if not n:
            raise ValueError("Omit zero positions")
        if x.future:
            if k not in day.futures or abs(n) > CLIPS[setting.clip][x.root]:
                raise ValueError("Invalid carried future or clip")
        else:
            j = ROOTS.index(x.root)
            if not options or k[1] != client[j][1] or n * qty[j] >= 0:
                raise ValueError("Check carried strike, option sleeve and direction")
    for root, n in zip(ROOTS, qty, strict=True):
        if sum(abs(v) for k, v in held.items() if k[0] == root) > abs(n):
            raise ValueError("Hedge exceeds client quantity")


@dataclass(frozen=True)
class Instructions:
    date: str
    spx: float
    vix: float
    puts: int
    calls: int
    policy: str
    mode: str
    horizon: int
    minimum: int
    clip: int
    participation: float
    cost: float
    futures_only: bool
    paid: float
    holdings: dict

    @property
    def limits(self):
        return Limits(self.clip, self.participation, self.cost)

    @property
    def qty(self):
        return (self.puts, self.calls)


@dataclass
class Opening:
    terms: Instructions
    client: tuple
    held: dict
    decision: Decision

    def receipt(self, days):
        day = days[-1]
        payload = dict(
            version=1,
            inputs=_digest(days),
            terms=asdict(self.terms),
            orders={day.get(k).name: int(n) for k, n in self.decision.changes.items()},
        )
        return {**payload, "decision": hashlib.sha256(_encoded(payload)).hexdigest()}

    def stage(self, days, folder):
        policy = POLICIES[self.terms.policy]
        if (
            policy is None
            or not policy.respond
            or self.terms.futures_only
            or self.terms.mode == "Delta"
        ):
            raise ValueError("Staging requires a contingent option hedge")
        path = Path(folder)
        data = self.receipt(days)
        rows = [
            dict(
                decision=data["decision"],
                date=self.terms.date,
                name=days[-1].get(k).name,
                previous=self.held.get(k, 0),
                requested=n,
            )
            for k, n in self.decision.changes.items()
            if k[0] in ROOTS
        ]
        path.mkdir(parents=True, exist_ok=False)
        with (path / "decision.json").open("x", encoding="utf8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
        pd.DataFrame(rows, columns=FORM).to_csv(path / "option_requests.csv", index=False, mode="x")
        return data["decision"]


def propose(days, terms):
    if (
        not days
        or terms.date != str(days[-1].date.date())
        or terms.mode not in RULES
        or terms.policy not in POLICIES
    ):
        raise ValueError("Check proposal date, mode and policy")
    if not np.isfinite(terms.paid) or terms.paid < 0:
        raise ValueError("Carried charges must be finite and nonnegative")
    day = days[-1]
    index = {x.name: k for k, x in day.records.items()}
    if len(index) != len(day.records) or not set(terms.holdings) <= set(index):
        raise ValueError("Ambiguous or unknown hedge name")
    held = {index[name]: _whole(n) for name, n in terms.holdings.items()}
    client = day.client(terms.spx, terms.vix)
    _check(
        day, client, terms.qty, held, terms.limits, not terms.futures_only and terms.mode != "Delta"
    )
    policy = POLICIES[terms.policy]
    choose = policy.decide if policy is not None else decide
    decision = choose(
        days,
        len(days) - 1,
        client,
        terms.qty,
        held,
        terms.limits,
        terms.mode,
        terms.horizon,
        terms.paid,
        terms.minimum,
        not terms.futures_only,
    )
    return Opening(terms, client, held, decision)


def load(folder):
    with (Path(folder) / "decision.json").open(encoding="utf8") as f:
        data = json.load(f)
    try:
        terms = Instructions(**data["terms"])
        body = {k: v for k, v in data.items() if k != "decision"}
        if data["version"] != 1 or hashlib.sha256(_encoded(body)).hexdigest() != data["decision"]:
            raise ValueError("Inconsistent receipt")
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("Invalid decision receipt") from exc
    return data, terms


def _prior(days, keys):
    v = np.quantile(lagged(days, len(days) - 1, keys), 0.25, axis=0)
    return {k: replace(days[-1].get(k), volume=n) for k, n in zip(keys, v, strict=True)}


def _observed(fills, opening, reference, day, requests):
    if list(fills) != FORM or fills.name.duplicated().any() or set(fills.name) != set(requests):
        raise ValueError("Confirm every requested option exactly once")
    result = {}
    for row in fills.itertuples():
        k, n = requests[row.name]
        if (
            row.decision != reference
            or row.date != opening.terms.date
            or _whole(row.previous) != opening.held.get(k, 0)
            or _whole(row.requested) != n
        ):
            raise ValueError("Fill report disagrees with the staged request")
        size = _whole(row.filled)
        if size * n < 0 or abs(size) > abs(n):
            raise ValueError("Wrong-side fill or overfill")
        fee = float(row.fee)
        price = 0.0 if not size and pd.isna(row.price) else float(row.price)
        if (
            not np.isfinite([fee, price]).all()
            or fee < 0
            or (size and price <= 0)
            or (not size and (fee or price))
        ):
            raise ValueError("Require valid fill price and total fee, both zero for no fill")
        # A better-than-mid execution is a negative cost and is allowed.
        result[k] = (size, 100 * size * (price - day.get(k).mid) + fee)
    return result


def _risk(day, hist, book, cost):
    keys = sorted(book)
    full, _ = pnl(day, hist, keys)
    cash = full @ np.array([book[k] for k in keys]) - cost
    return dict(
        rms=float(np.sqrt(hist.weight @ (cash**2))),
        expected_shortfall=expected_shortfall(cash, hist.weight),
        worst_loss=float(-cash.min()),
    )


def respond(days, receipt, fills=None, fraction=None):
    """Use a supplied option report or a clearly labeled hypothetical fill fraction."""
    if (fills is None) == (fraction is None):
        raise ValueError("Provide exactly one option report or hypothetical fraction")
    terms = Instructions(**receipt["terms"])
    policy = POLICIES[terms.policy]
    if policy is None or not policy.respond or terms.mode == "Delta" or terms.futures_only:
        raise ValueError("Requires a staged contingent option hedge")
    opening = propose(days, terms)
    if receipt != opening.receipt(days):
        raise ValueError("Market history, settings or proposed lots changed")
    day = days[-1]
    changes = opening.decision.changes
    requests = {day.get(k).name: (k, v) for k, v in changes.items() if k[0] in ROOTS}
    if fills is not None:
        confirmed = _observed(fills, opening, receipt["decision"], day, requests)
    else:
        if not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("Use a hypothetical fraction from zero to one")
        confirmed = {}
        prior = _prior(days, [k for k, _ in requests.values()]) if requests else {}
        for k, x in prior.items():
            size = int(changes[k] * fraction)
            confirmed[k] = (size, x.costs(size, terms.limits).sum())
    post = opening.held.copy()
    observed = []
    for k in sorted(confirmed):
        size, cash = confirmed[k]
        post[k] = post.get(k, 0) + size
        if not post[k]:
            post.pop(k)
        observed.append(dict(name=day.get(k).name, requested=changes[k], filled=size, cost=cash))
    _check(day, opening.client, terms.qty, post, terms.limits, True)
    option_cost = sum(r["cost"] for r in observed)
    short = any(r["filled"] != r["requested"] for r in observed)
    client = dict(zip(opening.client, terms.qty, strict=True))
    desired = {k: changes.get(k, 0) for k in day.futures}
    if short:
        exposure = {**client, **{k: v for k, v in post.items() if k[0] in ROOTS}}
        desired = future_request(
            days,
            len(days) - 1,
            exposure,
            post,
            terms.limits,
            terms.minimum,
            terms.mode,
            policy.ticks,
        )
    orders = []
    later = post.copy()
    for k, leg in _prior(days, day.futures).items():
        change = desired.get(k, 0)
        cost = leg.costs(change, terms.limits).sum()
        if short:
            cost += 2 * policy.ticks * terms.cost * leg.cash_spread * abs(change)
        later[k] = post.get(k, 0) + change
        orders.append(
            dict(
                name=leg.name,
                previous=post.get(k, 0),
                provisional=changes.get(k, 0),
                order=change,
                proposed=later[k],
                cap=leg.capacity(terms.limits),
                estimated_cost=cost,
            )
        )
    future_cost = sum(r["estimated_cost"] for r in orders)
    hist = shocks(days, len(days) - 1, terms.minimum)
    scenarios = [
        dict(stage=name, **_risk(day, hist, {**client, **book}, cost))
        for name, book, cost in (
            ("prior", opening.held, 0),
            ("after options", post, option_cost),
            ("if futures fill", later, option_cost + future_cost),
        )
    ]
    return dict(
        decision=receipt["decision"],
        date=terms.date,
        source="reported" if fills is not None else "hypothetical",
        contingent=short,
        options=observed,
        option_cost=option_cost,
        future_cost=future_cost,
        futures=orders,
        scenarios=scenarios,
        current=[dict(name=day.get(k).name, lots=n) for k, n in sorted(post.items())],
    )
