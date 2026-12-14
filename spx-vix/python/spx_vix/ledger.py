"""Causal fixed-contract replay. Keep every fill, charge and open lot visible."""

from dataclasses import dataclass

import numpy as np

from .execution import RULES, Limits, decide
from .history import CLIPS, ROOTS


def execute(day, signal, orders, held, client, qty, setting, exit_only=False):
    """Ration net requests, reducing existing risk before using freed capacity."""
    if signal > day.date or set(orders) & set(client) or set(held) & set(client):
        raise ValueError("Invalid order time or overlap with client")
    if not all(np.isfinite(n) and n == int(n) for n in [*orders.values(), *held.values(), *qty]):
        raise ValueError("Require whole quantities")
    if exit_only and orders != {k: -n for k, n in held.items() if n}:
        raise ValueError("Unwind must request the entire outstanding inventory")
    post = held.copy()
    limit = {k: abs(int(n)) for k, n in zip(ROOTS, qty, strict=True)}
    rows = []

    def rank(k):
        old = held.get(k, 0)
        return (abs(old + orders[k]) >= abs(old), k)

    for k in sorted(orders, key=rank):
        order = int(orders[k])
        asset = day.get(k)
        root = asset.root
        before = held.get(k, 0)
        cap = asset.capacity(setting)
        n = int(np.sign(order) * min(abs(order), cap))
        if root in ROOTS:
            if (
                k[1] != client[ROOTS.index(root)][1]
                or (before + order) * qty[ROOTS.index(root)] > 0
            ):
                raise ValueError("Option hedge has the wrong expiry or direction")
            other = sum(abs(size) for q, size in post.items() if q[0] == root and q != k)
            room = limit[root] - other
            if room < abs(before):
                raise ValueError("Existing hedge exceeds client quantity")
            n = int(np.clip(before + n, -room, room) - before)
        elif k not in day.futures:
            raise ValueError("Wrong futures contract")
        elif abs(before + n) > max(abs(before), CLIPS[setting.clip][root]):
            raise ArithmeticError("Position exceeds futures limit")
        if abs(n) > abs(order) or n * order < 0:
            raise ArithmeticError("Execution does not match request")
        after = before + n
        if after:
            post[k] = after
        else:
            post.pop(k, None)
        spread, fee, impact = asset.costs(n, setting)
        rows.append(
            dict(
                signal=str(signal.date()),
                date=str(day.date.date()),
                phase="exit" if exit_only else "hedge",
                name=asset.name,
                root=root,
                before=before,
                requested=order,
                volume=asset.volume,
                cap=cap,
                filled=n,
                after=after,
                mark=asset.mid,
                half=asset.half,
                mark_only=asset.mark_only,
                spread=spread,
                fee=fee,
                impact=impact,
            )
        )
    return post, rows


def movement(first, last, positions, factor):
    """Fund option inventory. Futures contribute variation on the same delivery month."""
    result = 0.0
    for k, n in positions.items():
        before = first.get(k)
        after = last.get(k)
        result += n * (after.value - before.value * (1 if before.future else factor))
    return float(result)


@dataclass
class Ledger:
    summary: dict
    orders: list
    dates: list
    residual: dict


def simulate(
    days,
    start,
    put,
    call,
    qty=(-30, -120),
    h=5,
    mode="Full",
    setting=Limits(),
    minimum=60,
    options=True,
    exit_days=5,
    policy=None,
):
    """One pre-existing marked book through h intervals, then up to five exit observations."""
    if (
        not isinstance(start, int)
        or start < 0
        or h not in range(1, 6)
        or exit_days not in range(1, 6)
        or start + h >= len(days)
        or mode not in RULES
        or len(qty) != 2
        or not np.isfinite(qty).all()
        or (np.asarray(qty) % 1).any()
        or not any(qty)
    ):
        raise ValueError("Check start, end, whole client quantities, mode or duration")
    proposed = decide if policy is None else policy.decide
    end = start + h
    first = days[start]
    client = first.client(put, call)
    book = dict(zip(client, qty, strict=True))
    pending = None
    held = {}
    orders = []
    dates = []
    gross = hedge = 0.0
    post_exit_growth = 1.0
    paid = np.zeros(3)
    stop = min(len(days), end + exit_days)

    for i in range(start, stop):
        day = days[i]
        if day.futures != first.futures:
            raise ValueError(
                "This replay stops on a contract roll. Provide the same contracts throughout."
            )
        accrual = 1.0
        if i > start:
            previous = days[i - 1]
            elapsed = (day.date - previous.date).days
            if not 1 <= elapsed <= 4:
                raise ValueError("Missing or non-increasing daily observation")
            accrual = np.exp(previous.rate * elapsed / 365)
            if i > end:
                post_exit_growth *= accrual
            gross *= accrual
            hedge *= accrual
            paid *= accrual
            if i <= end:
                gross += movement(previous, day, book, accrual)
            hedge += movement(previous, day, held, accrual)
        monitored = set(held) | (set(client) if i <= end else set())
        marks = [day.get(k).name for k in sorted(monitored) if day.get(k).mark_only]
        parts = []
        if i >= end:
            if pending is not None:
                raise ArithmeticError("Rebalance outstanding at client exit")
            if policy is not None and not setting.delay and i + 1 < stop:
                held, parts = policy.unwind(days, i, held, client, qty, setting, minimum, mode)
            else:
                held, parts = execute(
                    day,
                    day.date,
                    {k: -n for k, n in held.items()},
                    held,
                    client,
                    qty,
                    setting,
                    True,
                )
        else:
            if pending is not None:
                stamp, plans = pending
                held, parts = execute(day, stamp, plans, held, client, qty, setting)
                pending = None
            if i + setting.delay < end:
                accrued = paid.sum() + sum(r["spread"] + r["fee"] + r["impact"] for r in parts)
                choice = proposed(
                    days, i, client, qty, held, setting, mode, end - i, accrued, minimum, options
                )
                if setting.delay:
                    pending = (day.date, choice.changes)
                elif policy is not None:
                    held, parts = policy.enter(
                        days, i, choice, held, client, qty, setting, minimum, mode
                    )
                else:
                    held, parts = execute(day, day.date, choice.changes, held, client, qty, setting)
        if len(parts) != len({r["name"] for r in parts}):
            raise ArithmeticError("More than one net trade per series")
        orders.extend(parts)
        cost = np.zeros(3)
        for r in parts:
            cost += np.array([r["spread"], r["fee"], r["impact"]])
        paid += cost
        dates.append(
            dict(
                date=str(day.date.date()),
                factor=accrual,
                mark_only=marks,
                client=gross,
                hedge=hedge,
                gross=gross + hedge,
                cost=cost.sum(),
                funded_cost=paid.sum(),
                net=gross + hedge - paid.sum(),
                lots=sum(map(abs, held.values())),
            )
        )
        if i >= end and not held:
            break

    reserve = sum(day.get(k).costs(n, setting, reserve=True).sum() for k, n in held.items())
    inventory = {day.get(k).name: n for k, n in held.items()}
    report = dict(
        start=str(first.date.date()),
        end=str(days[end].date.date()),
        last=str(day.date.date()),
        mode=mode,
        client=gross,
        hedge=hedge,
        spread=paid[0],
        fees=paid[1],
        impact=paid[2],
        costs=paid.sum(),
        reserve=reserve,
        net=gross + hedge - paid.sum() - reserve,
        net_at_end=(gross + hedge - paid.sum() - reserve) / post_exit_growth,
        costs_at_end=(paid.sum() + reserve) / post_exit_growth,
        requested=sum(abs(r["requested"]) for r in orders),
        filled=sum(abs(r["filled"]) for r in orders),
        residual=sum(map(abs, held.values())),
        exit_observations=len(dates) - h,
        complete=not held,
        mark_only_observations=sum(len(d["mark_only"]) for d in dates),
        delay=setting.delay,
    )
    result = Ledger(report, orders, dates, inventory)
    audit(result)
    return result


def audit(ledger):
    """Independent roll-forward of signed fills, costs, gross and funded cash."""
    last = {}
    charges = {}
    seen = set()
    for r in ledger.orders:
        key = r["name"]
        date = r["date"]
        n = r["filled"]
        order = r["requested"]
        if (
            (key, date) in seen
            or r["signal"] > date
            or last.get(key, 0) != r["before"]
            or r["before"] + n != r["after"]
            or abs(n) > min(r["cap"], abs(order))
            or (r.get("mark_only", False) and (n or r["cap"]))
            or n * order < 0
            or min(r["spread"], r["fee"], r["impact"]) < 0
        ):
            raise ArithmeticError("Inconsistent execution record")
        seen.add((key, date))
        last[key] = r["after"]
        charges[date] = charges.get(date, 0.0) + r["spread"] + r["fee"] + r["impact"]
    cash = 0.0
    for row in ledger.dates:
        expense = charges.pop(row["date"], 0.0)
        cash = cash * row["factor"] + expense
        if not np.allclose(
            [row["cost"], row["funded_cost"], row["net"], row["gross"]],
            [expense, cash, row["gross"] - cash, row["client"] + row["hedge"]],
            atol=1e-7,
            rtol=1e-10,
        ):
            raise ArithmeticError("Charge or cash discrepancy")
    s = ledger.summary
    outstanding = {k: n for k, n in last.items() if n}
    if (
        charges
        or outstanding != ledger.residual
        or bool(outstanding) == s["complete"]
        or s["residual"] != sum(abs(n) for n in outstanding.values())
        or not np.allclose(
            [s["costs"], s["spread"] + s["fees"] + s["impact"], s["net"]],
            [cash, cash, ledger.dates[-1]["net"] - s["reserve"]],
            rtol=1e-10,
            atol=1e-7,
        )
    ):
        raise ArithmeticError("End ledger mismatch")
    return True
