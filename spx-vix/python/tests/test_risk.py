from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from spx_vix.execution import RULES, Limits, decide, expected_shortfall, revised
from spx_vix.history import CLIPS, FEES, PART, pnl, shocks, tape
from spx_vix.ledger import audit, execute, simulate
from spx_vix.synthetic import SPX, VIX

QTY = (-30, -120)


def dry(day):
    return replace(day, records={k: replace(leg, volume=0.0) for k, leg in day.records.items()})


@pytest.mark.parametrize("mode", RULES)
def test_current_volume_and_future_blind(days, start, mode):
    client = days[start].client(SPX, VIX)
    base = decide(days, start, client, QTY, mode=mode, minimum=8, h=5)
    cut = days[:start] + [dry(days[start])]
    other = decide(cut, start, client, QTY, mode=mode, minimum=8, h=5)
    assert base.target == other.target and base.rows == other.rows and base.risk == other.risk
    assert base.changes and not set(client) & set(base.changes)
    assert base.risk["through"] == str(days[start].date.date())
    after, r = execute(cut[-1], cut[-1].date, other.changes, {}, client, QTY, Limits())
    assert after == {} and sum(abs(x["filled"]) for x in r) == 0


@pytest.mark.parametrize("setting", [Limits(), Limits(delay=1), Limits(10, 0.5, 2.0)])
def test_ledger_is_self_financing(days, start, setting):
    book = simulate(days, start, SPX, VIX, QTY, setting=setting, minimum=8)
    assert audit(book)
    assert book.summary["requested"] >= book.summary["filled"] > 0
    if setting.delay:
        assert all(r["date"] > r["signal"] for r in book.orders if r["phase"] == "hedge")
    # Recompute cash from premiums, futures variation and trades. Track shorts
    # with the opposite sign. The customer book is removed at the horizon.
    customer = dict(zip(days[start].client(SPX, VIX), QTY, strict=True))
    active = {}
    cash = -sum(days[start].get(k).value * n for k, n in customer.items())
    for j, d in enumerate(book.dates):
        day = days[start + j]
        if j:
            old = days[start + j - 1]
            cash *= np.exp(old.rate * (day.date - old.date).days / 365)
            for k, n in active.items():
                if day.get(k).future:
                    cash += n * (day.get(k).value - old.get(k).value)
        if j == 5:
            cash += sum(day.get(k).value * n for k, n in customer.items())
        keys = {v.name: k for k, v in day.records.items()}
        for r in book.orders:
            if r["date"] != d["date"]:
                continue
            k = keys[r["name"]]
            p = day.get(k)
            n = r["filled"]
            assert n == int(n) and abs(n) <= abs(r["requested"])
            cap = min(
                CLIPS[setting.clip][p.root],
                int(np.floor(p.volume * PART[p.root] * setting.fraction + 1.0e-9)),
            )
            assert r["cap"] == cap and abs(n) <= cap
            assert k not in customer
            assert active.get(k, 0) == r["before"]
            if not p.future:
                cash -= n * p.value
            cash -= (
                setting.cost
                * abs(n)
                * (FEES[p.root] + p.cash_spread * (1 + 0.4 * np.sqrt(abs(n) / max(1, cap))))
            )
            active[k] = active.get(k, 0) + n
            if not active[k]:
                del active[k]
            assert active.get(k, 0) == r["after"]
        for col, a in enumerate(["SPX", "VIX"]):
            assert sum(abs(n) for k, n in active.items() if k[0] == a) <= abs(QTY[col])
    cash += sum(day.get(k).value * n for k, n in active.items() if not day.get(k).future)
    assert cash - book.summary["reserve"] == pytest.approx(book.summary["net"], abs=1e-6)


def test_drought_and_open_inventory(days, start):
    blocked = simulate(days[:start] + [dry(d) for d in days[start:]], start, SPX, VIX, minimum=8)
    s = blocked.summary
    assert s["requested"] > 0 and s["filled"] == 0 and s["costs"] == 0
    assert s["net"] == s["client"]
    late = days[: start + 5] + [dry(d) for d in days[start + 5 :]]
    stuck = simulate(late, start, SPX, VIX, minimum=8)
    s = stuck.summary
    assert s["residual"] > 0 and s["reserve"] > 0 and not s["complete"]
    assert (
        s["exit_observations"] == 5
        and sum(abs(x) for x in stuck.residual.values()) == s["residual"]
    )
    assert s["net_at_end"] == pytest.approx(
        s["net"] / np.prod([d["factor"] for d in stuck.dates[6:]])
    )


def test_reject_tampering_and_invalid_books(days, start):
    log = simulate(days, start, SPX, VIX, minimum=8)
    for key in ("filled", "before", "fee"):
        changed = deepcopy(log)
        changed.orders[0][key] += 1
        with pytest.raises(ArithmeticError):
            audit(changed)
    client = days[start].client(SPX, VIX)
    for kw in (dict(qty=(0.2, 1)), dict(h=6), dict(minimum=500)):
        with pytest.raises(ValueError):
            simulate(days, start, SPX, VIX, **kw)
    with pytest.raises(ValueError):
        execute(days[start], days[start].date, {client[0]: 1}, {}, client, QTY, Limits())
    with pytest.raises(ValueError):
        Limits(25, 0.5, -1)
    with pytest.raises(ValueError):
        Limits(delay=2)


def test_futures_only_and_long_vix(days, start):
    f = simulate(days, start, SPX, VIX, options=False, minimum=8)
    assert {r["root"] for r in f.orders} <= {"ES", "VX"}
    log = simulate(days, start, SPX, VIX, (-30, 120), minimum=8)
    assert all(r["after"] <= 0 for r in log.orders if r["root"] == "VIX")


def test_shocks_time_and_roll(days, start, raw, panel):
    bad = raw[1].copy()
    bad.loc[bad.index[0], "es_volume"] = -1
    with pytest.raises(ValueError):
        tape(panel, bad)
    with pytest.raises(ValueError):
        tape(panel, raw[1].iloc[1:])
    bad = days.copy()
    bad[start] = replace(bad[start], date=bad[start - 1].date)
    with pytest.raises(ValueError):
        shocks(bad, start, minimum=8)
    hist = shocks(days, start, minimum=8)
    with pytest.raises(ValueError, match="Look-ahead"):
        pnl(
            days[start],
            replace(hist, through=hist.through + pd.Timedelta(days=1)),
            days[start].futures,
        )
    bad = days.copy()
    bad[start + 1] = replace(bad[start + 1], futures=tuple(reversed(bad[start + 1].futures)))
    with pytest.raises(ValueError, match="roll"):
        simulate(bad, start, SPX, VIX, minimum=8)


def test_partial_fill_moment_matches_direct_cash():
    rng = np.random.default_rng(51)
    returns = rng.normal(size=(81, 6))
    cov = returns.T @ returns / len(returns)
    h = 4
    qty = np.array([-10, 30])
    old = np.array([-2, 4, -1, -3])
    rate = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.7], [1.0, 1.0, 0.3, 0.2]])
    stranded = np.zeros((4, 4))
    adjusted = revised(cov, qty, old, rate, stranded, [0, 1], h)
    for lots in rng.integers(-7, 8, size=(12, 4)):
        after = old[None, :] + rate * (lots - old)[None, :]
        full = np.r_[qty, lots]
        one = np.mean([np.mean((returns @ np.r_[qty, f]) ** 2) for f in after])
        target = ((h - 1) * np.mean((returns @ full) ** 2) + one) / h
        assert full @ adjusted @ full == pytest.approx(target)


def test_shortfall_splits_boundary_probability():
    assert expected_shortfall(
        np.array([-100.0, -10.0, 40.0]), np.array([0.01, 0.24, 0.75])
    ) == pytest.approx(46.0)
