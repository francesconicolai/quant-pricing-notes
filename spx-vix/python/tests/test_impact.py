"""Order-specific costs, immutable risk windows and equal information."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from spx_vix import synthetic
from spx_vix.execution import Limits, OrderSet, discrete, menu, restrictions
from spx_vix.history import FEES, _ReplayWindow, shocks
from spx_vix.impact import Charges, forecast_charges
from spx_vix.ledger import simulate
from spx_vix.protection import POLICIES


def test_cached_windows_do_not_share_state(days, start):
    a, b = _ReplayWindow(days), _ReplayWindow(days)
    x = shocks(a, start, 8)
    assert x is shocks(a, start, 8)
    assert x is not shocks(b, start, 8)
    with pytest.raises(ValueError, match="read-only"):
        x.dt[0] = 2.0
    for name in ("dt", "vol", "futures", "weight", "forwards"):
        np.testing.assert_array_equal(getattr(x, name), getattr(shocks(days, start, 8), name))
    with pytest.raises(ValueError):
        shocks(a, start, 10000)
    assert shocks(a, start + 1, 8).through == days[start + 1].date


def test_charges_match_lot_model(days, start):
    setting = Limits(cost=2)
    client = days[start].client(synthetic.SPX, synthetic.VIX)
    fr, _ = menu(days, start, client, {}, setting, True, True)
    legs = fr.legs[2:]
    held = {leg.key: 1 for leg in legs if leg.capacity(setting) > 1}
    q = restrictions(fr, (-30, -120), held, setting)
    amounts, _, _ = forecast_charges(days, start, legs, q, setting, 4, 830.0)
    target = np.r_[np.minimum(q.high, 3), 1]
    expected = []
    for j, x in enumerate(legs):
        entry = x.costs(target[j] - q.old[j], setting).sum()
        history = [
            d.get(x.key).cash_spread
            for d in days[start - 10 : start]
            if x.key in d.records and not d.get(x.key).mark_only
        ]
        half = x.cash_spread
        if len(history) >= 5 and not x.future:
            half = 0.5 * (half + np.median(history))
        v = abs(target[j])
        closing = (
            setting.cost
            * v
            * (FEES[x.root] + half * (1 + 0.4 * np.sqrt(v / max(1, x.capacity(setting)))))
        )
        expected.append((entry + closing) / 2)
    np.testing.assert_allclose(amounts.amounts(target), [*expected, 415.0])
    changed = list(days)
    changed[start - 1] = replace(days[start - 1], date=days[start].date)
    with pytest.raises(ValueError, match="Lagged"):
        forecast_charges(changed, start, legs, q, setting, 4, 830.0)


def test_pair_moves_use_the_exact_impact_objective():
    old = np.array([2, 1])
    g = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([-6.0, -10.0])
    q = OrderSet(
        old,
        np.zeros(2, int),
        np.full(2, 4),
        np.full(2, 4),
        np.full(2, 4),
        np.array([3]),
        np.ones((1, 2), int),
        np.ones(2),
    )
    fees = Charges(
        old, np.array([0.2, 0.5]), np.array([0.3, 0.1]), np.array([0.3, 0.2]), np.array([0.1, 0.6])
    )

    def cost(x):
        return (g @ x + 2 * b) @ x + fees.amounts(x).sum() ** 2

    feasible = [np.array(x) for x in product(range(5), repeat=2) if sum(x) <= 3]
    best = min(feasible, key=cost)
    for seed in feasible:
        got = discrete(g, b, q, None, None, seed, fees.amounts)
        np.testing.assert_array_equal(got, best)


def test_impact_hides_current_turnover(days, start):
    policy = POLICIES["impact"]
    day = days[start]
    client = day.client(synthetic.SPX, synthetic.VIX)
    setting = Limits()
    changed = list(days[: start + 1])
    changed[-1] = replace(day, records={k: replace(x, volume=0) for k, x in day.records.items()})

    def plan(frame):
        return policy.decide(frame, start, client, (-30, -120), setting=setting, h=5, minimum=8)

    a, b = plan(days), plan(changed)
    assert a.rows == b.rows and a.changes == b.changes and a.risk == b.risk
    assert a.changes and not set(client) & set(a.changes)
    original = menu(days, start, client, {}, setting, True)[0]
    larger = menu(days, start, client, {}, setting, True, True)[0]
    assert original.active <= larger.active
    for mode in ("Full", "Smile", "Matched smile", "Delta"):
        result = simulate(
            days, start, synthetic.SPX, synthetic.VIX, minimum=8, mode=mode, policy=policy
        )
        assert result.summary["requested"] >= result.summary["filled"]
