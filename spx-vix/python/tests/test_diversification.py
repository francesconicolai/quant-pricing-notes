"""Check the single-series concentration stress with cash flows and committed orders."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from spx_vix import synthetic
from spx_vix.backtest import History, evaluate, starts
from spx_vix.execution import Limits, concentration_charge, forecast, menu, restrictions
from spx_vix.protection import POLICIES


@pytest.mark.parametrize("qty", [(-30, -120), (-30, 120), (0, -40)])
@pytest.mark.parametrize("h", [1, 5])
def test_concentration_is_separate_incremental_cash_risk(days, start, qty, h):
    pair = days[start].client(synthetic.SPX, synthetic.VIX)
    rules = Limits()
    choices, _ = menu(days, start, pair, {}, rules, True, True)
    names = choices.legs[2:]
    random = np.random.default_rng(314)
    moves = random.normal(0, 20, (37, len(choices.legs)))
    mat = moves.T @ moves / len(moves)
    before = random.integers(-4, 5, len(names))
    target = random.integers(-4, 5, len(names))
    q = restrictions(
        choices, qty, {leg.key: n for leg, n in zip(names, before, strict=True) if n}, rules
    )
    m = concentration_charge(mat, qty, q, h, 10)
    expected = 0
    for j, leg in enumerate(names):
        if not leg.future:
            entry = moves[:, 2 + j] * (target[j] - before[j])
            exit_ = moves[:, 2 + j] * target[j]
            expected += np.mean(entry**2 + exit_**2)
    portfolio = np.r_[qty, target]
    assert portfolio @ m @ portfolio == pytest.approx(2 * expected / (11 * h))
    assert np.linalg.eigvalsh(m).min() > -1e-8
    assert not np.any(m[2:4])
    with pytest.raises(ValueError):
        concentration_charge(mat, qty, q, h, 4)
    with pytest.raises(ValueError):
        concentration_charge(mat, [0, 0], q, h, 10)


def test_no_futures_credit_for_missing_exit(days, start):
    client = days[start].client(synthetic.SPX, synthetic.VIX)
    settings = Limits()
    choice, _ = menu(days, start, client, {}, settings, True, True)
    n = len(choice.legs)
    # Identical risk on an option and a future would make covering free in
    # a continuous projection. With zero turnover all four intervals of
    # exposure must survive in the more conservative forecast.
    idx = next(j for j, leg in enumerate(choice.legs) if j >= 2 and not leg.future)
    z = np.zeros(n)
    z[2] = z[idx] = 1
    mat = np.outer(z, z)
    qty = (-30, -120)
    hist = np.zeros((10, n - 2))
    q = restrictions(choice, qty, {}, settings)
    reg = concentration_charge(mat, qty, q, 1, len(hist))
    a = forecast(choice, mat, qty, {}, settings, 1, hist, True) - reg
    b = forecast(choice, mat, qty, {}, settings, 1, hist, False)
    assert a[idx, idx] == pytest.approx(4)
    assert b[idx, idx] == pytest.approx(0)


def test_committed_sends_one_basket_and_ignores_turnover(days, start):
    policy = POLICIES["committed"]
    client = days[start].client(synthetic.SPX, synthetic.VIX)
    qty = (-30, -120)
    choice = policy.decide(days, start, client, qty, h=5, minimum=8)
    market = days[start]
    records = {
        key: replace(x, volume=0) if not x.future else x for key, x in market.records.items()
    }
    path = list(days[:start]) + [replace(market, records=records)]
    assert choice == policy.decide(path, start, client, qty, h=5, minimum=8)
    _, orders = policy.enter(path, start, choice, {}, client, qty, Limits(), 8, "Full")
    assert any(r["filled"] != r["requested"] for r in orders)
    assert all(r["phase"] == "hedge" for r in orders)
    assert {r["name"]: r["requested"] for r in orders} == {
        market.get(k).name: v for k, v in choice.changes.items()
    }


def test_committed_equals_diversified_without_feedback(raw, panel):
    history = History(panel, synthetic.deliveries(raw[1]))
    indices = starts(history, synthetic.ASOF)

    def run(policy, case):
        rows, coverage = evaluate(
            history,
            indices,
            cases=(case,),
            warmup=10,
            minimum=8,
            policy=POLICIES[policy],
            controls=True,
        )
        assert coverage.status.eq("ok").all() and len(rows) == 6
        return rows.drop(columns="case")

    a = run("committed", "base")
    b = run("diversified", "simultaneous")
    pd.testing.assert_frame_equal(a, b)
    assert a[["contingent", "cover", "extra"]].eq(0).all().all()
    previous = run("impact", "simultaneous")
    mask = a["mode"].isin(["Smile", "Delta"])
    pd.testing.assert_frame_equal(a[mask], previous[mask])
