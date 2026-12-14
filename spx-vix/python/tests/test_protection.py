from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad_vec

from spx_vix.execution import Limits
from spx_vix.ledger import audit, simulate
from spx_vix.protection import Protection, future_request, payoff_covariance, terminal
from spx_vix.synthetic import SPX, VIX


@pytest.mark.parametrize("s", [0.11, 0.6, 1.1])
def test_static_risk_by_independent_quadrature(s):
    k = np.array([0, 88, 97, 97, 114, 180.0])
    cp = np.array([0, 1, 1, -1, -1, 1])
    b = np.array([100, 349, 74, 74, 23, 16])
    f = 100

    def integrand(x):
        r = np.exp(s * x - s * s / 2)
        pay = b * np.maximum(cp * (r - k / f), 0)
        pay[0] = b[0] * (r - 1)
        return np.r_[pay, np.outer(pay, pay).ravel()] * np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)

    pts = (np.log(k[1:] / f) + s * s / 2) / s
    values, err = quad_vec(integrand, -13, 13, points=pts, epsabs=1e-10, epsrel=1e-12)
    expected = values[6:].reshape(6, 6) - np.outer(values[:6], values[:6])
    m = payoff_covariance(f, s, k, cp, b)
    np.testing.assert_allclose(m, expected, rtol=1e-8, atol=1e-9)
    assert np.linalg.eigvalsh(m).min() > -1e-8
    # Same-strike put-call parity holds pathwise, up to cash.
    z = np.array([-0.74, 0, 1, -1, 0, 0])
    assert np.max(np.abs(m @ z)) < 1e-8


def test_terminal_is_separate(days, start):
    a = days[start]
    keys = (*a.client(SPX, VIX), *a.futures)
    g = terminal(a, [a.get(k) for k in keys])
    assert np.all(g[np.ix_([0, 2], [1, 3])] == 0)
    assert g[0, 2] < 0 and g[1, 3] > 0
    for col, symbol in enumerate(("SPX", "VIX")):
        c = a.curves[symbol]
        unit = a.get(keys[col + 2]).value
        assert g[col + 2, col + 2] == pytest.approx(
            unit**2 * np.expm1(c.atm**2 * c.t) / (252 * c.t)
        )


def adjust(day, check, n=0):
    return replace(
        day, records={k: replace(x, volume=n) if check(x) else x for k, x in day.records.items()}
    )


def test_exit_hedges_trapped_lots_for_all_policies(days, start):
    p = Protection(ticks=1)
    i = start + 5
    original = days[i]
    client = days[start].client(SPX, VIX)
    held = {
        min(
            (k for k, x in original.records.items() if x.root == "SPX" and k not in client),
            key=lambda k: abs(k[2] - SPX),
        ): 20
    }
    test = days[:i] + [adjust(original, lambda x: not x.future)]
    for mode in ("Full", "Smile", "Matched smile"):
        post, orders = p.unwind(test, i, held, client, (-30, -120), Limits(), 8, mode)
        assert held.keys() <= post.keys()
        rows = [r for r in orders if r["phase"] == "cover"]
        assert rows and any(x["filled"] for x in rows)
        assert all(x["root"] in ("ES", "VX") for x in rows)
        for row in rows:
            assert row["slippage"] == pytest.approx(
                abs(row["filled"]) * (12.5 if row["root"] == "ES" else 50)
            )
        filled = {r["root"]: r["requested"] for r in rows}
        dry = test[:-1] + [adjust(test[-1], lambda x: True)]
        zero, other = p.unwind(dry, i, held, client, (-30, -120), Limits(), 8, mode)
        assert zero == held
        assert {r["root"]: r["requested"] for r in other if r["phase"] == "cover"} == filled
        assert all(r["filled"] == 0 for r in other)


def test_unwind_without_options_must_close(days, start):
    k = days[start].futures[0]
    order = future_request(days, start, {}, {k: 7}, Limits(), 8, "Full")
    assert order == {k: -7}


@pytest.mark.parametrize("mode", ["Full", "Matched smile", "Smile", "Delta"])
def test_no_lookahead_on_initial_order(days, start, mode):
    client = days[start].client(SPX, VIX)
    p = Protection(respond=True, ticks=1, stress_smile=True)
    a = p.decide(days, start, client, (-30, -120), mode=mode, h=5, minimum=8)
    cut = days[:start] + [adjust(days[start], lambda x: True)]
    b = p.decide(cut, start, client, (-30, -120), mode=mode, h=5, minimum=8)
    assert a.target == b.target and a.risk == b.risk and a.rows == b.rows
    assert a.changes
    post, orders = p.enter(cut, start, b, {}, client, (-30, -120), Limits(), 8, mode)
    assert not post and all(r["filled"] == 0 for r in orders)


def test_feedback_suppressed_with_delay_and_at_final_exit(days, start):
    p = Protection(weight=0, respond=True, ticks=1)
    opts = dict(setting=Limits(delay=1), minimum=8)
    a = simulate(days, start, SPX, VIX, **opts)
    b = simulate(days, start, SPX, VIX, policy=p, **opts)
    assert a == b
    # Block all option exits. No more conditional cover is opened at the last observation.
    fake = days[: start + 5] + [adjust(day, lambda x: not x.future) for day in days[start + 5 :]]
    c = simulate(fake, start, SPX, VIX, policy=p, minimum=8)
    assert audit(c) and c.summary["residual"] > 0
    assert c.summary["reserve"] > 0
    assert all(r["phase"] == "exit" for r in c.orders if r["date"] == c.summary["last"])


def test_inputs():
    with pytest.raises(ValueError):
        payoff_covariance(1, 0, [1], [1], [100])
    with pytest.raises(ValueError):
        Protection(1.1)
    with pytest.raises(ValueError):
        Protection(ticks=-1)
