import json
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from spx_vix import cli
from spx_vix.certificate import as_law, joint
from spx_vix.engine import value
from spx_vix.market_bounds import envelope
from spx_vix.portfolio import Book, Leg, example, stress
from spx_vix.transport import audit


def test_complementary_contracts_net_exactly():
    model = as_law(joint(Fraction(1, 4)))
    legs = (
        Leg("VIX_CALL_BELOW", 20, 21, 1),
        Leg("VIX_CALL_AT_OR_ABOVE", 20, 21, 1),
        Leg("VIX_CALL", -20, 21),
    )
    net = Book(legs)
    # Each hybrid has a wide interval. Summing their separate upper
    # endpoints would double count mutually exclusive scenarios.
    for leg in legs[:2]:
        r = envelope(model, book=Book((leg,))).summary
        assert r["high"] - r["low"] > 2000
    r = envelope(model, book=net).summary
    assert abs(r["high"]) < 1e-6 and abs(r["low"]) < 1e-6
    assert net.pv(model) == pytest.approx(0)
    for barrier in model.grids[0]:
        a = Book(
            (
                Leg("VIX_CALL_BELOW", 20, 21, barrier),
                Leg("VIX_CALL_AT_OR_ABOVE", 20, 21, barrier),
                legs[2],
            )
        )
        assert a.pv(model) == pytest.approx(0)


@pytest.mark.parametrize("equity,vol", [(0.0, 1.0), (0.05, -1.0), (-0.1, 0.0)])
def test_joint_stresses_preserve_conditionals(day, equity, vol):
    l0 = value(day).law
    l1 = stress(l0, equity, vol)
    s = audit(l1)
    assert s["mean_v"] == pytest.approx(l0.w.v.f + vol, abs=1e-6)
    assert l1.w.x.f == pytest.approx(l0.w.x.f * (1 + equity))
    assert l1.w.y.f == pytest.approx(l0.w.y.f * (1 + equity))
    np.testing.assert_allclose(l0.marginals[0], l1.marginals[0], atol=1e-10)
    a = l0.p.sum(2, keepdims=True)
    b = l1.p.sum(2, keepdims=True)
    np.testing.assert_allclose(a * l1.p, b * l0.p, atol=1e-12)
    if vol != 0:
        assert np.abs(l1.marginals[2] - l0.marginals[2]).sum() > 1e-7


def test_unattainable_move_is_disclosed():
    law = as_law(joint(0))
    with pytest.raises(ValueError, match="movable conditional"):
        stress(law, vol=2.0)
    r = Book((Leg("VIX_PUT", 1, 21),)).report(law, vol=2.0)
    assert sum(x["available"] for x in r["scenarios"]) == 2
    assert all(x["change"] is None and x["reason"] for x in r["scenarios"] if not x["available"])


def test_independent_cash_values(day):
    law = value(day).law
    b = Book.from_frame(example())

    def early(x, v, y):
        return 100 * (12 - 8 * (x < 4650)) * np.maximum(v - 23.0, 0)

    def late(x, v, y):
        return -300 * np.maximum(4800 - y, 0)

    expected = law.pv(early) + law.pv(late, at_end=True)
    assert b.pv(law) == pytest.approx(expected)
    out = b.report(law)
    assert len(out["scenarios"]) == 8 and all(x["available"] for x in out["scenarios"])
    assert any(abs(x["interaction"]) > 1 for x in out["scenarios"])
    assert sum(x["pv"] for x in out["legs"]) == pytest.approx(expected)


def test_book_validation():
    with pytest.raises(ValueError):
        Leg("VIX_CALL", 1, 25, 4300.0)
    with pytest.raises(ValueError):
        Leg("VIX_CALL_BELOW", 1, 25)
    with pytest.raises(ValueError):
        Leg("VIX_CALL", 1.2, 25)
    with pytest.raises(ValueError):
        Leg("SPX_CALL", 1, float("nan"))
    with pytest.raises(ValueError):
        Book.from_frame(pd.DataFrame())
    with pytest.raises(ValueError):
        Book.from_frame(example().assign(quantity=0.5))
    with pytest.raises(ValueError):
        Book(())


def test_cli_portfolio_and_conditional_limits(tmp_path, capsys):
    d = tmp_path / "local"
    cli.main(["example", str(d)])
    capsys.readouterr()
    cli.main(
        [
            "book",
            str(d / "options.csv"),
            str(d / "positions.csv"),
            "--date",
            "2025-01-27",
            "--market-bounds",
            "both",
            "--json",
        ]
    )
    result = json.loads(capsys.readouterr().out)["portfolio"]
    assert len(result["legs"]) == 3 and len(result["quote_bands"]) == 2
    assert result["pv"] < 0 and result["unit"] == "USD"
    for band in result["quote_bands"]:
        assert band["low"] <= band["reference"] <= band["high"]
        assert band["currency"] == "USD"
