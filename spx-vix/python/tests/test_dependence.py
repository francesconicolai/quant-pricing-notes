"""Independent checks on whole portfolio repricing at fixed marginal prices."""

import json
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from scipy import sparse as sp
from scipy.optimize import linprog

from spx_vix import cli, synthetic
from spx_vix.bounds import envelope as trigger_range
from spx_vix.certificate import as_law, joint
from spx_vix.conditionals import Polygon, fan
from spx_vix.dependence import envelope
from spx_vix.dependence import trigger_range as conditional_bounds
from spx_vix.engine import value
from spx_vix.law import TAU, geometry
from spx_vix.portfolio import Book, Leg, example
from spx_vix.transport import audit


@pytest.fixture(scope="module")
def synthetic_law(day):
    return value(day).law


def test_exact_positive_and_negative_quantities():
    law = as_law(joint(Fraction(1, 4)))
    value = 100 * trigger_range(law, 1.0, 21.0)["high"]
    # The ordinary call is constant. The two triggered calls pay on
    # complementary events. A common law must price the entire book.
    a = Leg("VIX_CALL_BELOW", -3, 21, 1)
    b = Leg("VIX_CALL_AT_OR_ABOVE", 2, 21, 1)
    c = Leg("VIX_CALL", -1, 21)
    whole = envelope(law, Book((a, b, c)))
    assert whole.summary["low"] == pytest.approx(-4 * value)
    assert whole.summary["high"] == pytest.approx(value)
    assert whole.summary["reference"] == pytest.approx(-1.5 * value)
    assert whole.summary["max_cash_gap"] < 1.0e-7
    for w in (whole.low, whole.high):
        audit(w)
        for m, p in zip(w.marginals, law.marginals, strict=True):
            np.testing.assert_allclose(m, p, atol=1e-10)


def test_offsets_and_degenerate_books():
    law = as_law(joint(0))
    c = Leg("VIX_CALL", -2, 21)
    for claim in [
        Book((c,)),
        Book((Leg("VIX_CALL_BELOW", 2, 21, 1), Leg("VIX_CALL_AT_OR_ABOVE", 2, 21, 1), c)),
        Book((Leg("VIX_CALL_BELOW", 4, 21, 0.1),)),
    ]:
        bounds = envelope(law, claim).summary
        assert bounds["low"] == pytest.approx(bounds["high"], abs=1.0e-10)
        assert bounds["low"] == pytest.approx(claim.pv(law))
        assert bounds["iterations"] == [0, 0]


def test_vanilla_inventory_cannot_remove_the_spread(synthetic_law):
    law = synthetic_law
    a = Book.from_frame(example())
    trigger = Book((a.legs[-1],))
    both = envelope(law, a)
    plain = envelope(law, trigger)
    for name in ("downside", "upside"):
        assert both.summary[name] == pytest.approx(plain.summary[name], abs=2e-6)
    for row in both.summary["attribution"][:2]:
        assert abs(row["change_at_low"]) + abs(row["change_at_high"]) < 1e-5
    assert both.summary["low"] + 1 < both.summary["high"]
    assert both.summary["free_low"] < both.summary["low"] - 1


def diverse_law():
    """Many nonzero states on a small support, for exhaustive comparisons."""
    source = as_law(joint(Fraction(1, 4)))
    x = np.array([0.9, 0.95, 1, 1.05, 1.1])
    v = np.array([13.0, 17.0, 23.0, 27.0, 30.0])
    y = np.sort(np.r_[0.5, 0.8, 0.88, x, 0.975, 1.025, 1.15, 1.25, 1.6])
    poly = Polygon((x, v, y), TAU)
    assert len(poly.i) == len(x) * len(v)
    p = np.zeros((len(x), len(v), len(y)))
    for k in range(len(y)):
        tri, weights, _ = poly.locate(fan(len(y), k))
        np.add.at(p, (poly.i[:, None], poly.j[:, None], tri), weights / p.size)
    w = source.w
    w = replace(w, x=replace(w.x, f=5000.0), v=replace(w.v, f=v.mean()), y=replace(w.y, f=5000.0))
    result = replace(source, grids=(x, v, y), w=w, p=p)
    audit(result)
    return result


def test_one_trigger_against_standalone_implementation():
    law = diverse_law()
    leg = Leg("VIX_CALL_BELOW", -3, 21.25, 4875)
    plain = envelope(law, Book((leg,)))
    q = trigger_range(law, leg.barrier / law.w.x.f, leg.strike)
    for end, other in (("low", "high"), ("high", "low")):
        assert abs(plain.summary[end] - 100 * leg.quantity * q[other]) < 1e-4


@pytest.mark.parametrize("barrier", [0.2, 0.93, 1.0, 1.01, 1.11])
def test_trigger_fast_bounds(barrier):
    law = diverse_law()
    expected = trigger_range(law, barrier, 21.0)
    result = conditional_bounds(law, barrier, 21.0)
    for field in [
        "reference",
        "free_low",
        "free_high",
        "low",
        "high",
        "low_witness",
        "high_witness",
    ]:
        assert result[field] == pytest.approx(expected[field], abs=2e-6)
    assert result["max_dual_gap"] <= 1e-6
    assert result["max_marginal_delta"] <= 2e-9


def test_arbitrary_signed_claim_against_full_state_lp():
    law = diverse_law()
    trade = Book(
        (
            Leg("VIX_CALL_BELOW", -2, 20.5, 4640),
            Leg("VIX_CALL_BELOW", 3, 22, 4875),
            Leg("VIX_CALL_AT_OR_ABOVE", -8, 25, 5160),
            Leg("SPX_CALL", 1, 5250),
        )
    )
    z = envelope(law, trade)
    m, a = geometry(law.grids)
    rhs = np.r_[np.concatenate(law.marginals), np.zeros(a.shape[0])]
    design = sp.vstack([m, a], format="csc")
    early, late = trade.components(law.w, law.grids)
    values = (early[:, :, None] + late[None, None, :]).ravel()
    for sign, key in [(1, "low"), (-1, "high")]:
        result = linprog(
            sign * values,
            A_eq=design,
            b_eq=1000 * rhs,
            method="highs-ipm",
            options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8},
        )
        assert result.success
        assert z.summary[key] == pytest.approx(sign * result.fun / 1000, abs=0.01)
        entries = z.summary["attribution"]
        assert sum(x["at_" + key] for x in entries) == pytest.approx(trade.pv(getattr(z, key)))
    assert z.summary["low"] <= trade.pv(law) <= z.summary["high"]


def test_cli_joint_book(tmp_path, capsys):
    folder = tmp_path / "one"
    cli.main(["example", str(folder)])
    capsys.readouterr()
    cli.main(
        [
            "book",
            str(folder / "options.csv"),
            str(folder / "positions.csv"),
            "--date",
            str(synthetic.ASOF.date()),
            "--bounds",
            "--json",
        ]
    )
    row = json.loads(capsys.readouterr().out)["portfolio"]
    book = row["fixed_marginals"]
    assert book["low"] < row["pv"] < book["high"]
    assert book["max_marginal_delta"] < 2e-9
    assert len(book["attribution"]) == 3
