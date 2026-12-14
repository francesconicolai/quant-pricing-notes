from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog

from spx_vix.bounds import hybrid
from spx_vix.certificate import as_law, joint
from spx_vix.conditionals import Polygon, fan
from spx_vix.law import TAU, geometry, payoff
from spx_vix.market_bounds import envelope
from spx_vix.transport import audit


def tiny():
    return as_law(joint(Fraction(1, 4)))


def test_exact_model_and_approximate_witnesses():
    law = tiny()
    fit = envelope(law, 1, 21)
    q = fit.summary
    assert q["widening_used"] == 0 and q["max_dual_gap"] < 1e-8
    assert q["low"] == pytest.approx(0, abs=1e-8)
    assert q["high"] == pytest.approx(1.0569491828)
    for name in ("low", "high"):
        model = getattr(fit, name)
        assert hybrid(model, 1, 21)["premium"] == pytest.approx(q[name], abs=1e-7)
        audit(model)


def test_inconsistent_quotes_and_widening():
    law = tiny()
    # Each early marginal is forced by its forward on this two-node support.
    # One visible quote centered 0.03 too high with a 0.01 half-spread
    # requires exactly 2.0 additional half-spreads on its own.
    # Strike 21 is below the forward. The visible premium is for the OTM put.
    fair = hybrid(law, 1.0, 21.0)["vanilla"] + 21.0 - law.w.v.f
    v = replace(
        law.w.v, k=np.array([21.0]), bid=np.array([fair + 0.02]), ask=np.array([fair + 0.04])
    )
    r = envelope(replace(law, w=replace(law.w, v=v)), 1, 21, explain=True).summary
    assert r["widening_low"] == pytest.approx(2.0, abs=1e-7)
    assert r["widening_high"] == pytest.approx(2.0, abs=1e-7)
    assert r["widening_used"] == pytest.approx(2.0001)
    assert r["max_witness_widening"] <= r["widening_used"] + 1e-7
    effect = r["quote_effects"]["widening"]
    assert effect["units"] == "half-spreads"
    assert effect["bound"] == pytest.approx(2.0)
    q = effect["terms"][0]
    assert (q["source"], q["strike"], q["right"], q["side"]) == ("VIX", 21.0, "P", "bid")
    assert q["coefficient"] == pytest.approx(100.0)
    assert q["tighter_half"] == pytest.approx(1.0)
    assert q["effective"] == q["observed"]
    assert effect["constant"] + q["amount"] == pytest.approx(2.0)


@pytest.mark.parametrize("which", ["affine", "convex", "random", "flat"])
def test_polygon_against_separate_linear_programs(which):
    y = np.r_[0.53, 0.8, 0.901, 1, 1.02, 1.06, 1.19, 1.8]
    x = np.array([0.8, 0.918, 0.97, 1.0, 1.02, 1.07, 1.2])
    v = np.array([6, 20, 30, 60, 90, 200.0])
    p = Polygon((x, v, y), TAU)
    g = dict(
        affine=np.log(y) * 3 + 2 * y,
        convex=np.maximum(1 - y, 0.0),
        random=np.random.default_rng(5).normal(size=len(y)),
        flat=np.zeros_like(y),
    )[which]
    nodes, weights, upper = p.oracle(g)
    got = (weights * g[nodes]).sum(1)
    for i, (a, b) in enumerate(zip(p.x, p.b, strict=True)):
        sol = linprog(-g, A_eq=p.basis.T, b_eq=[1, a, b], method="highs-ds")
        assert sol.success and -sol.fun == pytest.approx(got[i], abs=1e-8)
        assert -sol.fun <= upper[i] + 1e-8
    assert np.max(upper - got) < 1e-7
    assert len(fan(len(y), 3)) == len(y) - 2


def expanded():
    # Add unused atoms to all three axes and nonzero vanilla widths.
    source = tiny()
    x, v, y = source.grids
    grids = (
        np.sort(np.r_[x, 0.93, 1, 1.068]),
        np.sort(np.r_[v, 12, 20, 30, 55]),
        np.sort(np.r_[y, 0.8, 0.95, 1.0, 1.03, 1.11, 1.18]),
    )
    pad = np.zeros(tuple(map(len, grids)))
    pad[np.ix_(*(np.searchsorted(g, h) for g, h in zip(grids, source.grids, strict=True)))] = (
        source.p
    )
    w = source.w
    slices = {}
    for s, g, p in zip(w.legs, grids, source.marginals, strict=True):
        mesh = g[1:-1]
        a = replace(s, k=mesh)
        j = "XVY".index(s.kind)
        fair = payoff(a, source.grids[j]) @ p
        width = 0.025 if s.kind == "V" else 0.0005
        slices[s.kind.lower()] = replace(a, bid=np.maximum(fair - width, 0), ask=fair + width)
    return replace(source, grids=grids, w=replace(w, **slices), p=pad)


def direct(law, proxy, trigger, strike, custom=None):
    # Exhaustive Cartesian LP. No triangulation, column selection or
    # dual code from the solver being checked.
    x, v, y = law.grids
    marginal, cond = geometry(law.grids)
    mat = marginal.toarray()
    rows = []
    rhs = []
    i = 0
    for s, g in zip(law.w.legs, law.grids, strict=True):
        if proxy or s.kind != "X":
            block = payoff(s, g) @ mat[i : i + len(g)]
            rows.extend([block, -block])
            rhs.extend([s.ask, -s.bid])
        i += len(g)
    n = len(x) * len(v) * len(y)
    obj = np.broadcast_to(
        (x[:, None, None] < trigger) * np.maximum(0, v[None, :, None] - strike), law.p.shape
    ).ravel()
    if custom is not None:
        obj = custom(x[:, None, None], v[None, :, None], y[None, None, :]).ravel()
    eq = np.vstack(
        [np.ones(n), x @ mat[: len(x)], v @ mat[len(x) : len(x) + len(v)], cond.toarray()]
    )
    result = []
    for sign in (1, -1):
        r = linprog(
            sign * obj,
            A_eq=eq,
            b_eq=np.r_[1.0, 1.0, law.w.v.f, np.zeros(cond.shape[0])],
            A_ub=np.vstack(rows),
            b_ub=np.concatenate(rhs),
            method="highs-ds",
            options=dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9),
        )
        assert r.success
        result.append(sign * r.fun)
    return result


@pytest.mark.parametrize("proxy", [False, True])
@pytest.mark.parametrize("trigger,strike", [(0.97, 16), (1.01, 22.5), (1.15, 23)])
def test_range_against_full_three_dimensional_lp(proxy, trigger, strike):
    law = expanded()
    r = envelope(law, trigger, strike, proxy=proxy)
    q = r.summary
    assert q["reference_within_bands"] and q["widening_used"] == 0
    expected = direct(law, proxy, trigger, strike)
    np.testing.assert_allclose([q["low"], q["high"]], expected, atol=2e-5)
    assert q["low"] - 1e-7 <= q["reference"] <= q["high"] + 1e-7


@pytest.mark.parametrize("proxy", [False, True])
def test_mixed_signed_cash_range_matches_full_lp(proxy):
    from spx_vix.portfolio import Book, Leg

    model = expanded()
    book = Book(
        (Leg("VIX_CALL_BELOW", -3, 21.0, 1.0), Leg("VIX_PUT", 1, 20.0), Leg("SPX_PUT", -7, 1.03))
    )

    def f(x, v, y):
        return 100 * (
            -3 * (x < 1.0) * np.maximum(v - 21.0, 0)
            + np.maximum(20.0 - v, 0)
            - 7 * np.maximum(1.03 - y, 0)
        )

    assert book.pv(model) == pytest.approx(model.pv(f))
    result = envelope(model, book=book, proxy=proxy)
    baseline = direct(model, proxy, 1, 21, custom=f)
    np.testing.assert_allclose(
        [result.summary["low"], result.summary["high"]], baseline, atol=0.015
    )
    assert result.summary["currency"] == "USD"
    for side in ("low", "high"):
        scenario = getattr(result, side)
        assert scenario.pv(f) == pytest.approx(result.summary[side + "_witness"], abs=1e-6)


@pytest.mark.parametrize("lots", [-3, 3])
def test_quote_effect_for_signed_book_and_independent_repricing(lots):
    from spx_vix.portfolio import Book, Leg

    # Narrow the visible put at 20 so both bounds for the call use
    # that quote, plus a fixed parity adjustment for the forward.
    law = expanded()
    v = law.w.v
    j = int(np.flatnonzero(v.k == 20.0)[0])
    mid = 0.5 * (v.bid[j] + v.ask[j])

    def with_shift(shift):
        bid, ask = v.bid.copy(), v.ask.copy()
        bid[j], ask[j] = mid - 0.01 + shift, mid + 0.01 + shift
        return replace(law, w=replace(law.w, v=replace(v, bid=bid, ask=ask)))

    book = Book((Leg("VIX_CALL", lots, 20.0),))
    q = envelope(with_shift(0), book=book, explain=True).summary
    assert q["widening_used"] == 0
    for edge in ["low", "high"]:
        effect = q["quote_effects"][edge]
        assert effect["units"] == "USD"
        assert effect["bound"] == pytest.approx(q[edge], abs=1e-6)
        assert effect["constant"] + sum(t["amount"] for t in effect["terms"]) == pytest.approx(
            q[edge]
        )
        active = effect["terms"][0]
        side = "bid" if (lots > 0) == (edge == "low") else "ask"
        assert (active["strike"], active["right"], active["side"]) == (20, "P", side)
        assert active["coefficient"] == pytest.approx(100 * lots)
        assert active["tighter_half"] == pytest.approx(3 if edge == "low" else -3)
        for shift in [-0.001, 0.001]:
            # Repeat from scratch as a full Cartesian LP.
            prices = direct(
                with_shift(shift),
                False,
                1.0,
                20.0,
                custom=lambda x, v, y: (
                    100 * lots * np.maximum(v - 20.0, 0.0) + np.zeros_like(x + y)
                ),
            )
            predicted = effect["bound"] + active["coefficient"] * shift
            assert prices[int(edge == "high")] == pytest.approx(predicted, abs=1e-6)


@pytest.mark.parametrize("proxy", [False, True])
def test_supporting_quote_values_for_hybrid(proxy):
    law = expanded()
    q = envelope(law, 1.15, 21, proxy=proxy, explain=True).summary
    for edge in ("low", "high"):
        e = q["quote_effects"][edge]
        assert e["units"] == "points"
        assert e["constant"] + e["quote_total"] == pytest.approx(e["bound"], abs=1e-7)
        for term in e["terms"]:
            assert term["listed"] or proxy
            assert (1 if edge == "low" else -1) * term["tighter_half"] >= 0


@pytest.mark.parametrize("proxy", [False, True])
def test_refine_trigger_boundary_and_payoff_strikes_against_enumeration(proxy):
    from spx_vix.portfolio import Book, Leg

    law = expanded()
    book = Book(
        (
            Leg("VIX_CALL_BELOW", -2, 21.5, 0.993),
            Leg("VIX_CALL_AT_OR_ABOVE", 1, 21.5, 0.993),
            Leg("SPX_PUT", 4, 1.035),
        )
    )
    before = envelope(law, proxy=proxy, book=book).summary
    result = envelope(law, proxy=proxy, book=book, refine=True, explain=True)
    x, v, y = result.low.grids
    assert 0.993 in x and 0.993 * 0.9999 in x and 0.993 * 1.0001 in x
    assert 21.5 in v and 1.035 in y
    assert result.summary["widening_used"] == before["widening_used"] == 0
    assert result.summary["low"] <= before["low"] + 0.01
    assert result.summary["high"] >= before["high"] - 0.01

    def f(x, v, y):
        return 100 * (
            np.where(x < 0.993, -2.0, 1.0) * np.maximum(v - 21.5, 0.0)
            + 4.0 * np.maximum(1.035 - y, 0.0)
        )

    expected = direct(result.low, proxy, 1.0, 21.0, custom=f)
    np.testing.assert_allclose([result.summary["low"], result.summary["high"]], expected, atol=0.02)


def test_refine_adds_both_sides_of_an_unquoted_trigger():
    law = expanded()
    a = envelope(law, 0.972, 22.0, refine=True)
    assert 0.972 in a.high.grids[0] and 22.0 in a.high.grids[1]
    expected = direct(a.high, False, 0.972, 22.0)
    np.testing.assert_allclose([a.summary["low"], a.summary["high"]], expected, atol=2.0e-5)


def test_grid_refinement_and_bad_inputs():
    law = expanded()
    s = law.w.v
    k = np.r_[s.k, 33]
    extra = replace(s, k=k, bid=np.r_[s.bid, 0.0], ask=np.r_[s.ask, 10.0])
    source = replace(law, w=replace(law.w, v=extra))
    r = envelope(source, 1.0, 21.0, refine=True)
    assert 33 in r.low.grids[1] and 33 in r.high.grids[1]
    with pytest.raises(ValueError):
        Polygon((np.array([1]), np.array([20.0]), np.array([1, 1, 2])), TAU)
    with pytest.raises(ValueError):
        envelope(source, trigger=0)
