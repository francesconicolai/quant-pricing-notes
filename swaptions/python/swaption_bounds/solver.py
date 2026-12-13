#!/usr/bin/env python3
"""Swaption consistency, five-leg certificates and two-exercise bounds.

Requires Python 3.10+, numpy and scipy. Run python swaption_bounds.py to test.
Run python swaption_bounds.py --examples examples to create editable JSON files.
Run python swaption_bounds.py examples/blocks.json --witness trees.json to export
numerical models attaining the bounds. The example book uses present values
in bp of base notional. For unconditional fixed premiums payable in the future,
set premium_basis to forward and give premium_df on EVERY quote. Supply actual
discount factors for the premium payment dates. Strikes use decimals. See the accompanying paper for proofs.

discounts[i] = today's T_i zero price, T_0 is the first exercise (not today).
accruals[j-1] = coupon accrual from T_(j-1) to T_j, m = second exercise index.
ratios = [lower,upper] or one such pair per period, constraints on adjacent
discount-factor ratios at both decision dates. The curve and bonds are frictionless.
S,L,F denote T_0 into [0,m], T_0 into [0,n], T_m into [m,n]. M (optional)
is a T_0 midcurve on [m,n]. P/R denote payer/receiver. Inputs are physical
single-curve options with exercise at start and no payment lag, except for M.
The target is a payer midcurve and a coterminal payer Bermudan with the same K.
The optional metadata checked below can reject some unsupported conventions.
Omitted fields assume the contracts above. This tool cannot verify actual
confirmation dates, exercise rules, settlement or funding. Inputs are prices,
never volatilities. The scanner uses quoted instruments only, without parity.
It applies only to m=1,n=2 and requires no numerical ratio bounds. It is sufficient
for finding violations, not a complete test on sparse books. The LP checks the
whole finite book under its stated ratio bounds. No market data are downloaded.
"""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

BP = 10000.0
TOL = 2e-5  # bp, error tolerance when reconstructing a numerical solution


def present_values(book):
    """Normalize unconditional premiums once. Reject declared mismatches."""
    expected = {"settlement": "physical", "payment_lag": 0, "exercise_lag": 0,
                "single_curve": True, "matched_schedule": True, "unit": "premium_bp"}
    for key, value in expected.items():
        if book.get(key, value) != value:
            raise ValueError(f"Unsupported {key}. Required setting for this model is {value!r}.")
    basis = book.get("premium_basis", "pv")
    if basis == "pv":
        if any("premium_df" in q for q in book["quotes"]):
            raise ValueError("Remove premium_df for pv inputs to avoid double discounting.")
        return book
    if basis != "forward":
        raise ValueError("premium_basis must be pv or forward.")
    rows = []
    for q in book["quotes"]:
        row = q.copy()
        df = row.pop("premium_df", None)
        if df is None or not math.isfinite(df) or df <= 0:
            raise ValueError("Every forward premium needs a positive finite premium_df.")
        for field in ("bid", "ask"):
            row[field] = float(Fraction(str(df)) * Fraction(str(row[field])))
        rows.append(row)
    return dict(book, quotes=rows, premium_basis="pv")


def parse(book):
    p = np.asarray(book["discounts"], dtype=float)
    delta = np.asarray(book["accruals"], dtype=float)
    n, m = len(delta), book["m"]
    lim = np.asarray(book["ratios"], dtype=float)
    if lim.shape == (2,):
        lim = np.tile(lim, (n, 1))
    if not isinstance(m, int) or not 0 < m < n or p.shape != (n + 1,):
        raise ValueError("Need 0<m<n, n accruals and n+1 discount factors.")
    if delta.ndim != 1 or lim.shape != (n, 2):
        raise ValueError("Check accruals and adjacent ratio bounds.")
    if any(not np.all(np.isfinite(z) & (z > 0)) for z in (p, delta, lim)):
        raise ValueError("Positive, finite discounts, accruals and limits required.")
    if np.any(lim[:, 0] > lim[:, 1]):
        raise ValueError("Ratio bounds out of order.")
    if not math.isfinite(book["strike"]):
        raise ValueError("Invalid target strike.")
    for j, q in enumerate(book["quotes"]):
        if q["leg"] not in ("S", "L", "M", "F") or q["side"] not in ("P", "R"):
            raise ValueError(f"Bad leg/side at quote {j}.")
        if not all(math.isfinite(q[s]) for s in ("strike", "bid", "ask")):
            raise ValueError(f"Non-finite quote {j}.")
        if not 0 <= q["bid"] <= q["ask"]:
            raise ValueError(f"Bad bid/ask in quote {j}.")
    return p, delta, n, m, lim


def quote(leg, side, strike, mid, half=0.0):
    return dict(leg=leg, side=side, strike=float(strike),
                bid=max(0.0, float(mid - half)), ask=max(0.0, float(mid + half)))


def five_legs(book):
    """Best directly quoted two-tail certificate, using exact decimal arithmetic.

    For a late strike z, choose short and long payer strikes and short and long
    receiver strikes. The short-leg threshold must be at least the long-leg
    threshold on each side. The two long-leg tail intervals must be disjoint.
    Greedy selection for the short leg is exact conditional on the long leg.
    """
    book = present_values(book)
    parse(book)
    if len(book["accruals"]) != 2 or book["m"] != 1:
        return None
    f = lambda v: Fraction(str(v))
    alpha, beta = map(f, book["accruals"])
    c = alpha / beta
    rows = book["quotes"]

    def group(leg, side):
        return [(i, f(q["strike"]), f(q["bid"]), f(q["ask"]))
                for i, q in enumerate(rows) if q["leg"] == leg and q["side"] == side]

    best = None
    for iz, z, _, ask in group("F", "P"):
        a = 1 + beta * z
        if a <= 0:
            continue
        k = c + 1 / a

        def candidates(side):
            sign = 1 if side == "P" else -1
            shorts = []
            for i, x, bid, offer in group("S", side):
                denom = 1 + c + alpha * x
                if denom > 0:
                    s = k / denom
                    credit = -sign * a * s * (offer if sign == 1 else bid)
                    shorts.append((s, credit, i))
            for j, y, bid, offer in group("L", side):
                if 1 + beta * y <= 0:
                    continue
                t = 1 / (1 + beta * y)
                match = max(((v, s, i) for s, v, i in shorts if s >= t), default=None)
                if match is None:
                    continue
                value, s, i = match
                value += sign * a * t * (bid if sign == 1 else offer)
                yield t, value, [(i, sign * a * s), (j, -sign * a * t)]

        receivers = list(candidates("R"))
        for t, v, legs in candidates("P"):
            choice = max(((u, rlegs) for w, u, rlegs in receivers if w >= t), default=None)
            if choice is None:
                continue
            u, rlegs = choice
            credit = v + u - ask
            if best is None or credit > best[0]:
                best = (credit, legs + rlegs + [(iz, Fraction(1))])
    if best is None:
        return None
    credit, trades = best
    ticket = []
    for i, units in trades:
        q = rows[i]
        ticket.append(dict(row=i, leg=q["leg"], side=q["side"], strike=q["strike"],
                           units=float(units), exact_units=str(units),
                           price_bp=q["ask"] if units > 0 else q["bid"]))
    return dict(credit_bp=float(credit), positive=bool(credit > f(1e-9)), ticket=ticket)


class LP:
    """Tiny sparse LP assembler. Linear expressions are dicts of coefficients."""
    def __init__(self):
        self.nvar = 0
        self.eq, self.ub = [], []

    def variables(self, count):
        start = self.nvar
        self.nvar += count
        return list(range(start, self.nvar))

    def le(self, row, value=0.0):
        self.ub.append((row, value))

    def equal(self, row, value):
        self.eq.append((row, value))

    def solve(self, objective):
        def matrix(rows):
            i, j, v, b = [], [], [], []
            for r, (expr, rhs) in enumerate(rows):
                b.append(rhs)
                for col, val in expr.items():
                    if val:
                        i.append(r)
                        j.append(col)
                        v.append(val)
            return coo_matrix((v, (i, j)), shape=(len(rows), self.nvar)).tocsr(), np.array(b)
        ae, be = matrix(self.eq)
        au, bu = matrix(self.ub)
        costs = np.zeros(self.nvar)
        for j, weight in objective.items():
            costs[j] = weight
        return linprog(costs, A_ub=au, b_ub=bu, A_eq=ae, b_eq=be, bounds=(0, None),
                       method="highs-ipm", options={"primal_feasibility_tolerance": 1e-9,
                                                "dual_feasibility_tolerance": 1e-9})


def add(dest, src, mult=1.0):
    for i, v in src.items():
        dest[i] = dest.get(i, 0.0) + mult * v
    return dest


def solve(book, target="bermudan", high=False, witness=False):
    """Sharp compact-support bounds by state-price aggregation, no rate grid."""
    book = present_values(book)
    p, delta, n, m, lim = parse(book)
    quotes, K = book["quotes"], book["strike"]
    if target not in ("midcurve", "bermudan", "feasible"):
        raise ValueError(target)
    ranges = {"S": (0, m), "L": (0, n), "M": (m, n), "F": (m, n)}
    strikes = {s: {q["strike"] for q in quotes if q["leg"] == s} for s in ranges}
    if target == "bermudan":
        strikes["F"].add(K)
    edges = {s: [-math.inf] + sorted(st) + [math.inf] for s, st in strikes.items()}
    cells = {s: list(zip(t, t[1:])) for s, t in edges.items()}
    model, obj, nodes = LP(), {}, []
    initial = [{} for _ in p]
    premiums = [{} for _ in quotes]
    later = [(i, q) for i, q in enumerate(quotes) if q["leg"] == "F"]
    early = [(i, q) for i, q in enumerate(quotes) if q["leg"] != "F"]

    def bonds(first):
        b = [None] * first + model.variables(n + 1 - first)
        for j in range(first + 1, n + 1):
            lo, hi = lim[j - 1]
            model.le({b[j]: 1, b[j - 1]: -hi})
            model.le({b[j]: -1, b[j - 1]: lo})
        return b

    def swap(b, s, rate):
        a, e = ranges[s]
        row = {b[a]: 1.0, b[e]: -1.0}
        for j in range(a + 1, e + 1):
            row[b[j]] = row.get(b[j], 0.0) - rate * delta[j - 1]
        return row

    def restrict(b, s, interval):
        lo, hi = interval
        if math.isfinite(lo):
            model.le(add({}, swap(b, s, lo), -1))
        if math.isfinite(hi):
            model.le(swap(b, s, hi))

    def option(b, s, interval, rate, side):
        lo, hi = interval
        if rate <= lo:
            return swap(b, s, rate) if side == "P" else {}
        if rate >= hi:
            return add({}, swap(b, s, rate), -1) if side == "R" else {}
        raise AssertionError("Missing option kink.")

    # Upper bound: reveal the optimal exercise label at the first date.
    # Lower bound: pooling a cell weakly decreases the value of the max.
    labels = [0, 1] if high and target != "feasible" else [None]
    for s_cell, l_cell, m_cell, choice in product(cells["S"], cells["L"], cells["M"], labels):
        region = dict(S=s_cell, L=l_cell, M=m_cell)
        b = bonds(0)
        for j, ix in enumerate(b):
            initial[j][ix] = 1.0
        for s, interval in region.items():
            restrict(b, s, interval)
        for i, q in early:
            s = q["leg"]
            add(premiums[i], option(b, s, region[s], q["strike"], q["side"]), BP)
        children, continuation = [], {}
        for f_cell in cells["F"]:
            w = bonds(m)
            children.append(w)
            restrict(w, "F", f_cell)
            for i, q in later:
                add(premiums[i], option(w, "F", f_cell, q["strike"], q["side"]), BP)
            if target == "bermudan":
                add(continuation, option(w, "F", f_cell, K, "P"), BP)
        for j in range(m, n + 1):
            row = {w[j]: 1.0 for w in children}
            row[b[j]] = -1.0
            model.equal(row, 0.0)
        nodes.append((b, children))
        if target == "feasible":
            continue
        intrinsic = add({}, swap(b, "L" if target == "bermudan" else "M", K), BP)
        if high:
            add(obj, intrinsic if choice else continuation, -1)
        else:
            v = model.variables(1)[0]
            obj[v] = 1
            model.le(add({v: -1.0}, intrinsic))
            model.le(add({v: -1.0}, continuation))
    for row, price in zip(initial, p):
        model.equal(row, price)
    for row, q in zip(premiums, quotes):
        if q["bid"] == q["ask"]:
            model.equal(row, q["bid"])
        else:
            model.le(row, q["ask"])
            model.le(add({}, row, -1), -q["bid"])
    result = model.solve(obj)
    if result.status == 2:
        return {"feasible": False}
    if not result.success:
        raise RuntimeError(result.message)
    val = (-1 if high else 1) * result.fun

    # Reprice the original non-linear options from the solution, independently
    # of the cell bookkeeping and decision labels. Values stay in state prices.
    def raw(b, leg, rate, side="P"):
        start, end = ranges[leg]
        pv = b[start] - b[end] - rate * np.dot(delta[start:end], b[start + 1:end + 1])
        return BP * max(0.0, pv if side == "P" else -pv)

    def check_bounds(b, first):
        for j in range(first + 1, n + 1):
            lo, hi = lim[j - 1]
            if not lo * b[j - 1] - 2e-8 <= b[j] <= hi * b[j - 1] + 2e-8:
                raise ArithmeticError("Bond bounds violated.")

    fitted = np.zeros(len(quotes))
    curve = np.zeros_like(p)
    price, tree = 0.0, []
    for bi, wi in nodes:
        # Remove solver dust before either repricing or exporting the tree.
        # A tiny strictly positive parent with no child is not a valid state.
        eps = 1e-10 * min(p)
        b = result.x[bi]
        children = [np.r_[np.zeros(m), result.x[w[m:]]] for w in wi if result.x[w[m]] > eps]
        if b[0] <= eps:
            if max(abs(b)) > 2e-9 or any(max(abs(w)) > 2e-9 for w in children):
                raise ArithmeticError("Material PV at a negligible parent state.")
            continue
        if not children or min(b) <= 0 or any(min(w[m:]) <= 0 for w in children):
            raise ArithmeticError("Inconsistent positive support. Check numerical conditioning.")
        if witness:
            # Verify normalized curves as well as absolute pricing equations.
            for v, first in [(b,0)] + [(w,m) for w in children]:
                r = v[first+1:] / v[first:-1]
                if np.any(r < lim[first:,0]-2e-6) or np.any(r > lim[first:,1]+2e-6):
                    raise ArithmeticError("A normalized witness violates the ratio limits.")
            if np.max(abs(np.sum(children,axis=0)[m:]/b[m:] - 1)) > 2e-6:
                raise ArithmeticError("Witness conditional bond prices are ill-conditioned.")
        check_bounds(b, 0)
        for w in children:
            check_bounds(w, m)
        if np.max(np.abs(np.sum(children, axis=0)[m:] - b[m:])) > 2e-8:
            raise ArithmeticError("Time consistency failed.")
        curve += b
        for i, q in early:
            fitted[i] += raw(b, q["leg"], q["strike"], q["side"])
        for i, q in later:
            fitted[i] += sum(raw(w, "F", q["strike"], q["side"]) for w in children)
        if target == "bermudan":
            price += max(raw(b, "L", K), sum(raw(w, "F", K) for w in children))
        elif target == "midcurve":
            price += raw(b, "M", K)
        if witness:
            tree.append({"parent_state_prices": b.tolist(),
                         "child_state_prices_from_m": [w[m:].tolist() for w in children]})
    err = max([0.0] + [max(q["bid"] - v, v - q["ask"]) for q, v in zip(quotes, fitted)])
    if np.max(abs(curve - p)) > 2e-8 or err > TOL or abs(price - val) > TOL:
        raise ArithmeticError(f"Repricing error: value={val}, from tree={price}, quote error={err}")
    out = dict(feasible=True, value_bp=float(price), max_quote_error_bp=float(err),
               variables=model.nvar, parent_cells=len(nodes))
    if witness:
        out.update(tree=tree, fitted_bp=fitted.tolist())
    return out


def audit(book, witness=False):
    book = present_values(book)
    parse(book)
    out = dict(five_leg=five_legs(book))
    out["feasible"] = solve(book, "feasible")["feasible"]
    if out["feasible"]:
        for name in ("midcurve", "bermudan"):
            out[name] = {key: solve(book, name, hi, witness)
                         for key, hi in (("low", False), ("high", True))}
    return out


def floor_atomic(x, px, y, py, a, c, numeraire):
    """Quantile integral for discrete X,Y. a=1+beta*z, c=alpha/beta."""
    if any(not math.isfinite(t) or t <= 0 for t in (a,c,numeraire)):
        raise ValueError("Need positive, finite a, c, numeraire.")
    def dist(values, weights):
        v, w = np.array(values, float), np.array(weights, float)
        if (v.ndim != 1 or w.ndim != 1 or len(v) != len(w)
                or not np.all(np.isfinite(w)) or not np.all(np.isfinite(v))
                or np.any(v <= 0) or np.any(w < 0) or abs(sum(w)-1) > 1e-11):
            raise ValueError("Invalid discrete law.")
        i = np.argsort(v)
        cdf = np.cumsum(w[i]/sum(w))
        cdf[-1] = 1.
        return v[i], cdf
    x, fx = dist(x, px)
    y, fy = dist(y, py)
    grid = np.unique(np.clip(np.r_[0., fx, fy, 1.], 0., 1.))
    mid = (grid[:-1] + grid[1:]) / 2
    xx = x[np.minimum(np.searchsorted(fx, mid), len(x) - 1)]
    yy = y[np.minimum(np.searchsorted(fy, mid), len(y) - 1)]
    return float(BP * numeraire * a * np.dot(np.diff(grid), np.maximum((c + 1/a) * xx - yy, 0)))


def toy():
    r, d = .96, .002
    x = np.array([.95, .96, .97]) / (1 + r)
    y = np.array([.948, .962, .968])
    mass = np.array([.25, .50, .25])
    h, w = d / x[0], x[0] / (4 * np.dot(x, mass))
    return r, x, y, mass, np.array([r - h, r, r + h]), np.array([w, 1-2*w, w])


def example_quote(leg, side, K, repair=False):
    r, x, y, mass, b, prob = toy()
    sign, num = (1 if side == "P" else -1), r * (1 + r)
    if leg == "F" and not repair:
        return BP * r*r * np.dot(prob, np.maximum(sign * (1 - (1+K)*b), 0.0))
    pay = {"S": 1-(2+K)*x, "L": 1-(1+K)*y, "F": x-(1+K)*(y-x)}[leg]
    return BP * num * np.dot(mass, np.maximum(sign * pay, 0))


def example_book(repair=False, half=0.0, step=25, ticket_only=False):
    r = .96
    keys = [("S","P",425), ("L","P",425), ("S","R",325), ("L","R",375), ("F","P",425)]
    if not ticket_only:
        keys = list(product(("S","L","F"), ("P","R"), range(100,801,step)))
    quotes = [quote(s, t, k/BP, example_quote(s, t, k/BP, repair), half) for s,t,k in keys]
    return dict(discounts=[r, r*r, r**3], m=1, accruals=[1,1], ratios=[.75,1.1],
                strike=1/r-1, quotes=quotes)


def blocks(half=0.0, step=2, target=.05):
    """Synthetic annual 1y into 5y/10y and 6y into 5y, from a known tree."""
    n, m = 10, 5
    rates = np.array([.016, .025, .032, .040, .047, .054, .065])
    weights = np.array([.05, .1, .2, .3, .2, .1, .05])
    shock = np.array([-.012, -.006, 0, .006, .012])
    cond = np.array([.1, .2, .4, .2, .1])
    early = (weights / 1.04)[:, None] * (1 + rates[:, None]) ** (-np.arange(m+1))
    tail = .04 + .65 * (rates[:, None] - .04) + shock[None, :]
    late = (early[:, -1, None] * cond)[:, :, None] * (1 + tail[:, :, None]) ** (-np.arange(n-m+1))
    early = np.c_[early, late[:, :, 1:].sum(axis=1)]
    rows = []
    for leg, b in [("S",early[:, :m+1]), ("L",early), ("F",late.reshape(-1,n-m+1))]:
        for j in range(-4,5,step):
            k = .04+.005*j
            mid = BP*np.maximum(b[:,0]-b[:,-1]-k*b[:,1:].sum(axis=1),0).sum()
            rows.append(quote(leg, "P", k, mid, half))
    book = dict(discounts=early.sum(axis=0).tolist(), m=m, accruals=[1]*n,
                ratios=[.85,1.05], strike=target, quotes=rows)
    e = np.maximum(early[:,0]-early[:,-1]-target*early[:,1:].sum(axis=1),0)
    f = np.maximum(late[:,:,0]-late[:,:,-1]-target*late[:,:,1:].sum(axis=2),0).sum(axis=1)
    mid = np.maximum(early[:,m]-early[:,-1]-target*early[:,m+1:].sum(axis=1),0)
    return book, dict(european_L=BP*e.sum(), european_F=BP*f.sum(),
                      midcurve=BP*mid.sum(), bermudan=BP*np.maximum(e,f).sum())


def random_checks(count=32):
    """Compare the analytic floor with a separate LP on random finite smiles.

    Use unequal coupon accruals. The support is chosen to include the common-rank
    model. Perturb the later smile by mean-preserving noise for a feasible check.
    """
    rng = np.random.default_rng(47031)
    error = 0.
    for _ in range(count):
        alpha, beta = rng.uniform(.65, 1.2, 2)
        c = alpha/beta
        p0 = float(rng.uniform(.90,1.02))
        u = np.sort(rng.uniform(.93,1.02,3))
        x = u/(1+c*u)
        y = np.sort(x*(c+rng.uniform(.94,1.01,3)))
        weights = rng.dirichlet([3,3,3])
        num = p0/(1-c*(weights@x))
        p1, p2 = num*(weights@x), num*(weights@(y-c*x))
        h = rng.uniform(.95,1.01)
        K = (1/h-1)/beta
        formula = floor_atomic(x,weights,y,weights,1/h,c,num)
        data = dict(accruals=[alpha,beta], m=1, discounts=[p0,p1,p2],
                    ratios=[.55,1.6], strike=K, quotes=[])
        for leg, law, coeff, shift in [("S",x,alpha,1+c),("L",y,beta,1)]:
            knots = (1/law-shift)/coeff
            for k in np.r_[knots, (knots[1:]+knots[:-1])/2, knots[0]+.01, knots[-1]-.01]:
                v = BP*num*(weights@np.maximum(1-(shift+coeff*k)*law,0.))
                data["quotes"].append(quote(leg,"P",k,v))
        floor_lp = solve(data,"midcurve")["value_bp"]
        error = max(error,abs(formula-floor_lp))
        assert abs(formula-floor_lp) < TOL
        v = y/x-c
        for k in [-.015, .02, K, .08]:
            payoff = sum(np.maximum(1-(1+beta*k)*(v+j),0.) for j in (-.003,.003))/2
            cash = BP*num*((weights*x)@payoff)
            data["quotes"].append(quote("F","P",k,cash))
        assert solve(data,"feasible")["feasible"]
    print(f"{count} independent comparisons. Maximum floor error {error:.3g} bp.")


def check_coupons(ticket):
    """Prove both coefficient identities of the coupon hedge in rational arithmetic."""
    def get(leg, side):
        t = next(q for q in ticket if q["leg"] == leg and q["side"] == side)
        return Fraction(str(t["strike"])), abs(Fraction(t["exact_units"]))
    z, size = get("F", "P")
    assert size == 1
    for first, second in (("P","P"), ("R","R"), ("R","P")):
        x, short = get("S", first)
        y, long = get("L", second)
        # Coupon 1 = (short-long)*G1 + constant.
        # Coupon 2 = (1-long)*G2 + long*(1+y) - (1+z).
        # Thus the final balance is (short-long)*(G1+1)*G2.
        assert long * (1 + y) == 1 + z
        assert short * (2 + x) == 2 + z
        assert -short * (1+x) + long * (1+y) + 1 - long == short - long
        assert short >= long
    print("All three assigned coupon cases pass exact rational checks.")


def check_example():
    r, x, y, p, b, q = toy()
    a, num = 1/r, r*(1+r)
    fair = floor_atomic(x,p,y,p,a,1,num)
    seen = example_quote("F","P",a-1)
    assert abs(fair-19.6)<1e-9 and abs(seen-9.8)<1e-9
    # Every same-strike inequality follows by piecewise linearity.
    knots = np.unique(np.r_[0,1/x-2,1/y-1,1/b-1,.12])
    for side in ("P","R"):
        for K in knots:
            cost = sum(example_quote(s,side,K) for s in ("S","F"))-example_quote("L",side,K)
            assert cost > -1e-8
    # Exact proof in the note. Also test all t breakpoints for 4001 choices of h.
    h = b[-1]-r
    for u in np.linspace(-1.2*h,1.2*h,4001):
        ax = (1+r+u)*x
        t = np.r_[0, y, ax, 2.0][:,None]
        D = (np.maximum(t-y,0)-np.maximum(t-ax,0))@p
        V = np.dot(x,p)*np.dot(q,np.maximum(r+u-b,0))
        assert max(D.max(), D[-1]-D.min()) <= V+1e-12
    print(f"Later observed {seen:.6f}, sharp floor {fair:.6f} bp.")
    for step in (25,50,100):
        out = five_legs(example_book(step=step))
        print(f"{step} bp strike spacing, best five-leg credit {out['credit_bp']:.9f} bp")
    bad = example_book(half=.5, ticket_only=True)
    out = audit(bad)
    assert not out["feasible"] and out["five_leg"]["credit_bp"] > 4.9
    check_coupons(out["five_leg"]["ticket"])
    # The same PV expressed as unconditional deferred premiums at two dates.
    forwarded = dict(bad, premium_basis="forward", quotes=[])
    for q in bad["quotes"]:
        df = bad["discounts"][int(q["leg"]=="F")]
        forwarded["quotes"].append(dict(q, bid=q["bid"]/df,ask=q["ask"]/df,premium_df=df))
    net = five_legs(forwarded)["credit_bp"]
    assert abs(net-out["five_leg"]["credit_bp"])<1e-10
    for setting in (dict(payment_lag=2),dict(exercise_lag=2),dict(settlement="cash"),
                    dict(single_curve=False),dict(matched_schedule=False),dict(unit="volatility"),
                    dict(premium_basis="forward")):
        try:
            five_legs(dict(bad,**setting))
        except ValueError:
            continue
        raise AssertionError(f"Expected rejection for {setting}")
    print(json.dumps(out,indent=2))
    # The repaired smile is generated by the quantile construction, no extra noise.
    good = example_book(repair=True,step=50)
    assert solve(good, "feasible")["feasible"]
    # Knots alone do not pin a law. Also quote one point inside each linear
    # segment and exterior prices to force both tails. Compare the LP floor.
    small = example_book()
    small["quotes"] = [quote(s,"P",v,example_quote(s,"P",v)) for s,vs in
                       [("S",1/x-2),("L",1/y-1)] for v in np.r_[0.,vs,(vs[:-1]+vs[1:])/2,.1]]
    low = solve(small,"midcurve")["value_bp"]
    assert abs(low-fair)<TOL
    print(f"Independent midcurve LP lower bound {low:.8f} bp.")
    for step, half in [(4,0),(2,0),(2,.5)]:
        book, known = blocks(half, step)
        calc = audit(book, True)
        assert calc["feasible"]
        print(f"{len(book['quotes'])} quotes, half-spread {half}, source values {json.dumps(known)}")
        for s in ("midcurve","bermudan"):
            lo, hi = (calc[s][k]["value_bp"] for k in ("low","high"))
            print(f"  {s}: [{lo:.8f}, {hi:.8f}] bp")
            assert lo-TOL <= known[s] <= hi+TOL
    random_checks()
    print("All checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("book",nargs="?",type=Path)
    parser.add_argument("--witness",type=Path,help="JSON output including extremal trees.")
    parser.add_argument("--examples",type=Path,help="Create example JSON books.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep assertion checks active.")
    if args.examples:
        args.examples.mkdir(parents=True,exist_ok=True)
        for name, data in [("blocks",blocks()[0]),("ticket",example_book(half=.5,ticket_only=True)),
                           ("full",example_book()),("repaired",example_book(True,step=50))]:
            (args.examples / (name+".json")).write_text(json.dumps(data,indent=2)+"\n",encoding="ascii")
    if args.book:
        data = json.loads(args.book.read_text(encoding="utf-8"))
        result = audit(data,bool(args.witness))
        payload = json.dumps(result,indent=2,allow_nan=False)+"\n"
        if args.witness:
            args.witness.write_text(payload,encoding="ascii")
            print("Saved",args.witness)
        else:
            print(payload,end="")
    elif args.witness:
        parser.error("--witness needs a book")
    elif not args.examples:
        check_example()


if __name__ == "__main__":
    main()
