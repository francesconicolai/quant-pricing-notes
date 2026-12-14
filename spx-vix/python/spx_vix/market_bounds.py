"""Hybrid payoff limits under bid and ask constraints on a specified finite support.

Optimize over all marginal prices within the displayed bands. Find the
least common relaxation if the bands and conditional identities conflict.
Each reported extremum has an attainable law and a checked dual bound.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog

from .bounds import hybrid
from .conditionals import Polygon, fan
from .law import TAU, Law, payoff
from .transport import audit

SCALE = 10000.0


@dataclass
class Extreme:
    objective: float
    lower: float
    law: Law
    widening: float
    iterations: int
    cash: float
    correction: float
    dual: np.ndarray

    @property
    def gap(self):
        return self.objective - self.lower


def refine_support(law, trigger, strike, proxy, book):
    """Add quote nodes, payoff kinks and both sides of each interior barrier.

    A call's strike is a kink. An SPX trigger is discontinuous, so a
    single new point on one side can miss most of the sensitivity. Keep
    all initial nodes. Put the outer test points one basis point either
    side of the trigger, and include its at-or-above boundary.
    """
    from .portfolio import TRIGGERED

    w = law.w
    x, v, y = (
        np.unique(np.r_[g, s.k / (s.f if s.kind != "V" else 1.0)]) if s.kind != "X" or proxy else g
        for g, s in zip(law.grids, w.legs, strict=True)
    )
    if book is None:
        levels = [trigger]
        v_calls = [strike]
        spx_options = []
    else:
        levels = []
        v_calls = []
        spx_options = []
        for leg in book.legs:
            if leg.product in TRIGGERED:
                a = leg.barrier / w.x.f
                if a * w.x.f < leg.barrier:
                    a = np.nextafter(a, np.inf)
                levels.append(a)
            if leg.product.startswith("VIX_"):
                v_calls.append(leg.strike)
            else:
                spx_options.append(leg.strike / w.y.f)

    def add(grid, levels):
        values = np.asarray(levels, float)
        inside = values[(values > grid[0]) & (values < grid[-1])]
        return np.unique(np.r_[grid, inside])

    extra = [a * s for a in levels if x[0] < a <= x[-1] for s in (1.0 - 1.0e-4, 1.0, 1.0 + 1.0e-4)]
    return add(x, extra), add(v, v_calls), add(y, spx_options)


class Master:
    """Sparse LP of mixtures of conditional distributions.

    m is the vector of marginal masses. Each new column of B contributes
    one unit to a particular early pair and distributes that unit over at
    most three terminal levels. Keep the quote matrix separate from B.
    """

    def __init__(self, law, trigger, strike, proxy=False, refine=False, book=None):
        audit(law)
        w = law.w
        if abs(w.y.t - w.x.t - TAU) > 1e-8 or abs(w.v.t - w.x.t) > 1e-8:
            raise ValueError("Expected exactly one 30-day forward period")
        self.source = law
        self.book = book is not None
        self.reference = hybrid(law, trigger, strike)["premium"] if book is None else book.pv(law)
        self.unit = 1.0 if book is None else book.unit
        self.grids = refine_support(law, trigger, strike, proxy, book) if refine else law.grids
        x, v, y = self.grids
        self.nm = sum(map(len, self.grids))
        self.poly = p = Polygon(self.grids, TAU)
        if book is None:
            self.cost = w.x.df * (p.x < trigger) * np.maximum(0.0, p.v - strike)
            self.later = np.zeros(len(y))
        else:
            early, late = book.components(w, self.grids)
            self.cost = early[p.i, p.j] / self.unit
            self.later = late / self.unit
        self.moment = sp.block_diag(
            [np.ones((1, len(x))), np.zeros((0, len(v))), np.zeros((0, len(y)))], format="csr"
        )
        self.moment = sp.vstack(
            [
                self.moment,
                sp.csr_matrix(np.r_[10 * (x - 1), np.zeros(len(v) + len(y))][None, :]),
                sp.csr_matrix(np.r_[np.zeros(len(x)), (v / w.v.f - 1), np.zeros(len(y))][None, :]),
            ],
            format="csr",
        )
        self.payoffs = sp.block_diag(
            [payoff(s, g) for s, g in zip(w.legs, self.grids, strict=True)], format="csr"
        )
        use = np.concatenate([np.full(len(s.k), proxy or s.kind != "X", bool) for s in w.legs])
        self.labels = [
            (s.kind, k, "C" if k >= s.f else "P")
            for s in w.legs
            if proxy or s.kind != "X"
            for k in s.k
        ]
        self.payoffs = self.payoffs[use]
        self.bid = np.concatenate([s.bid for s in w.legs])[use]
        self.ask = np.concatenate([s.ask for s in w.legs])[use]
        self.half = np.maximum(0.005, (self.ask - self.bid) * 0.5)
        if not np.isfinite([self.bid, self.ask]).all() or (self.ask < self.bid).any():
            raise ValueError("Invalid quote bands")
        per = sp.diags(1.0 / (self.half * SCALE)) @ self.payoffs
        self.limits = sp.vstack([per, -per], format="csr")
        self.bounds = np.r_[self.ask, -self.bid] / np.tile(self.half, 2)
        self.pair = np.empty(0, int)
        self.terminal = np.zeros((0, 3), int)
        self.prob = np.zeros((0, 3))
        self.known = np.empty(0, np.int64)
        idx = np.arange(len(p.x))
        for center in (0, len(y) // 2, len(y) - 1):
            support, prob, _ = p.locate(fan(len(y), center))
            self.insert(idx, support, prob)

    def insert(self, pairs, indices, prob):
        n = len(self.grids[2])
        codes = pairs.astype(np.int64)
        for j in range(3):
            codes = codes * n + indices[:, j]
        fresh = ~np.isin(codes, self.known, assume_unique=True, kind="sort")
        if not fresh.any():
            return 0
        self.pair = np.r_[self.pair, pairs[fresh]]
        self.known = np.r_[self.known, codes[fresh]]
        self.terminal = np.vstack([self.terminal, indices[fresh]])
        self.prob = np.vstack([self.prob, prob[fresh]])
        return int(fresh.sum())

    def incidence(self):
        p = self.poly
        nx, nv, _ = map(len, self.grids)
        count = len(self.pair)
        addr = np.column_stack([p.i[self.pair], nx + p.j[self.pair], nx + nv + self.terminal])
        weights = np.column_stack([np.ones((count, 2)), self.prob])
        return sp.csc_matrix(
            (weights.ravel(), addr.ravel(), 5 * np.arange(count + 1)), shape=(self.nm, count)
        )

    def outside(self, m):
        prices = self.payoffs @ m
        return float(
            max(
                0.0,
                np.max((self.bid - prices) / self.half, initial=0.0),
                np.max((prices - self.ask) / self.half, initial=0.0),
            )
        )

    def witness(self, t):
        a = np.zeros(tuple(map(len, self.grids)))
        keep = t > 0
        ids = self.pair[keep]
        p = self.poly
        np.add.at(
            a,
            (p.i[ids, None], p.j[ids, None], self.terminal[keep]),
            self.prob[keep] * t[keep, None],
        )
        law = replace(self.source, grids=self.grids, p=a, status="band witness", rho=0.0)
        audit(law)
        return law

    def separate(self, sign, equality, quotes):
        """Eliminate m before checking the dual on the full conditional polygon."""
        nx, nv, _ = map(len, self.grids)
        g = self.moment.T @ equality + self.limits.T @ quotes
        # Late SPX cash is part of the objective. Check the dual
        # after deducting it at each possible terminal node.
        right = g[nx + nv :] - sign * self.later
        ids, prob, upper = self.poly.oracle(right)
        base = sign * self.cost - g[self.poly.i] - g[nx + self.poly.j]
        lower = base - upper
        feasible = base - (prob * right[ids]).sum(1)
        return ids, prob, float(min(0.0, lower.min())), feasible

    def solve(self, sign=0, band=0.0, tol=1e-5, verbose=False):
        """sign=0 minimizes widening. Otherwise minimize the signed premium."""
        if sign not in (-1, 0, 1) or not np.isfinite(band) or band < 0:
            raise ValueError("Invalid direction or spread relaxation")
        extra = int(sign == 0)
        rhs = self.bounds + band
        eq = np.r_[SCALE, 0.0, 0.0, np.zeros(self.nm)]
        fixed = sp.eye(self.nm, format="csc")
        for it in range(1, 81):
            mat = self.incidence()
            count = mat.shape[1]
            base = sp.bmat([[self.moment, None], [-fixed, mat]], format="csc")
            upper = sp.hstack([self.limits, sp.csc_matrix((len(rhs), count))], format="csc")
            values = sign * (self.cost[self.pair] + (self.prob * self.later[self.terminal]).sum(1))
            objective = np.r_[np.zeros(self.nm), values]
            if extra:
                base = sp.hstack([base, sp.csc_matrix((len(eq), 1))], format="csc")
                upper = sp.hstack([upper, -np.ones((len(rhs), 1))], format="csc")
                objective = np.r_[objective, SCALE]
            sol = linprog(
                objective,
                A_eq=base,
                b_eq=eq,
                A_ub=upper if len(rhs) else None,
                b_ub=rhs if len(rhs) else None,
                method="highs-ds",
                options={"dual_feasibility_tolerance": 1e-8, "primal_feasibility_tolerance": 1e-8},
            )
            if not sol.success:
                raise RuntimeError("Quote-band master failed. " + sol.message)
            a = sol.eqlin.marginals[:3]
            u = np.minimum(0, sol.ineqlin.marginals)
            if extra and -u.sum() > SCALE:
                u = u * (SCALE / (-u.sum()))
            ids, prob, reduced, rc = self.separate(sign, a, u)
            lower = a[0] + u @ rhs / SCALE + reduced
            t = np.maximum(0.0, sol.x[self.nm : self.nm + count]) / SCALE
            width = self.outside(mat @ t)
            value = width if extra else t @ values
            if extra and lower < 0.0:
                lower = 0.0
                # The trivial lower bound on nonnegative widening is valid.
                # Use its empty portfolio when the computed estimate is below zero.
                a = np.zeros_like(a)
                reduced = 0.0
                u = np.zeros_like(u)
            gap = value - lower
            if verbose:
                print(it, sign, len(t), value, lower, gap, width, flush=True)
            if not np.isfinite([value, lower, width]).all() or gap < -2e-7:
                raise ArithmeticError("Invalid quote-band certificate")
            if gap <= tol:
                law = self.witness(t)
                error = self.outside(np.concatenate(law.marginals))
                if (sign != 0 and error > band + 5e-7) or abs(error - width) > 1e-7:
                    raise ArithmeticError("Quote band violated by witness")
                return Extreme(
                    float(value),
                    float(lower),
                    law,
                    width,
                    it,
                    float(a[0]),
                    float(reduced),
                    u.copy(),
                )
            indices = np.flatnonzero(rc < -1e-8)
            if not self.insert(indices, ids[indices], prob[indices]):
                raise ArithmeticError(f"Unresolved market bound, dual gap {gap:g}")
        raise RuntimeError("Column generation did not converge")


@dataclass
class Range:
    """The two laws are explicit probability arrays on the reported support."""

    summary: dict
    low: Law
    high: Law


def explain_bound(m, solution, sign, widening, reported):
    """Supporting linear inequality in the quote boundaries at fixed calibration inputs.

    A local basis change can make the sensitivity nonunique. The old dual
    remains feasible when just a boundary changes. Its revised inequality
    is valid without assuming it stays optimal. The first solve is in
    half-spreads, the price solves are in the customer's reporting units.
    """
    if sign not in (-1, 0, 1) or (sign == 0 and widening):
        raise ValueError("Unexpected optimization or earlier relaxation")
    factor = float(m.unit * sign if sign else 1.0)
    constant = factor * (solution.cash + solution.correction)
    terms = []
    n = len(m.bid)
    for row in np.flatnonzero(solution.dual):
        side = 1 if row < n else -1
        j = int(row % n)
        kind, strike, right = m.labels[j]
        half = m.half[j]
        original = m.ask[j] if side == 1 else m.bid[j]
        boundary = original + side * half * widening
        sensitivity = side * factor * solution.dual[row] / (SCALE * half)
        terms.append(
            dict(
                source={"X": "early SPX proxy", "V": "VIX", "Y": "SPX"}[kind],
                listed=kind != "X",
                strike=float(strike),
                right=right,
                side="ask" if side == 1 else "bid",
                observed=float(original),
                half=float(half),
                effective=float(boundary),
                coefficient=float(sensitivity),
                amount=float(sensitivity * boundary),
                tighter_half=float(-side * half * sensitivity),
            )
        )
    terms.sort(key=lambda x: -abs(x["tighter_half"]))
    contribution = sum(x["amount"] for x in terms)
    reconstructed = constant + contribution
    value = factor * solution.lower
    if not np.isclose(reconstructed, value, atol=2e-8 * max(1.0, abs(factor)), rtol=1e-10):
        raise ArithmeticError("Incomplete quote attribution")
    return dict(
        bound=value,
        reported=reported,
        constant=constant,
        quote_total=contribution,
        correction=factor * solution.correction,
        units="half-spreads" if not sign else ("USD" if m.book else "points"),
        condition="Hold the support, forwards, discounts, payoff and effective widths fixed.",
        terms=terms,
    )


def envelope(
    law, trigger=0.95, strike=25.0, *, proxy=False, refine=False, book=None, explain=False
):
    """Return outer prices, inner witnesses and any required band relaxation.

    A supplied book replaces the trigger example and uses signed US dollars.
    Default constraints use the two listed smiles. The optional early
    index constraints are interpolated. They are not executable quotes.
    If direct feasibility fails, give the extremum solves another 0.0001
    of a local half-spread beyond the feasible widening to avoid a
    numerically singular face. Always disclose that amount.
    """
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        m = Master(law, trigger, strike, proxy=proxy, refine=refine, book=book)
        first = m.solve()
        width = 0.0 if first.widening <= 1e-7 else first.widening + 1e-4
        lo = m.solve(1, width)
        hi = m.solve(-1, width)
        left = min(lo.lower, lo.objective) * m.unit
        if book is None:
            left = max(0.0, left)
        right = max(-hi.lower, -hi.objective) * m.unit
        min_gap = max(0.0, first.lower)

        def cash(model):
            return hybrid(model, trigger, strike)["premium"] if book is None else book.pv(model)

        low_cash, high_cash = cash(lo.law), cash(hi.law)
        if (
            not np.allclose(
                [low_cash, high_cash],
                [lo.objective * m.unit, -hi.objective * m.unit],
                rtol=1e-8,
                atol=1e-7 * m.unit,
            )
            or left > right + 1e-7
            or low_cash > high_cash + 1e-7
        ):
            raise ArithmeticError("Extremal laws do not reconcile to prices")
        q = law.quotes()
        if not proxy:
            q = q.loc[q.slice.ne("X")]
        ref_width = (
            float((q.outside / np.maximum(0.005, (q.ask - q.bid) / 2)).max()) if len(q) else 0.0
        )
        if ref_width <= width + 1e-8 and not left - 1e-6 <= m.reference <= right + 1e-6:
            raise ArithmeticError("Feasible reference lies outside the computed range")
        effects = {}
        if explain:
            effects["quote_effects"] = {
                "low": explain_bound(m, lo, 1, width, left),
                "high": explain_bound(m, hi, -1, width, right),
            }
            if width > 0:
                effects["quote_effects"]["widening"] = explain_bound(m, first, 0, 0.0, min_gap)
        diagnostics = [audit(v.law) for v in (lo, hi)]
        return Range(
            dict(
                **effects,
                proxy=bool(proxy),
                refined=bool(refine),
                quotes=len(m.bid),
                support=list(map(len, m.grids)),
                conditional_states=len(m.poly.i),
                columns=len(m.pair),
                widening_low=min_gap,
                widening_high=first.widening,
                widening_used=width,
                reference=m.reference,
                reference_widening=ref_width,
                reference_within_bands=ref_width <= width + 1e-7,
                low=left,
                high=right,
                low_witness=low_cash,
                high_witness=high_cash,
                max_dual_gap=max(0.0, lo.gap, hi.gap) * m.unit,
                currency="points" if book is None else "USD",
                max_witness_widening=max(lo.widening, hi.widening),
                max_conditional_error=max(
                    max(a["martingale_l1"], a["log_l1"]) for a in diagnostics
                ),
                iterations=[first.iterations, lo.iterations, hi.iterations],
            ),
            lo.law,
            hi.law,
        )
