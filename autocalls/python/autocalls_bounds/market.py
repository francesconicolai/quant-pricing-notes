"""Finite-strike martingale LP, face reduction, and pathwise superhedging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.optimize import OptimizeResult, linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

DEFAULT_TOL = 1.0e-7
PRIMAL_DUAL_TOL = 1.0e-9

State = int | tuple[int, ...]
RuleOutput = tuple[State, tuple[float, float], tuple[float, float]]
RuleFn = Callable[[int, State, float], RuleOutput]


@dataclass(frozen=True)
class CallQuote:
    """European call quote in discounted forward units."""

    date: int
    strike: float
    bid: float
    ask: float

    def __post_init__(self) -> None:
        if self.date < 1:
            raise ValueError(f"date must be >= 1, got {self.date}")
        if self.strike <= 0.0:
            raise ValueError(f"strike must be > 0, got {self.strike}")
        if self.bid < 0.0 or self.ask < self.bid:
            raise ValueError(
                f"invalid bid/ask ({self.bid}, {self.ask}) for date={self.date}, strike={self.strike}"
            )


@dataclass(frozen=True)
class OptimizationResult:
    """Result of an LP bound optimization."""

    value: float
    raw: OptimizeResult


@dataclass(frozen=True)
class ReductionResult:
    """Reduced inequality system after iterating forced implications."""

    G: csr_matrix
    h: np.ndarray
    rounds: int


@dataclass(frozen=True)
class HedgeResult:
    """Pathwise superhedge extracted from the raw LP dual."""

    cost: float
    initial_cash: float
    initial_shares: float
    static_calls: dict[tuple[int, float], float]
    continuation_potentials: dict[tuple[int, State], tuple[float, float, np.ndarray]]
    min_slack: float


def solve_lp(
    c: np.ndarray,
    A: csr_matrix | np.ndarray | None,
    b: np.ndarray | None,
    G: csr_matrix | np.ndarray | None,
    h: np.ndarray | None,
    bounds: tuple[float | None, float | None] | Sequence[tuple[float | None, float | None]] = (0.0, None),
) -> OptimizeResult:
    """Solve a linear program with tight HiGHS feasibility tolerances."""
    res = linprog(
        c,
        A_ub=G,
        b_ub=h,
        A_eq=A,
        b_eq=b,
        bounds=bounds,
        method="highs",
        options={
            "primal_feasibility_tolerance": PRIMAL_DUAL_TOL,
            "dual_feasibility_tolerance": PRIMAL_DUAL_TOL,
        },
    )
    if not res.success:
        raise ValueError(res.message)
    return res


def forward_normalize_quotes(
    quotes: Sequence[CallQuote],
    forwards: Sequence[float],
    discounts: Sequence[float],
) -> tuple[list[CallQuote], int]:
    """Convert spot-denominated call quotes to forward-normalized units.

    With deterministic rates and proportional yields, S_i / F_i is a martingale
    with initial value 1. Each physical strike K at date i maps to K / F_i, and
    call prices scale by 1 / (discounts[i-1] * forwards[i-1]).

    Returns the normalized quotes and the count of distinct positive knots
    across all dates so callers can inspect knot inflation under nonzero carry.
    """
    normalized: list[CallQuote] = []
    knots: set[float] = set()
    for q in quotes:
        fwd = forwards[q.date - 1]
        df = discounts[q.date - 1]
        if fwd <= 0.0 or df <= 0.0:
            raise ValueError("forwards and discounts must be strictly positive")
        k_norm = round(q.strike / fwd, 12)
        scale = df * fwd
        normalized.append(
            CallQuote(
                date=q.date,
                strike=k_norm,
                bid=q.bid / scale,
                ask=q.ask / scale,
            )
        )
        knots.add(k_norm)
    return normalized, len(knots)


class Market:
    """Finite-strike, finite-state martingale moment LP.

    knots: all positive strikes, triggers, and payoff breakpoints.
    quotes: sequence of CallQuote or (date, strike, bid, ask) tuples.
    states[i-1]: all reachable incoming states just before date i.
    rule(i, state, x) -> (next_state, (a, b), (c, d)), where a + b*S and
    c + d*S are two affine rewards on the cell containing x.
    """

    def __init__(
        self,
        knots: Iterable[float],
        quotes: Sequence[CallQuote | tuple[int, float, float, float]],
        states: Sequence[Sequence[State]],
        rule: RuleFn,
    ) -> None:
        self.K = np.array(sorted({float(k) for k in knots} | {1.0}), dtype=float)
        if self.K.size == 0 or self.K[0] <= 0.0:
            raise ValueError("All knots must be strictly positive")
        if not states or len(states[0]) != 1:
            raise ValueError("Initial state list states[0] must contain exactly one state")

        self.states = [list(ss) for ss in states]
        self.quotes: list[CallQuote] = [
            q if isinstance(q, CallQuote) else CallQuote(*q) for q in quotes
        ]
        self.rule = rule

        # Columns per (date, state): bounded cell endpoints, knot atoms, tail mass & excess.
        cells: list[tuple[float, float, float]] = []
        pairs: list[tuple[int, int]] = []
        left = 0.0
        for right in self.K:
            j = len(cells)
            mid = 0.5 * (left + right)
            cells.extend([(mid, 1.0, left), (mid, 1.0, right), (right, 1.0, right)])
            pairs.append((j, j + 1))
            if left > 0.0:
                pairs.append((j + 1, j))
            left = right
        pairs.extend([(len(cells), len(cells) + 1), (len(cells) + 1, len(cells))])
        cells.extend([(float(self.K[-1]) + 1.0, 1.0, float(self.K[-1])), (float(self.K[-1]) + 1.0, 0.0, 1.0)])
        self.cells = cells

        self.blocks: list[tuple[int, State]] = [
            (i, s) for i, ss in enumerate(self.states, start=1) for s in ss
        ]
        tags = [(i, s, x, p, m) for i, s in self.blocks for x, p, m in cells]
        self.n = len(tags)

        date = np.array([t[0] for t in tags], dtype=int)
        state = np.array([t[1] for t in tags], dtype=object)
        x_rep = np.array([t[2] for t in tags], dtype=float)
        p_coef = np.array([t[3] for t in tags], dtype=float)
        m_coef = np.array([t[4] for t in tags], dtype=float)

        out = [rule(i, s, v) for i, s, v, _, _ in tags]
        dest = np.array([o[0] for o in out], dtype=object)
        for (i, s, v, _, _), o in zip(tags, out):
            if i < len(self.states) and o[0] not in self.states[i]:
                raise ValueError(f"Transition ({i}, {s}, {v}) -> {o[0]} not in states[{i}]")

        self.a = np.array([o[1][0] * u + o[1][1] * v for o, u, v in zip(out, p_coef, m_coef)], dtype=float)
        self.b = np.array([o[2][0] * u + o[2][1] * v for o, u, v in zip(out, p_coef, m_coef)], dtype=float)

        self.implications: list[tuple[csr_matrix, csr_matrix]] = []

        def unit(col: int) -> csr_matrix:
            return csr_matrix(([1.0], ([0], [col])), shape=(1, self.n))

        stride = len(cells)
        for offset in range(0, self.n, stride):
            for j, k in pairs:
                self.implications.append((unit(j + offset), -unit(k + offset)))

        eq: list[csr_matrix] = []
        rhs: list[float] = []
        ub: list[csr_matrix] = []
        cap: list[float] = []

        def add_eq(vec: np.ndarray, target: float = 0.0) -> None:
            eq.append(csr_matrix(vec))
            rhs.append(target)

        def add_ub(vec: np.ndarray, target: float = 0.0) -> None:
            ub.append(csr_matrix(vec))
            cap.append(target)

        add_eq(p_coef * (date == 1), 1.0)
        add_eq(m_coef * (date == 1), 1.0)

        def call_vec(strike: float) -> np.ndarray:
            return np.maximum(m_coef - strike * p_coef, 0.0)

        knot_set = set(self.K.tolist())
        for q in self.quotes:
            if q.strike not in knot_set:
                raise ValueError(f"Quote strike {q.strike} missing from knot set")
            v = call_vec(q.strike) * (date == q.date)
            add_ub(v, q.ask)
            add_ub(-v, -q.bid)

        self.links: list[tuple[int, State, int, int]] = []
        for i, s in self.blocks[1:]:
            d = ((date == i) & (state == s)).astype(float) - ((date == i - 1) & (dest == s)).astype(float)
            self.links.append((i - 1, s, len(eq), len(ub)))
            add_eq(d * p_coef)
            add_eq(d * m_coef)
            for k in self.K:
                gap = d * call_vec(float(k))
                add_ub(-gap)
                # Test B: D(k) = 0 => D'_+(k) >= 0 and -D'_-(k) >= 0.
                f_mat = csr_matrix(gap)
                self.implications.append((f_mat, csr_matrix(-d * p_coef * (x_rep > k))))
                self.implications.append((f_mat, csr_matrix(d * p_coef * (x_rep >= k))))

        self.A = vstack(eq, format="csr")
        self.rhs = np.array(rhs, dtype=float)
        self.G = vstack(ub, format="csr") if ub else csr_matrix((0, self.n))
        self.h = np.array(cap, dtype=float)

    def optimize(
        self,
        reward: np.ndarray,
        sign: int = 1,
        ratio: bool = False,
        reduced: ReductionResult | tuple[csr_matrix, np.ndarray] | None = None,
    ) -> OptimizationResult:
        """Maximize sign * reward, optionally divided by self.b via Charnes-Cooper."""
        if sign not in (-1, 1):
            raise ValueError("sign must be -1 or 1")
        if reduced is None:
            G, h = self.G, self.h
        elif isinstance(reduced, ReductionResult):
            G, h = reduced.G, reduced.h
        else:
            G, h = reduced

        A, b = self.A, self.rhs
        obj = np.asarray(reward, dtype=float)
        if ratio:
            A = vstack([hstack([A, -b[:, None]]), csr_matrix(np.r_[self.b, 0.0])])
            b = np.r_[np.zeros(len(b)), 1.0]
            G = hstack([G, -h[:, None]])
            h = np.zeros(len(h))
            obj = np.r_[obj, 0.0]

        sol = solve_lp(-sign * obj, A, b, G, h)
        return OptimizationResult(value=float(-sign * sol.fun), raw=sol)

    def reduce(
        self,
        fixed: tuple[np.ndarray, float] | None = None,
        tol: float = DEFAULT_TOL,
    ) -> ReductionResult:
        """Iterate forced implications (Theorem 2) using floating-point LP diagnostics."""
        G, h = self.G, self.h
        A, b = self.A, self.rhs
        if fixed is not None:
            A = vstack([A, csr_matrix(fixed[0])], format="csr")
            b = np.r_[b, float(fixed[1])]

        tests = list(self.implications)
        rounds = 0
        while tests:
            rounds += 1
            k = len(tests)
            H = vstack([f for f, _ in tests], format="csr")
            M = hstack([A, -b[:, None], csr_matrix((len(b), k))], format="csr")
            N = vstack(
                [
                    hstack([G, -h[:, None], csr_matrix((len(h), k))]),
                    hstack([-H, csr_matrix((k, 1)), eye(k, format="csr")]),
                ],
                format="csr",
            )
            c = np.r_[np.zeros(self.n + 1), -np.ones(k)]
            bounds = [(0.0, None)] * self.n + [(1.0, None)] + [(0.0, 1.0)] * k
            sol = solve_lp(c, M, np.zeros(len(b)), N, np.zeros(len(h) + k), bounds=bounds)
            y = sol.x[-k:]
            ambiguity = float(np.max(np.minimum(y, 1.0 - y)))
            if ambiguity > tol:
                raise ArithmeticError(
                    f"Ambiguous support classification (max min(y, 1-y) = {ambiguity:.3e} > {tol:.3e})"
                )
            extra = [-g for (_, g), val in zip(tests, y) if val < 0.5 and g.nnz]
            if not extra:
                break
            G = vstack([G, *extra], format="csr")
            h = np.r_[h, np.zeros(len(extra))]
            tests = [pair for pair, val in zip(tests, y) if val > 0.5]

        # Verify feasibility of the final reduced polytope.
        solve_lp(np.zeros(self.n), A, b, G, h)
        return ReductionResult(G=G, h=h, rounds=rounds)

    def is_attained(self, reward: np.ndarray, value: float, tol: float = DEFAULT_TOL) -> bool:
        """Test whether a boundary value is attained by a genuine calibrated martingale."""
        try:
            self.reduce(fixed=(reward, value), tol=tol)
            return True
        except ValueError as exc:
            if "infeasible" in str(exc).lower():
                return False
            raise

    def hedge(self, reward: np.ndarray, sign: int = 1, tol: float = DEFAULT_TOL) -> HedgeResult:
        """Extract and audit the pathwise superhedge of sign * reward from the raw LP dual."""
        opt = self.optimize(reward, sign=sign)
        sol = opt.raw
        y = sol.eqlin.marginals
        z = sol.ineqlin.marginals

        init = -y[:2]
        pieces: dict[tuple[int, float], float] = {}
        cost = float(np.sum(init))
        for j, q in enumerate(self.quotes):
            w = float(-z[2 * j] + z[2 * j + 1])
            pieces[(q.date, q.strike)] = pieces.get((q.date, q.strike), 0.0) + w
            cost += float(-z[2 * j] * q.ask + z[2 * j + 1] * q.bid)

        potentials: dict[tuple[int, State], tuple[float, float, np.ndarray]] = {
            (i, s): (float(y[u]), float(y[u + 1]), np.array(-z[v : v + len(self.K)], dtype=float))
            for i, s, u, v in self.links
        }

        def H_val(i: int, s: State, p: float, m: float) -> float:
            if i == 0:
                return float(init[0] * p + init[1] * m)
            if i == len(self.states):
                return 0.0
            a_coef, b_coef, c_vec = potentials[(i, s)]
            if c_vec.min() < -tol:
                raise AssertionError(f"Non-convex potential coefficient {c_vec.min()}")
            return float(a_coef * p + b_coef * m + c_vec @ np.maximum(m - p * self.K, 0.0))

        checks: list[float] = []
        for i, s in self.blocks:
            for x, p, m in self.cells:
                nxt = self.rule(i, s, x)[0]
                static = sum(w * max(m - p * k, 0.0) for (j, k), w in pieces.items() if j == i)
                prev = H_val(i - 1, s, p, m) if i > 1 else -H_val(0, s, p, m)
                checks.append(static + H_val(i, nxt, p, m) - prev)

        slack = float(np.min(np.array(checks, dtype=float) - sign * reward))
        if slack < -tol or abs(cost - sign * opt.value) >= tol:
            raise AssertionError(f"Hedge audit failed: slack={slack}, cost={cost}, val={opt.value}")

        return HedgeResult(
            cost=cost,
            initial_cash=float(init[0]),
            initial_shares=float(init[1]),
            static_calls=pieces,
            continuation_potentials=potentials,
            min_slack=slack,
        )
