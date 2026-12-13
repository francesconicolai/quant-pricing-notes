"""Exact rational certificate verification (stdlib only) and generation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction as Q
from math import ceil, floor
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from .market import Market


@dataclass(frozen=True)
class CertificateCheckResult:
    """Exact rational audit summary for a pathwise lower certificate."""

    static_cost: Q
    initial_reserve: Q
    lower_bound_per_100: Q
    cash_flow_tests: int
    nonzero_static_positions: int


def _read_fraction_rows(path: Path) -> Iterator[tuple[Q, ...]]:
    with path.open(encoding="ascii") as fp:
        reader = csv.reader(fp)
        next(reader)
        for row in reader:
            yield tuple(Q(cell) for cell in row)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Invalid certificate: {message}")


def verify_certificate(
    static_path: str | Path,
    dynamic_path: str | Path,
    *,
    n_dates: int = 12,
    first_call: int = 4,
    coupon: Q = Q(7, 500),
    coupon_barrier: Q = Q(3, 4),
    call_barrier: Q = Q(1, 1),
    ki_barrier: Q = Q(3, 5),
) -> CertificateCheckResult:
    """Independently verify static.csv and dynamic.csv using exact rational arithmetic."""
    static_p = Path(static_path)
    dynamic_p = Path(dynamic_path)

    options: dict[tuple[int, Q], Q] = {}
    static_cost = Q(0)
    nonzero_positions = 0

    for i_q, k, bid, ask, weight in _read_fraction_rows(static_p):
        _require(i_q.denominator == 1 and 1 <= i_q <= n_dates, f"invalid date {i_q}")
        i = int(i_q)
        _require(0 <= bid <= ask, f"invalid bid/ask ({bid}, {ask}) at ({i}, {k})")
        _require((i, k) not in options, f"duplicate option ({i}, {k})")
        options[(i, k)] = weight
        if weight != 0:
            nonzero_positions += 1
        static_cost += weight * (ask if weight > 0 else bid)

    dyn: dict[tuple[int, int, Q], tuple[Q, Q]] = {}
    for i_q, s_q, x, v, d in _read_fraction_rows(dynamic_p):
        _require(i_q.denominator == 1 and s_q.denominator == 1, f"non-integer key ({i_q}, {s_q})")
        key = (int(i_q), int(s_q), x)
        _require(key not in dyn, f"duplicate dynamic row {key}")
        dyn[key] = (v, d)

    knots = sorted({Q(0), ki_barrier, coupon_barrier, call_barrier} | {k for _, k in options})
    ntests = 0

    for i in range(1, n_dates + 1):
        states = [1] if i <= first_call else [1, 0]
        for s in states:
            for j, x in enumerate(knots):
                _require((i, s, x) in dyn, f"missing dynamic row ({i}, {s}, {x})")
                v, d = dyn[(i, s, x)]
                if j > 0:
                    z = knots[j - 1]
                    a_prev, b_prev = dyn[(i, s, z)]
                    _require(v == a_prev + b_prev * (x - z), f"discontinuity at ({i}, {s}, {x})")
                    _require(b_prev >= d, f"non-concavity at ({i}, {s}, {x})")

                def check_flow(y: Q, test_spot: Q) -> Q:
                    nonlocal ntests
                    cash = v + d * (y - x) + sum(
                        (w * max(y - k, Q(0)) for (t, k), w in options.items() if t == i),
                        Q(0),
                    )
                    alive = int(bool(s) and (i < first_call or test_spot < call_barrier))
                    if s and test_spot >= coupon_barrier:
                        cash += coupon
                    if i == n_dates:
                        if s and test_spot < ki_barrier:
                            cash -= Q(1) - y
                    else:
                        r, h = dyn[(i + 1, alive, x)]
                        cash -= r + h * (y - x)
                    _require(cash >= 0, f"negative cash flow {cash} at i={i}, s={s}, y={y}, test={test_spot}")
                    ntests += 1
                    return cash

                check_flow(x, x)
                if j + 1 < len(knots):
                    y = knots[j + 1]
                    mid = (x + y) / 2
                    check_flow(x, mid)
                    check_flow(y, mid)
                else:
                    at_end = check_flow(x, x + 1)
                    at_next = check_flow(x + 1, x + 1)
                    _require(at_next >= at_end, f"negative tail slope at ({i}, {s}, {x})")

    initial_reserve = dyn[(1, 1, Q(1))][0]
    total_cost = static_cost + initial_reserve
    bound = Q(100) * (Q(1) - total_cost)
    return CertificateCheckResult(
        static_cost=static_cost,
        initial_reserve=initial_reserve,
        lower_bound_per_100=bound,
        cash_flow_tests=ntests,
        nonzero_static_positions=nonzero_positions,
    )


def build_rational_certificate(
    market: "Market",
    *,
    coupon: Q = Q(14, 1000),
    tick: int = 10**10,
    max_denominator: int = 10000,
    save_dir: str | Path | None = None,
) -> Q:
    """Construct an exact rational upper hedge for loss - coupon * coupons."""
    hedge = market.hedge(market.a - float(coupon) * market.b, sign=1)
    book: list[tuple[int, Q, Q, Q, Q]] = []
    premium = Q(0)
    for q in market.quotes:
        lo = Q(floor(q.bid * tick), tick)
        hi = Q(ceil(q.ask * tick), tick)
        w = Q(float(hedge.static_calls[(q.date, q.strike)])).limit_denominator(max_denominator)
        premium += w * (hi if w >= 0 else lo)
        book.append((q.date, Q(str(q.strike)), lo, hi, w))

    xs = [Q(0)] + [Q(str(k)) for k in market.K]
    n_dates = len(market.states)
    policy: dict[tuple[int, int], tuple[list[Q], list[Q]]] = {}
    out_rows: list[tuple[int, int, Q, Q, Q]] = []

    for i in range(n_dates, 0, -1):
        portfolio = [(k, w) for j, k, _, _, w in book if j == i]
        opt_payoff = [sum((w * max(x - k, Q(0)) for k, w in portfolio), Q(0)) for x in xs]
        slope_opt = sum((w for _, w in portfolio), Q(0))
        for s_raw in market.states[i - 1]:
            assert isinstance(s_raw, int)
            s = s_raw

            def req_val(j: int, test_spot: Q) -> Q:
                x = xs[j]
                alive = int(bool(s) and not (i >= 4 and test_spot >= 1))
                flow = (Q(1) - x) if (s and i == n_dates and test_spot < Q(3, 5)) else Q(0)
                flow -= coupon * int(bool(s) and test_spot >= Q(3, 4))
                future = policy[(i + 1, alive)][0][j] if i < n_dates else Q(0)
                return flow - opt_payoff[j] + future

            need = [
                max(
                    req_val(j, t)
                    for t in ([x, (x + xs[j - 1]) / 2] if j else [x])
                    + ([(x + xs[j + 1]) / 2] if j < len(xs) - 1 else [x + 1])
                )
                for j, x in enumerate(xs)
            ]
            tail_state = int(bool(s) and i < 4)
            tail_slope = (policy[(i + 1, tail_state)][1][-1] if i < n_dates else Q(0)) - slope_opt

            y_vals: list[Q] = []
            hull: list[int] = []

            def seg_slope(a_idx: int, b_idx: int) -> Q:
                return (y_vals[b_idx] - y_vals[a_idx]) / (xs[b_idx] - xs[a_idx])

            for j, x in enumerate(xs):
                v = need[j] - tail_slope * x
                y_vals.append(max(v, y_vals[-1]) if j else v)
                while len(hull) >= 2 and seg_slope(hull[-2], hull[-1]) <= seg_slope(hull[-1], j):
                    hull.pop()
                hull.append(j)

            values: list[Q] = [Q(0)] * len(xs)
            slopes: list[Q] = [Q(0)] * len(xs)
            for a_idx, b_idx in zip(hull, hull[1:]):
                sl = tail_slope + seg_slope(a_idx, b_idx)
                for j in range(a_idx, b_idx):
                    slopes[j] = sl
                    values[j] = y_vals[a_idx] + tail_slope * xs[a_idx] + sl * (xs[j] - xs[a_idx])
            values[-1] = y_vals[-1] + tail_slope * xs[-1]
            slopes[-1] = tail_slope

            policy[(i, s)] = (values, slopes)
            out_rows.extend((i, s, x, v, d) for x, v, d in zip(xs, values, slopes))

    reserve = policy[(1, 1)][0][xs.index(Q(1))]
    floor_price = Q(100) * (Q(1) - premium - reserve)

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "static.csv").open("w", newline="", encoding="ascii") as fp:
            writer = csv.writer(fp)
            writer.writerow(["date", "strike", "bid", "ask", "long_units"])
            writer.writerows(book)
        with (out_dir / "dynamic.csv").open("w", newline="", encoding="ascii") as fp:
            writer = csv.writer(fp)
            writer.writerow(["date", "incoming_alive", "left_endpoint", "reserve", "shares_to_date"])
            writer.writerows(sorted(out_rows))

    return floor_price
