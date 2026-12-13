"""Exact rational verification of the K + J + 2 single-autocall lower bound.

Standard library only (uses fractions.Fraction). Reproduces:
1. The two-strike, six-level example (K = 2, J = 2, V = 49/160).
2. The general martingale construction and forcing inequalities for any
   K >= 1 and 1 <= J <= 2K (420 pairs for K = 1..20).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from typing import Callable, Hashable


def _require(condition: bool, message: str = "check failed") -> None:
    if not condition:
        raise ValueError(message)


def _pos(x: Q) -> Q:
    return x if x > 0 else Q(0)


def _pair(x: Q, lo: Q, hi: Q) -> dict[Q, Q]:
    """Two-point martingale kernel from x onto {lo, hi} with lo <= x <= hi."""
    _require(lo <= x <= hi and lo < hi, f"cannot split {x} onto [{lo}, {hi}]")
    p_hi = (x - lo) / (hi - lo)
    p_lo = Q(1) - p_hi
    out: dict[Q, Q] = {}
    if p_lo > 0:
        out[lo] = p_lo
    if p_hi > 0:
        out[hi] = p_hi
    return out


class RationalTree:
    """Exact rational martingale law tracker with live/redeemed state."""

    def __init__(self, k_strikes: int) -> None:
        self.k = k_strikes
        self.mu: dict[tuple[Q, bool], Q] = {(Q(1), True): Q(1)}
        self.support: set[Q] = set()
        self.hits: dict[Hashable, Q] = {}
        self.quotes: dict[Hashable, dict[int, Q]] = {}
        self.expected_coupons: Q = Q(0)

    def advance(
        self,
        name: Hashable,
        kernel: Callable[[Q], dict[Q, Q]],
        trigger: Q | int | None = None,
        coupon: Q | int | None = None,
    ) -> None:
        target: dict[tuple[Q, bool], Q] = defaultdict(Q)
        for (x, live), mass in self.mu.items():
            if mass == 0:
                continue
            tr = kernel(x)
            _require(sum(tr.values(), Q(0)) == Q(1), f"kernel probabilities do not sum to 1 at {name}")
            _require(
                sum((y * p for y, p in tr.items()), Q(0)) == x,
                f"martingale mean failed at {name} from {x}",
            )
            for y, p in tr.items():
                z = p * mass
                if z == 0:
                    continue
                _require(y >= 0, f"negative spot {y}")
                self.support.add(y)
                hit = live and (trigger is not None) and (y >= trigger)
                if hit:
                    self.hits[name] = self.hits.get(name, Q(0)) + z
                if live and (coupon is not None) and (y > coupon):
                    self.expected_coupons += z
                target[(y, live and not hit)] += z

        self.mu = dict(target)
        _require(sum(self.mu.values(), Q(0)) == Q(1), f"total mass != 1 at {name}")
        _require(sum((y * m for (y, _), m in self.mu.items()), Q(0)) == Q(1), f"mean != 1 at {name}")
        self.quotes[name] = {
            k: sum((_pos(y - k) * m for (y, _), m in self.mu.items()), Q(0))
            for k in range(1, self.k + 1)
        }

    def binary(
        self,
        name: Hashable,
        upper: Q | int,
        trigger: Q | int | None = None,
        coupon: Q | int | None = None,
    ) -> None:
        self.advance(name, lambda x: _pair(x, Q(0), Q(upper)), trigger=trigger, coupon=coupon)

    def price(self, protected: bool = False) -> Q:
        q = sum(self.hits.values(), Q(0))
        if protected:
            return Q(1) + Q(1, 4) * (Q(2) - q + self.expected_coupons)
        surviving_put = sum((_pos(Q(1) - x) * m for (x, live), m in self.mu.items() if live), Q(0))
        return Q(1) + q / 4 - surviving_put


@dataclass(frozen=True)
class SixLevelResult:
    """Verified summary of the two-strike, six-level example."""

    support: tuple[Q, ...]
    note_price: Q
    call_prob_cap: Q
    early_hits: dict[str, Q]
    quotes: dict[str, dict[int, Q]]


def verify_six_level_example() -> SixLevelResult:
    """Verify the exact K = 2, J = 2 example forcing six distinct spot levels."""
    t = RationalTree(2)
    t.binary("t1", 1)
    t.advance("t2", lambda x: _pair(x, Q(37, 38), Q(3, 2)), trigger=1)

    def kernel_t3(x: Q) -> dict[Q, Q]:
        if x == Q(3, 2):
            return {x: Q(1)}
        _require(x == Q(37, 38), f"unexpected spot {x}")
        return {
            Q(2): Q(1, 57),
            Q(3, 2): (Q(29, 45) - Q(1, 20)) / Q(19, 20),
            Q(0): (Q(1) - Q(29, 45) - Q(1, 60)) / Q(19, 20),
        }

    t.advance("t3", kernel_t3, trigger=2)
    t.binary("t4", 2)
    t.binary("t5", 4)

    _require(t.hits == {"t2": Q(1, 20), "t3": Q(1, 60)}, f"unexpected hits {t.hits}")
    v = t.price()
    _require(v == Q(49, 160), f"expected V = 49/160, got {v}")
    expected_support = {Q(0), Q(37, 38), Q(1), Q(3, 2), Q(2), Q(4)}
    _require(t.support == expected_support, f"unexpected support {t.support}")

    expected_quotes = [
        (Q(0), Q(0)),
        (Q(1, 40), Q(0)),
        (Q(61, 180), Q(0)),
        (Q(1, 2), Q(0)),
        (Q(3, 4), Q(1, 2)),
    ]
    actual_quotes = [(c[1], c[2]) for c in t.quotes.values()]
    _require(actual_quotes == expected_quotes, f"quote mismatch: {actual_quotes}")

    cap = Q(4) * (v - Q(1) + t.quotes["t5"][1])
    _require(cap == Q(9, 40) and cap < t.quotes["t3"][1], "date-3 forcing inequality failed")
    _require(Q(1) - t.quotes["t2"][1] > cap, "date-2 forcing inequality failed")

    return SixLevelResult(
        support=tuple(sorted(t.support)),
        note_price=v,
        call_prob_cap=cap,
        early_hits={str(k): val for k, val in t.hits.items()},
        quotes={str(k): val for k, val in t.quotes.items()},
    )


def verify_construction(k: int, j: int) -> RationalTree:
    """Verify the general K + J + 2 construction and all forcing inequalities."""
    _require(k >= 1 and 1 <= j <= 2 * k, f"invalid (K, J) = ({k}, {j})")
    left = min(k, j)
    right = j - left
    h = Q(1, 100 * (k + 1) ** 3)
    d = (2 * k + 5) * h
    u = Q(1) + h if right else (Q(2) - h if left >= 2 else Q(2))

    tree = RationalTree(k)
    for i in range(1, k + 1):
        if 1 < i <= left:
            tree.binary(("minus", i), Q(i) - h, trigger=i)
        tree.binary(("pin", i), i)
        if i == 1:
            tree.advance(("minus", 1), lambda x: _pair(x, Q(1) - h * h, u), trigger=1)
        if i <= right:
            tree.binary(("plus", i), Q(i) + h, coupon=i)
    tree.binary("final", 2 * k)

    _require(len(tree.support) == k + j + 2, f"support size {len(tree.support)} != {k + j + 2}")
    q_hit = sum(tree.hits.values(), Q(0))
    _require(q_hit == h * h / (u - Q(1) + h * h), "early hit probability mismatch")

    c = tree.quotes
    _require(c["final"][k] == Q(1, 2), "terminal call at K mismatch")
    for i in range(1, k + 1):
        _require(c[("pin", i)][i] == Q(0), f"anchor zero call failed at {i}")
        if i > 1:
            _require(c[("pin", i)][i - 1] == Q(1, i), f"anchor call at {i-1} failed")

    v = tree.price(protected=right > 0)
    if not right:
        deficit = Q(4) * (v - Q(1) + c["final"][1])
    else:
        deficit = Q(2) + sum((Q(1, i) for i in range(1, right + 1)), Q(0)) - Q(4) * (v - Q(1))

    _require(q_hit <= deficit <= d < Q(1, 5 * k * k), "deficit tolerance failed")
    _require(Q(1) - Q(4) * c[("minus", 1)][1] > d, "date M_1 forcing inequality failed")
    for i in range(2, left + 1):
        spread = c[("minus", i)][i - 1] - c[("minus", i)][i]
        _require(spread - Q(3, 4) / (Q(i) - Q(1, 4)) > d, f"left forcing failed at {i}")
    for i in range(1, right + 1):
        _require(Q(1, i) - Q(1) / (Q(i) + Q(1, 4)) > d, f"right forcing failed at {i}")

    return tree


def verify_all_constructions(max_k: int = 20) -> int:
    """Verify all (K, J) pairs with 1 <= K <= max_k and 1 <= J <= 2K."""
    cases = 0
    for k in range(1, max_k + 1):
        for j in range(1, 2 * k + 1):
            verify_construction(k, j)
            cases += 1
    return cases
