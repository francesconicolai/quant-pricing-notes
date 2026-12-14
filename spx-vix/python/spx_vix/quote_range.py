"""Single-strike bounds from visible premiums with the forward held fixed.

For one expiry these are sharp bounds for a decreasing, convex call curve
on the quoted interval with slopes in [-D, 0] and C(0)=D*F.
Each extremum is marginal. The extrema need not be jointly attainable.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Range:
    lower: np.ndarray
    upper: np.ndarray
    widening: float
    conflict: float

    def gap(self, price):
        """Distance outside the band in premium points."""
        return np.maximum(0, np.maximum(self.lower - price, price - self.upper))


def _major(k, u):
    """Greatest convex, decreasing minorant of the upper quotes."""
    # The lower convex hull stops when it first reaches the global minimum.
    # The flat continuation then dominates all feasible decreasing curves.
    j = int(np.argmin(u))
    hull = []
    x, y = k.tolist(), u.tolist()
    for i in range(j + 1):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (y[b] - y[a]) * (x[i] - x[b]) < (y[i] - y[b]) * (x[b] - x[a]):
                break
            hull.pop()
        hull.append(i)
    return np.interp(k, k[hull], u[hull])


def _minor(k, low, up, q, df):
    """Max of supporting lines through lower quotes, one envelope per side."""
    # At each lower quote choose a slope so the line lies under every
    # visible ask. For a target to the right use the smallest such slope.
    # For one to the left use the greatest. Their pointwise maximum is
    # feasible, proving attainability for any one target. Limit peak memory.
    lo = np.empty_like(k)
    hi = np.empty_like(k)
    for start in range(0, len(k), 256):
        h = slice(start, start + 256)
        dx = k[h, None] - k
        dy = low[h, None] - up
        ratio = np.divide(dy, dx, out=np.zeros_like(dx), where=dx != 0)
        lo[h] = np.max(ratio, axis=1, initial=-df, where=dx > 0)
        hi[h] = np.min(ratio, axis=1, initial=0.0, where=dx < 0)
    result = np.empty_like(q)
    for start in range(0, len(q), 256):
        h = slice(start, start + 256)
        dx = q[h, None] - k
        result[h] = np.maximum(0.0, (low + dx * np.where(dx >= 0, lo, hi)).max(axis=1))
    return result


def intervals(s, strikes):
    """Use only a visible OTM slice. Return OTM ranges in points.

    The minimum common widening per side is measured in local half
    spreads with a 0.005 point floor. A nonzero result signals that
    no curve fits all the original visible bid and ask pairs.
    """
    k, bid, ask, q = (np.asarray(t, dtype=float) for t in (s.k, s.bid, s.ask, strikes))
    f, df = float(s.f), float(s.df)
    if (
        not np.isfinite([f, df, df * f]).all()
        or min(f, df) <= 0
        or any(x.ndim != 1 or not np.isfinite(x).all() for x in (k, bid, ask, q))
        or len(k) < 2
        or len(k) != len(bid)
        or len(k) != len(ask)
        or k[0] <= 0
        or (np.diff(k) <= 0).any()
        or (bid < 0).any()
        or (ask < bid).any()
    ):
        raise ValueError(
            "Use a finite positive forward and discount factor, sorted positive strikes and two-sided prices"
        )
    if np.any((q < k[0]) | (q > k[-1])):
        raise ValueError("Extrapolating outside the visible strikes is disabled")
    # C - P = D * (F - K), so adding intrinsic converts either OTM
    # quote to the corresponding call. Pin strike zero, even during repair.
    k = np.r_[0.0, k]
    intrinsic = df * np.maximum(f - k, 0.0)
    floor = np.r_[0.0, np.maximum(0.005, 0.5 * (ask - bid))]
    b = intrinsic + np.r_[0.0, bid]
    a = intrinsic + np.r_[0.0, ask]
    tolerance = 128 * np.finfo(float).eps * max(1.0, df * f, k[-1] * df)

    def check(w):
        bound = np.maximum(intrinsic, b - w * floor)
        u = np.minimum(df * f, a + w * floor)
        g = _major(k, u)
        return float(np.max(bound - g)), bound, u, g

    excess, low, up, g = check(0)
    widen = 0.0
    if excess > tolerance:
        # Widen to feasibility at machine precision. Opening by the
        # largest bid in spread units always admits intrinsic.
        left = 0.0
        widen = 1.0
        while check(widen)[0] > tolerance:
            widen *= 2.0
            if not np.isfinite(widen):
                raise ArithmeticError("Nonfinite spread repair")
        for _ in range(60):
            if widen - left <= 2e-11 * max(1.0, widen):
                break
            m = (left + widen) / 2
            if check(m)[0] > tolerance:
                left = m
            else:
                widen = m
        widen += tolerance / np.min(floor[1:])
        _, low, up, g = check(widen)
    # Remove roundoff in a binding inequality before taking secants.
    low = np.minimum(low, g)
    base = df * np.maximum(f - q, 0.0)
    bottom = np.maximum(0.0, _minor(k, low, up, q, df) - base)
    top = np.maximum(0.0, np.interp(q, k, g) - base)
    if (
        not np.isfinite(bottom).all()
        or not np.isfinite(top).all()
        or (bottom > top + 8 * tolerance).any()
    ):
        raise ArithmeticError("Failed finite convexity bounds")
    return Range(np.minimum(bottom, top), top, float(widen), max(0.0, excess))
