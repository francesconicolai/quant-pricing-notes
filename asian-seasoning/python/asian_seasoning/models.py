"""Core pricing, smile-translation, sharp-bound, and static-arbitrage calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction as Q
from typing import Callable, Sequence


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black_call(forward: float, strike: float, total_std: float, discount: float = 1.0) -> float:
    """Black-76 undiscounted or discounted call price B(F, K, v)."""
    if strike <= 0.0:
        return discount * (forward - strike)
    if total_std <= 0.0:
        return discount * max(forward - strike, 0.0)
    d1 = math.log(forward / strike) / total_std + 0.5 * total_std
    d2 = d1 - total_std
    return discount * (forward * norm_cdf(d1) - strike * norm_cdf(d2))


@dataclass(frozen=True)
class RebookingParams:
    alpha: float
    residual_strike: float
    contribution_strike: float


def rebooking_params(m: int, n: int, strike: float, past_sum: float) -> RebookingParams:
    """Exact rebooking parameters A_K = alpha * R_k and contribution strike q = alpha * k."""
    if m <= 0 or n <= 0 or n > m:
        raise ValueError(f"Need 0 < n <= m, got m={m}, n={n}")
    alpha = n / m
    k = (m * strike - past_sum) / n
    q = strike - past_sum / m
    return RebookingParams(alpha=alpha, residual_strike=k, contribution_strike=q)


def tw_asian_call(
    forwards: Sequence[float],
    total_var_fn: Callable[[int, float], float],
    m: int,
    strike: float,
    past_sum: float,
    discount: float = 1.0,
    use_buggy_lookup: bool = False,
) -> float:
    """Turnbull-Wakeman two-moment approximation with optional QuantLib 1.44 lookup bug."""
    n = len(forwards)
    params = rebooking_params(m, n, strike, past_sum)
    lookup_strike = params.contribution_strike if use_buggy_lookup else params.residual_strike

    if params.residual_strike <= 0.0:
        return discount * (sum(forwards) / m - params.contribution_strike)

    ws = [total_var_fn(i, lookup_strike) for i in range(n)]
    mu = sum(forwards) / m
    m2 = 0.0
    for i in range(n):
        for j in range(n):
            m2 += forwards[i] * forwards[j] * math.exp(min(ws[i], ws[j]))
    m2 /= m * m
    total_std = math.sqrt(max(0.0, math.log(m2 / (mu * mu))))
    return black_call(mu, params.contribution_strike, total_std, discount=discount)


def smooth_smile_density_factor(u: float) -> tuple[float, float]:
    """Return (v(u), density_factor) for v(u) = 0.20 + 0.05 / (1 + exp(u))."""
    eu = math.exp(u)
    sig = 1.0 / (1.0 + eu)
    v = 0.20 + 0.05 * sig
    h = -0.05 * sig * (1.0 - sig)
    v2 = 0.05 * sig * (1.0 - sig) * (2.0 * sig - 1.0)
    # Density factor: (1 - u * h / v)^2 - (v * h / 2)^2 + v * v''
    factor = (1.0 - u * h / v) ** 2 - (0.5 * v * h) ** 2 + v * v2
    return v, factor


def sharp_atm_overcharge(alpha: float) -> float:
    """Theorem 2 sharp ATM overcharge in units of D * alpha * F."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    t = math.sqrt(-math.log(alpha))
    return 2.0 * norm_cdf(0.5 * t) - 1.0 - norm_cdf(-0.5 * t) + norm_cdf(-1.5 * t) / alpha


def choi_two_fixing_integral(
    f1: float,
    f2: float,
    s1: float,
    s2: float,
    rho: float,
    sum_strike: float,
    m: int,
    discount: float = 1.0,
    n_quad: int = 200,
) -> float:
    """Exact Gauss-Hermite integration of the 2-fixing Choi Gaussian surrogate."""
    import numpy as np

    nodes, weights = np.polynomial.hermite.hermgauss(n_quad)
    zs = math.sqrt(2.0) * nodes
    ws = weights / math.sqrt(math.pi)
    cond_std = s2 * math.sqrt(max(0.0, 1.0 - rho * rho))
    total = 0.0
    for z, w in zip(zs, ws):
        x1 = f1 * math.exp(s1 * z - 0.5 * s1 * s1)
        f2_cond = f2 * math.exp(rho * s2 * z - 0.5 * (rho * s2) ** 2)
        rem_k = sum_strike - x1
        if rem_k <= 0.0:
            val = f2_cond - rem_k
        else:
            val = black_call(f2_cond, rem_k, cond_std, discount=1.0)
        total += w * val
    return discount * total / m


def wti_static_threshold(discount: Q) -> Q:
    """Exact static execution-cost threshold h < 17.50 * (1 - D) in dollars/bbl."""
    if not (Q(92, 100) <= discount <= Q(1)):
        raise ValueError("discount must lie in [0.92, 1]")
    return Q(35, 2) * (Q(1) - discount)


def sofr_collar_excess(u_prod: Q, d_prod: Q, b_prod: Q) -> Q:
    """Exact omitted interaction U + D - R - B = (U - B) * (B - D) / B >= 0."""
    if b_prod <= 0:
        raise ValueError("B must be strictly positive")
    r_prod = (u_prod * d_prod) / b_prod
    lhs = u_prod + d_prod - r_prod - b_prod
    rhs = (u_prod - b_prod) * (b_prod - d_prod) / b_prod
    if lhs != rhs:
        raise AssertionError("SOFR collar identity mismatch")
    return lhs
