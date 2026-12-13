"""Synthetic option quote generators and autocall contract builders."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.special import ndtr

from .market import CallQuote, Market, State


def black_scholes_call(strike: float, total_vol: float) -> float:
    """Normalized Black-Scholes call price with S_0 = 1 and zero carry."""
    d1 = -np.log(strike) / total_vol + 0.5 * total_vol
    return float(ndtr(d1) - strike * ndtr(d1 - total_vol))


def synthetic_bs_quotes(
    n_dates: int,
    strikes: Sequence[float],
    annual_vol: float = 0.20,
    dt: float = 0.25,
    half_spread: float = 0.0,
    drop_q1_below: float | None = 0.70,
) -> list[CallQuote]:
    """Generate synthetic Black-Scholes bid/ask call quotes."""
    quotes: list[CallQuote] = []
    for i in range(1, n_dates + 1):
        vol = annual_vol * float(np.sqrt(i * dt))
        for k in strikes:
            if i == 1 and drop_q1_below is not None and k < drop_q1_below:
                continue
            mid = black_scholes_call(k, vol)
            quotes.append(CallQuote(date=i, strike=k, bid=max(0.0, mid - half_spread), ask=mid + half_spread))
    return quotes


def build_memoryless_autocall(
    n_dates: int = 12,
    step: int = 5,
    half_spread: float = 0.0,
    first_call: int = 4,
    coupon_barrier: float = 0.75,
    call_barrier: float = 1.0,
    ki_barrier: float = 0.60,
    annual_vol: float = 0.20,
) -> Market:
    """Build the paper's three-year quarterly memoryless autocall market."""
    strikes = sorted({round(k / 100.0, 4) for k in range(60, 141, step)})
    quotes = synthetic_bs_quotes(n_dates, strikes, annual_vol=annual_vol, half_spread=half_spread)
    states: list[list[State]] = [[1] if i <= first_call else [1, 0] for i in range(1, n_dates + 1)]

    def rule(i: int, s: State, x: float) -> tuple[State, tuple[float, float], tuple[float, float]]:
        alive = int(bool(s) and not (i >= first_call and x >= call_barrier))
        loss = (1.0, -1.0) if (s and i == n_dates and x < ki_barrier) else (0.0, 0.0)
        coupon = (float(bool(s) and x >= coupon_barrier), 0.0)
        return alive, loss, coupon

    return Market(strikes + [ki_barrier, coupon_barrier, call_barrier], quotes, states, rule)


def build_memory_autocall(
    n_dates: int = 6,
    step: int = 10,
    half_spread: float = 0.0,
    first_call: int = 2,
    coupon_barrier: float = 0.75,
    call_barrier: float = 1.0,
    ki_barrier: float = 0.60,
    annual_vol: float = 0.20,
) -> Market:
    """Build a memory-coupon autocall where state tracks (alive, missed_coupons).

    State -1 denotes a terminated note; state m >= 0 denotes a live note with m
    accumulated unpaid coupons. Demonstrates quadratic growth of D in n_dates.
    """
    strikes = sorted({round(k / 100.0, 4) for k in range(60, 141, step)})
    quotes = synthetic_bs_quotes(n_dates, strikes, annual_vol=annual_vol, half_spread=half_spread)
    states: list[list[State]] = []
    for i in range(1, n_dates + 1):
        live_states: list[State] = list(range(i))
        if i > first_call:
            live_states.append(-1)
        states.append(live_states)

    def rule(i: int, s: State, x: float) -> tuple[State, tuple[float, float], tuple[float, float]]:
        assert isinstance(s, int)
        if s == -1:
            return -1, (0.0, 0.0), (0.0, 0.0)
        paid_coupons = float(s + 1) if x >= coupon_barrier else 0.0
        if i >= first_call and x >= call_barrier:
            nxt = -1
        elif x >= coupon_barrier:
            nxt = 0
        else:
            nxt = s + 1
        loss = (1.0, -1.0) if (i == n_dates and x < ki_barrier) else (0.0, 0.0)
        return nxt, loss, (paid_coupons, 0.0)

    return Market(strikes + [ki_barrier, coupon_barrier, call_barrier], quotes, states, rule)
