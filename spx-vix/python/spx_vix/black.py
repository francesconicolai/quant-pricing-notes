"""Undiscounted forward inputs, discounted premium outputs. IVs use decimal units."""

import numpy as np
from scipy.special import ndtr


def price(f, k, t, vol, sign=1, df=1.0):
    """Black 76. sign is +1 for call or -1 for put."""
    w = np.maximum(np.asarray(vol) * np.sqrt(t), 1e-14)
    d = np.log(np.asarray(f) / k) / w + w / 2
    return df * sign * (f * ndtr(sign * d) - k * ndtr(sign * (d - w)))


def greeks(f, k, t, vol, sign=1, df=1.0):
    """Forward delta, forward gamma, vega per ONE point of volatility."""
    w = np.maximum(vol * np.sqrt(t), 1e-14)
    d = np.log(np.asarray(f) / k) / w + w / 2
    pdf = np.exp(-d * d / 2) / np.sqrt(2 * np.pi)
    return (
        df * sign * ndtr(sign * d),
        df * pdf / (f * w),
        df * f * pdf * np.sqrt(t) * 0.01,
    )


def implied(f, k, t, premium, sign=1, df=1.0):
    """Strict intrinsic and upper bounds. Vectorized, deterministic bisection."""
    p = np.asarray(premium) / df
    k = np.asarray(k)
    valid = (
        (p > np.maximum(sign * (f - k), 0)) & (p < np.where(sign == 1, f, k)) & (np.asarray(t) > 0)
    )
    logfk = np.log(f / k)
    lo, hi = 0.0, 10.0
    for _ in range(39):
        w = (lo + hi) / 2
        d = logfk / w + w / 2
        low = sign * (f * ndtr(sign * d) - k * ndtr(sign * (d - w))) < p
        lo, hi = np.where(low, w, lo), np.where(low, hi, w)
    return np.where(valid, (lo + hi) / 2 / np.sqrt(t), np.nan)
