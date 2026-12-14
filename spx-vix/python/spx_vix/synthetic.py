"""Generated quotes and turnover. No observations from a trading venue.

At the VIX date X is lognormal and log V is correlated with log X.
Conditional on this pair the last month has lognormal variance tau*(V/100)^2.
Integrate over the Gaussian driver of V when computing later SPX prices.
"""

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss

from .black import price
from .market import AM_OFFSET, QUOTE_COLUMNS

EXPIRY = pd.Timestamp("2025-02-19")
EARLIER = EXPIRY - pd.Timedelta(days=1)
LATER = EXPIRY + pd.Timedelta(days=1)
TERMINAL = EXPIRY + pd.Timedelta(days=30)
SPX = 4800.0
VIX = 23.0
START = pd.Timestamp("2025-01-06")
ASOF = pd.Timestamp("2025-01-27")
END = pd.Timestamp("2025-02-10")
RATE = 0.037
TAU = 30 / 365


def _conditional(f, k, t, sigma, vx, vvol, rho=-0.73):
    z, w = hermgauss(48)
    z = np.sqrt(2) * z
    w = w / np.sqrt(np.pi)
    early = t - TAU
    alpha = sigma * np.sqrt(early) * rho
    cond = f * np.exp(alpha * z - 0.5 * alpha * alpha)
    v = vx * np.exp(vvol * np.sqrt(early) * z - 0.5 * vvol * vvol * early)
    s = np.sqrt((sigma * sigma * early * (1 - rho * rho) + (v / 100) ** 2 * TAU) / t)
    return w @ price(cond[:, None], k, t, s[:, None], 1, np.exp(-RATE * t))


def _smile(d, ticker, expiry, spot, vx, sigma, vvol, rng):
    equity = ticker != "VIX"
    k = np.arange(3750.0, 6251.0, 50.0) if equity else np.arange(7.0, 49.0, 0.5)
    t = ((expiry - d).days - (AM_OFFSET if ticker != "SPXW" else 0.0)) / 365
    f = spot * np.exp((RATE - 0.014) * t) if equity else vx
    df = np.exp(-RATE * t)
    call = (
        _conditional(f, k, t, sigma, vx, vvol)
        if expiry == TERMINAL
        else price(f, k, t, sigma if equity else vvol, 1, df)
    )
    put = call - df * (f - k)
    data = dict(date=d, ticker=ticker, exdate=expiry, k=k, spot=spot, rate=RATE)
    for cp, amount in (("C", call), ("P", put)):
        step = np.where(amount > 3, 0.10, 0.05) if equity else 0.01
        count = rng.integers(2, 7, len(k)) if equity else rng.integers(2, 5, len(k))
        half = step * count / 2
        noise = 0.18 * half * rng.standard_normal(len(k))
        mid = amount + noise
        data[cp + "bid"] = np.maximum(0.0, np.rint((mid - half) / step) * step).round(4)
        data[cp + "ask"] = np.maximum(step, np.rint((mid + half) / step) * step).round(4)
        data[cp + "volume"] = rng.integers(25, 1200, len(k))
    return pd.DataFrame(data)[QUOTE_COLUMNS]


def example(seed=617):
    """Return the raw paired option file and synthetic two-future observations."""
    rng = np.random.default_rng(seed)
    options = []
    rows = []
    dates = pd.bdate_range(START, END).difference(pd.to_datetime(["2025-01-09", "2025-01-20"]))
    spot, vx = 5000.0, 19.0
    for d in dates:
        equity = rng.normal() * 0.007
        spot *= np.exp(equity)
        vx = np.clip(
            vx * np.exp(-2.7 * equity + 0.028 * rng.normal() + 0.09 * np.log(19.0 / vx)), 15.0, 25.0
        )
        sigma = 0.184 + 0.006 * (vx - 19)
        vvol = 0.78 + 0.022 * rng.normal()
        for root, e in (("SPXW", EARLIER), ("SPXW", LATER), ("VIX", EXPIRY), ("SPX", TERMINAL)):
            options.append(_smile(d, root, e, spot, vx, sigma, vvol, rng))
        rows.append(
            dict(
                date=d,
                es_expiry=TERMINAL,
                vx_expiry=EXPIRY,
                es=round(spot * np.exp((RATE - 0.014) * (TERMINAL - d).days / 365) * 4) / 4,
                vx=round(vx * 20) / 20,
                es_volume=rng.integers(28000, 150000),
                vx_volume=rng.integers(380, 2600),
            )
        )
    return pd.concat(options, ignore_index=True), pd.DataFrame(rows)


def peer_example(options, futures, seed=823):
    """One session with additional AM expiries for the cross-sectional example."""
    known = options[options.date.eq(ASOF)]
    spot = known.spot.iat[0]
    vx = futures.loc[futures.date.eq(ASOF), "vx"].iat[0]
    rng = np.random.default_rng(seed)
    parts = [known]
    for name, expiries in [
        ("SPX", ["2025-02-21", "2025-05-16"]),
        ("VIX", ["2025-04-16", "2025-05-21"]),
    ]:
        for expiry in expiries:
            parts.append(_smile(ASOF, name, pd.Timestamp(expiry), spot, vx, 0.19, 0.78, rng))
    return pd.concat(parts, ignore_index=True)


def deliveries(f):
    """Write a delivery-specific table for rolling book tests."""
    parts = []
    for symbol in ["es", "vx"]:
        parts.append(
            pd.DataFrame(
                dict(
                    date=f.date,
                    asset=symbol.upper(),
                    px=f[symbol],
                    volume=f[symbol + "_volume"],
                    expiry=f[symbol + "_expiry"],
                )
            )
        )
    return pd.concat(parts, ignore_index=True)
