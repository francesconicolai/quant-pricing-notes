"""Convert a user-supplied Cboe regular or late marking file into paired quotes.

Read only the last disseminated bid and ask. The indicative marks and the
unit sizes have no role here. Zero volume denotes unavailable liquidity.
"""

import numpy as np
import pandas as pd

from .market import QUOTE_COLUMNS, quotes, session

TENORS = ["1 Mo", "2 Mo", "3 Mo", "4 Mo", "6 Mo"]
SIDES = (("C", "call"), ("P", "put"))
SUFFIXES = (
    "_message_time",
    "_last_disseminated_market_bid",
    "_last_disseminated_market_ask",
    "_osi_identifier",
)
FIELDS = [
    "root",
    "expiry",
    "strike",
    "underlying_symbol",
    "call_underlying_value",
    *[right + suffix for _, right in SIDES for suffix in SUFFIXES],
]


def short_rates(csv, d):
    """Previous available Treasury short curve, with a seven-calendar-day age limit."""
    z = pd.read_csv(csv, usecols=["Date", *TENORS])
    z["Date"] = pd.to_datetime(z.Date, format="%m/%d/%Y")
    earlier = z[z.Date < d].sort_values("Date")
    if earlier.empty or earlier.Date.duplicated().any() or (d - earlier.Date.iat[-1]).days > 7:
        raise ValueError("Need a recent, unique prior Treasury observation")
    row = earlier.iloc[-1]
    values = row[TENORS].to_numpy(float)
    if not np.isfinite(values).all() or np.abs(values).max() > 50:
        raise ValueError("Invalid short rates")
    return row.Date, 2 * np.log1p(values / 200)


def convert(csv, rates, date, late=False):
    """Validate the series identifiers and New York clock. Return the supported tenors."""
    d = session(date)
    if d.weekday() > 4:
        raise ValueError("Expected a business day")
    minute = 975 if late else 960
    stamp = d + pd.Timedelta(minutes=minute)
    prior, y = short_rates(rates, d)
    raw = pd.read_csv(csv, usecols=FIELDS)
    table = raw[raw.root.isin(["SPX", "SPXW", "VIX"])].copy()
    ex = pd.to_datetime(table.expiry, format="%Y-%m-%d")
    relevant = (ex > d) & ((ex - d).dt.days <= 141)
    table = table[relevant]
    ex = ex.loc[table.index]
    if (
        not {"SPX", "VIX"}.issubset(table.root)
        or not table.underlying_symbol.eq("^" + table.root.str[:3]).all()
    ):
        raise ValueError("Missing or wrong index root")
    spot = float(table.loc[table.root.eq("SPX"), "call_underlying_value"].median())
    k = pd.to_numeric(table.strike)
    if not np.isfinite(k).all() or (np.abs(k * 1000 - np.round(k * 1000)) > 1e-6).any():
        raise ValueError("Invalid strike precision")
    years = (
        (ex - stamp).dt.total_seconds() / 86400 + np.where(table.root.eq("SPXW"), 16.0, 9.5) / 24
    ) / 365
    frame = pd.DataFrame(
        dict(
            date=d,
            ticker=table.root,
            exdate=ex,
            k=k,
            spot=spot,
            minute=minute,
            rate=np.interp(365 * years, [30, 60, 91, 122, 182], y),
        )
    )
    symbol = table.root.str.pad(6, side="right") + ex.dt.strftime("%y%m%d")
    token = (k * 1000).round().astype(int).astype(str).str.zfill(8)
    ages = []
    for cp, name in SIDES:
        ids = table[name + "_osi_identifier"]
        if not ids.eq(symbol + cp + token).all():
            raise ValueError("Unexpected contract identifier")
        times = (
            pd.to_datetime(table[name + "_message_time"], format="ISO8601", utc=True)
            .dt.tz_convert("America/New_York")
            .dt.tz_localize(None)
        )
        if (
            not times.dt.normalize().eq(d).all()
            or (times > stamp).any()
            or (stamp - times.max()).total_seconds() > 120
        ):
            raise ValueError("Mismatched session date or clock")
        ages.extend((stamp - times).dt.total_seconds().tolist())
        for side in ("bid", "ask"):
            frame[cp + side] = table[name + "_last_disseminated_market_" + side]
        frame[cp + "volume"] = 0
    book = quotes(frame)
    return book[[*QUOTE_COLUMNS, "minute"]], dict(
        stamp=str(stamp),
        rate_date=str(prior.date()),
        pairs=len(book),
        median_age_seconds=float(np.median(ages)),
        max_age_seconds=float(np.max(ages)),
        turnover_available=False,
    )
