"""Point-in-time market and discount conventions. One row per strike."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .black import greeks, implied

AM_OFFSET = 6.5 / 24
KEY = ["date", "ticker", "exdate", "k"]


def valid_pair(x):
    return (x.Cwidth >= 0) & (x.Pwidth >= 0) & (x.Cbid > 0) & (x.Pbid > 0) & (x.k > 0)


def infer_forward(x, visible=None):
    """Median parity among narrow near-ATM pairs. No vendor IV, delta or forward."""
    good = valid_pair(x)
    if visible is not None:
        good &= visible
    a = x.loc[good]
    if len(a) < 3:
        raise ValueError("Insufficient paired quotes to estimate forward")
    at = a.par.median()
    if not np.isfinite(at) or at <= 0:
        raise ValueError("Nonpositive forward from put-call parity")
    score = (a.Cwidth + a.Pwidth) / at + 0.08 * np.abs(np.log(a.k / at))
    return float(a.loc[score.nsmallest(11).index, "par"].median())


def otm(z, forward):
    """Leave invalid quotes flagged. Forward is independent of the OTM choice."""
    z = z.copy()
    z["f"] = forward
    z["x"] = np.log(z.k / z.f)
    call = z.k >= z.f
    z["sign"] = np.where(call, 1, -1)
    for c in ["bid", "ask", "mid", "id", "width", "volume"]:
        z[c] = np.where(call, z["C" + c], z["P" + c])
    z["good"] = (z.bid > 0) & (z.ask >= z.bid) & (z.k > 0) & (z.mid < z.df * np.minimum(z.f, z.k))
    z["iv"] = implied(z.f.values, z.k.values, z.t.values, z.mid.values, z.sign.values, z.df.values)
    z["delta"], z["gamma"], z["vega"] = greeks(z.f, z.k, z.t, z.iv, z.sign, z.df)
    return z


@dataclass
class Slice:
    kind: str
    f: float
    df: float
    t: float
    k: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    sources: str

    @property
    def mid(self):
        return (self.bid + self.ask) / 2

    @property
    def half(self):
        return (self.ask - self.bid) / 2


@dataclass
class Window:
    date: pd.Timestamp
    expiry: pd.Timestamp
    spot: float
    x: Slice
    v: Slice
    y: Slice

    @property
    def legs(self):
        return (self.x, self.v, self.y)


def observed(q, kind, forward=None):
    f = infer_forward(q) if forward is None else float(forward)
    a = otm(q, f)
    a = a[a.good & (a.width <= a.mid * 1.5)].sort_values("k")
    if len(a) < 8:
        raise ValueError(f"{kind}: fewer than 8 reliable OTM quotes")
    r = a.iloc[0]
    return Slice(
        kind,
        f,
        float(r.df),
        float(r.t),
        a.k.values,
        a.bid.values,
        a.ask.values,
        f"{r.ticker} {r.exdate.date()} {'AM' if r.am else 'PM'}",
    )


def interpolate(a, b, date, t, curve):
    """Interpolate forward-normalized premium bands, including the intrinsic kink."""
    if not a.t < t < b.t:
        raise ValueError("Target is not bracketed")
    weight = (t - a.t) / (b.t - a.t)
    f = a.f * (b.f / a.f) ** weight
    df = np.exp(-curve(date, t * 365) * t)
    near = b if weight > 0.5 else a
    z = near.k / near.f
    z = z[
        (z >= max(a.k.min() / a.f, b.k.min() / b.f)) & (z <= min(a.k.max() / a.f, b.k.max() / b.f))
    ]

    def prices(o, col):
        m = o.k / o.f
        return np.interp(z, m, getattr(o, col) / (o.f * o.df) + np.maximum(1 - m, 0)) - np.maximum(
            1 - z, 0
        )

    def band(col):
        return f * df * ((1 - weight) * prices(a, col) + weight * prices(b, col))

    return Slice(
        "X",
        f,
        df,
        t,
        z * f,
        band("bid"),
        band("ask"),
        f"{1 - weight:.3f} x {a.sources} + {weight:.3f} x {b.sources}",
    )


QUOTE_COLUMNS = [*KEY, "spot", "rate", "Cbid", "Cask", "Pbid", "Pask", "Cvolume", "Pvolume"]


def session(d):
    x = pd.Timestamp(d)
    if pd.isna(x) or x.tzinfo is not None or x != x.normalize():
        raise ValueError("Use an unzoned session date in YYYY-MM-DD format")
    return x


def validate_dates(frame, columns):
    for name in columns:
        d = pd.to_datetime(frame[name], format="%Y-%m-%d", errors="raise")
        if d.isna().any() or d.dt.tz is not None or (d != d.dt.normalize()).any():
            raise ValueError(f"Invalid {name}")
        frame[name] = d.astype("datetime64[ns]")


def numeric(frame, columns):
    for name in columns:
        frame[name] = pd.to_numeric(frame[name], errors="raise").astype(float)
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"Nonfinite {name}")


def quotes(frame):
    """Prepare a panel of paired end-of-day quotes. Vendor Greeks never enter."""
    if frame.empty or not set(QUOTE_COLUMNS).issubset(frame):
        raise ValueError(f"Supply paired quotes {QUOTE_COLUMNS}")
    q = frame[QUOTE_COLUMNS].copy()
    q["minute"] = frame["minute"] if "minute" in frame else 960
    validate_dates(q, ["date", "exdate"])
    numeric(
        q, ["k", "spot", "rate", "minute", "Cbid", "Cask", "Pbid", "Pask", "Cvolume", "Pvolume"]
    )
    if (
        q.duplicated(KEY).any()
        or (q.exdate <= q.date).any()
        or not q.ticker.isin(["SPX", "SPXW", "VIX"]).all()
        or q.k.min() <= 0
        or q.spot.min() <= 0
        or q.rate.abs().max() > 0.5
        or not q.minute.isin([960, 975]).all()
        or (q.groupby("date")[["minute", "spot"]].nunique() > 1).any().any()
        or (q.groupby(["date", "exdate", "ticker"]).rate.nunique() > 1).any()
    ):
        raise ValueError("Duplicate strike, bad dates or inconsistent clocks, spot or rates")
    q = q.sort_values(KEY).reset_index(drop=True)
    for j, cp in enumerate("CP"):
        b, a, v = q[cp + "bid"], q[cp + "ask"], q[cp + "volume"]
        if (b < 0).any() or (b > a).any() or (v < 0).any() or (v % 1 != 0).any():
            raise ValueError("Negative or crossed market, or invalid lot volume")
        q[cp + "mid"] = 0.5 * (a + b)
        q[cp + "width"] = a - b
        q[cp + "id"] = 2 * q.index + j
    q["am"] = (q.ticker != "SPXW").astype(int)
    q["dte"] = (q.exdate - q.date).dt.days
    q["t"] = (q.dte + ((960 - q.minute) / 1440) - AM_OFFSET * q.am) / 365
    q["df"] = np.exp(-q.rate * q.t)
    q["par"] = q.k + (q.Cmid - q.Pmid) / q.df
    return q


def expiry_pair(day, expiry=None):
    """Ordinary monthly Wednesday VIX, standard Friday SPX thirty days later."""
    if day.empty or day.date.nunique() != 1:
        raise ValueError("Use one quote session")
    d = day.date.iat[0]
    spx = set(day.loc[day.ticker.eq("SPX"), "exdate"])
    terms = [
        e
        for e in day.loc[day.ticker.eq("VIX"), "exdate"].drop_duplicates()
        if e.weekday() == 2
        and e + pd.Timedelta(days=30) in spx
        and 7 <= (e - d).days <= 105
        and (expiry is None or session(expiry) == e)
    ]
    if not terms:
        raise ValueError("No linked monthly pair with 7 to 105 days remaining")
    e = min(terms, key=lambda z: (abs((z - d).days - 30), z))
    return e, e + pd.Timedelta(days=30)


def bracket(day, e, v, y):
    """Exclude the hidden later strikes even if that smile forms the high bracket."""
    d = day.date.iat[0]
    t = v.t
    maturity = e + pd.Timedelta(days=30)
    groups = {
        (k, expiry): g
        for (k, expiry), g in day.loc[day.ticker.isin(["SPX", "SPXW"])].groupby(
            ["ticker", "exdate"]
        )
    }
    ordered = sorted((g.t.iat[0], a, u) for (a, u), g in groups.items())

    def side(early):
        for when, a, u in reversed(ordered) if early else ordered:
            if (when - t) * (-1 if early else 1) <= 1e-8 or abs(when - t) * 365 > 36:
                continue
            if a == "SPX" and u == maturity:
                from dataclasses import replace

                return replace(y, kind="X")
            try:
                return observed(groups[a, u], "X")
            except ValueError:
                continue
        raise ValueError("No usable SPX smiles on both sides of VIX expiry")

    low, high = side(True), side(False)
    if (high.t - low.t) * 365 > 36.000001:
        raise ValueError("Early index bracket wider than 36 days")
    x = interpolate(low, high, d, t, lambda *_: -np.log(v.df) / v.t)
    if any(len(s.k) < 8 or not s.k[0] < s.f < s.k[-1] for s in (x, v, y)):
        raise ValueError("Need eight visible strikes spanning each forward")
    return Window(d, e, float(day.spot.iat[0]), x, v, y)
