"""Daily matched contracts and historical shocks for a fixed client book.

The physical moves are deliberately independent of the risk-neutral law.
A shock is usable only once its end date has arrived.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .black import greeks, implied, price
from .market import expiry_pair, infer_forward, numeric, otm, validate_dates

FUTURES = ["date", "es_expiry", "vx_expiry", "es", "vx", "es_volume", "vx_volume"]
ROOTS = ("SPX", "VIX")
GRID = np.linspace(-2.5, 2.5, 21)
MULTIPLIER = {"ES": 50.0, "VX": 1000.0, "SPX": 100.0, "VIX": 100.0}
FEES = {"ES": 2.0, "VX": 2.50, "SPX": 1.25, "VIX": 1.50}
PART = {"ES": 0.001, "VX": 0.02, "SPX": 0.10, "VIX": 0.10}
CLIPS = {
    25: {"ES": 50, "VX": 10, "SPX": 25, "VIX": 25},
    10: {"ES": 25, "VX": 5, "SPX": 10, "VIX": 10},
}
Key = tuple[str, pd.Timestamp, float]


@dataclass(frozen=True)
class Instrument:
    root: str
    expiry: pd.Timestamp
    strike: float
    mid: float
    half: float
    volume: float
    iv: float = 0.0
    delta: float = 0.0
    mark_only: bool = False

    @property
    def key(self):
        return self.root, self.expiry, self.strike

    @property
    def value(self):
        return MULTIPLIER[self.root] * self.mid

    @property
    def cash_spread(self):
        return MULTIPLIER[self.root] * self.half

    @property
    def future(self):
        return self.root in ("ES", "VX")

    def capacity(self, limits):
        if self.mark_only:
            return 0
        if not np.isfinite(self.volume) or self.volume < 0:
            raise ValueError("Unavailable turnover")
        lots = int(np.floor(self.volume * PART[self.root] * limits.fraction + 1.0e-9))
        return min(lots, CLIPS[limits.clip][self.root])

    def costs(self, n, limits, reserve=False):
        lots = abs(n)
        if not lots:
            return np.zeros(3)
        cap = self.capacity(limits)
        if int(lots) != lots or (not reserve and lots > cap):
            raise ArithmeticError("Execution above available size")
        half = self.cash_spread
        return (
            limits.cost
            * lots
            * np.array([half, FEES[self.root], 0.4 * half * np.sqrt(lots / max(1, cap))])
        )

    @property
    def name(self):
        suffix = f" {'P' if self.root == 'SPX' else 'C'} {self.strike:g}" if self.strike else ""
        return f"{self.root} {self.expiry.date()}{suffix}"


@dataclass
class Curve:
    f: float
    t: float
    df: float
    atm: float
    log_strikes: np.ndarray
    vol: np.ndarray

    def at(self, k):
        return np.interp(np.log(k / self.f), self.log_strikes, self.vol)


@dataclass
class Snapshot:
    date: pd.Timestamp
    e: pd.Timestamp
    rate: float
    futures: tuple[Key, Key]
    curves: dict[str, Curve]
    records: dict[Key, Instrument]

    def get(self, k):
        if k not in self.records:
            raise ValueError(f"Missing usable mark on {self.date.date()} for {k}")
        return self.records[k]

    def client(self, put, call):
        return (
            self.get(("SPX", self.e + pd.Timedelta(days=30), float(put))).key,
            self.get(("VIX", self.e, float(call))).key,
        )


def _surface(day, row):
    e, u = expiry_pair(day, row.vx_expiry)
    es = Instrument("ES", row.es_expiry, 0.0, row.es, 0.125, row.es_volume)
    vx = Instrument("VX", e, 0.0, row.vx, 0.025, row.vx_volume)
    records = {es.key: es, vx.key: vx}
    curves = {}
    for root, e2, cp, sign in (("SPX", u, "P", -1), ("VIX", e, "C", 1)):
        q = day[day.ticker.eq(root) & day.exdate.eq(e2)].sort_values("k")
        f = infer_forward(q)
        o = otm(q, f)
        usable = o[o.good & o.width.le(1.5 * o.mid) & np.isfinite(o.iv)]
        if len(usable) < 8 or not usable.k.min() < f < usable.k.max():
            raise ValueError(f"Incomplete risk smile on {row.date.date()} for {root}")
        t, df = q.t.iat[0], q.df.iat[0]
        c = Curve(
            f,
            t,
            df,
            float(np.interp(0, usable.x, usable.iv)),
            usable.x.to_numpy(),
            usable.iv.to_numpy(),
        )
        curves[root] = c
        k = q.k.to_numpy()
        mid = q[cp + "mid"].to_numpy()
        width = q[cp + "width"].to_numpy()
        vols = implied(f, k, t, mid, sign, df)
        trade = np.isfinite(vols) & (mid > 0.5 * width) & (width <= 1.5 * mid)
        # A missing IV is not a missing cash mark. Keep the observed
        # premium for P&L. Use only the contemporaneous curve for risk
        # on an unreliable right. Give it zero order and volume capacity.
        risk_iv = np.where(trade, vols, c.at(k))
        delta, _, _ = greeks(f, k, t, risk_iv, sign, df)
        for i, volume in enumerate(q[cp + "volume"]):
            if mid[i] > 0:
                leg = Instrument(
                    root,
                    e2,
                    k[i],
                    mid[i],
                    0.5 * width[i],
                    volume if trade[i] else 0.0,
                    risk_iv[i],
                    delta[i],
                    not trade[i],
                )
                records[leg.key] = leg
    return Snapshot(
        row.date,
        e,
        float(-np.log(curves["VIX"].df) / curves["VIX"].t),
        (es.key, vx.key),
        curves,
        records,
    )


def tape(panel, futures):
    """Require one regular close per contract pair and no silent calendar joins."""
    if futures.empty or not set(FUTURES) <= set(futures):
        raise ValueError(f"Expected {FUTURES}")
    f = futures[FUTURES].copy()
    validate_dates(f, FUTURES[:3])
    numeric(f, FUTURES[3:])
    amounts = f[["es_volume", "vx_volume"]]
    if (
        f.date.duplicated().any()
        or (f.es_expiry <= f.date).any()
        or (f.vx_expiry <= f.date).any()
        or (f[["es", "vx"]] <= 0).any().any()
        or (amounts < 0).any().any()
        or (amounts % 1 != 0).any().any()
        or set(panel.date) != set(f.date)
        or (panel.minute != 960).any()
    ):
        raise ValueError(
            "Use aligned regular closes with positive futures and whole nonnegative volumes"
        )
    groups = {d: g for d, g in panel.groupby("date")}
    return [_surface(groups[row.date], row) for row in f.sort_values("date").itertuples()]


@dataclass
class Shocks:
    through: pd.Timestamp
    dt: np.ndarray
    weight: np.ndarray
    forwards: np.ndarray
    futures: np.ndarray
    vol: np.ndarray
    edge: np.ndarray


class _ReplayWindow(tuple):
    """Share historical shocks only within the comparison of one immutable tape.

    Account holdings, orders, risk weights and fill information never enter
    this cache. A new scheduled start gets a new window, even on the same day.
    """

    def __new__(cls, snapshots):
        obj = super().__new__(cls, snapshots)
        obj._history = {}
        return obj


def shocks(days, i, minimum=60):
    """Use the last 756 completed, unrolled transitions. Fixed-strike IV shocks."""
    if not isinstance(days, _ReplayWindow):
        return _transitions(days, i, minimum)
    key = i, minimum
    if key not in days._history:
        result = _transitions(days, i, minimum)
        for array in vars(result).values():
            if isinstance(array, np.ndarray):
                array.setflags(write=False)
        days._history[key] = result
    return days._history[key]


def _transitions(days, i, minimum):
    if i < 0 or i >= len(days) or minimum < 5:
        raise ValueError("Require a valid index and at least five observations")
    dates = []
    elapsed = []
    rets = []
    futures = []
    shape = []
    edges = []
    for a, b in zip(days[max(0, i - 756) : i], days[max(0, i - 756) + 1 : i + 1], strict=True):
        dt = (b.date - a.date).days
        if b.date > days[i].date or dt <= 0:
            raise ValueError("History must increase strictly and end on the decision date")
        if dt > 4 or a.futures != b.futures:
            continue
        dates.append(b.date)
        elapsed.append(dt / 365.0)
        futures.append([b.get(k).mid / a.get(k).mid - 1.0 for k in a.futures])
        ret = []
        changes = []
        fringe = []
        for root in ROOTS:
            old, new = a.curves[root], b.curves[root]
            k = old.f * np.exp(GRID * old.atm * np.sqrt(old.t))
            ret.append(new.f / old.f - 1.0)
            changes.append(np.log(new.at(k) / old.at(k)))
            fringe.append(
                np.mean(
                    [
                        (np.log(k / c.f) < c.log_strikes[0]) | (np.log(k / c.f) > c.log_strikes[-1])
                        for c in (old, new)
                    ]
                )
            )
        rets.append(ret)
        shape.append(changes)
        edges.append(fringe)
    if len(dates) < minimum or dates[-1] != days[i].date:
        raise ValueError("Insufficient completed shocks or last transition crosses a roll")
    w = np.exp2((np.arange(len(dates)) - len(dates) + 1) / 252.0)
    return Shocks(
        dates[-1],
        np.array(elapsed),
        w / w.sum(),
        np.array(rets),
        np.array(futures),
        np.array(shape),
        np.array(edges),
    )


def _moves(mat, z):
    j = int(np.clip(np.searchsorted(GRID, z), 1, len(GRID) - 1))
    s = np.clip((z - GRID[j - 1]) / (GRID[j] - GRID[j - 1]), 0.0, 1.0)
    return (1.0 - s) * mat[:, j - 1] + s * mat[:, j]


def pnl(day, history, keys):
    """Full fixed-strike repricing and a two-point smile approximation on the same paths."""
    if history.through > day.date:
        raise ValueError("Look-ahead in risk history")
    n = len(history.dt)
    full = np.empty((n, len(keys)))
    smile = np.empty_like(full)
    for j, k in enumerate(keys):
        leg = day.get(k)
        if leg.root in ("ES", "VX"):
            full[:, j] = smile[:, j] = history.futures[:, int(leg.root == "VX")] * leg.value
            continue
        col = ROOTS.index(leg.root)
        cp = 2 * col - 1
        curve = day.curves[leg.root]
        t = curve.t
        next_t = t - history.dt
        if next_t.min() <= 0:
            raise ValueError("Shock extends to or beyond expiry")
        df = curve.df ** (next_t / t)
        f = curve.f
        ending = f * (1.0 + history.forwards[:, col])
        z = np.log(leg.strike / f) / (curve.atm * np.sqrt(t))
        moves = history.vol[:, col]
        v = leg.iv * np.exp(_moves(moves, z))
        anchor = price(f, leg.strike, t, leg.iv, cp, curve.df) if leg.mark_only else leg.mid
        baseline = anchor * np.exp(day.rate * history.dt)
        full[:, j] = 100 * (price(ending, leg.strike, next_t, v, cp, df) - baseline)
        atm = curve.atm * np.expm1(_moves(moves, 0.0))
        wing = curve.at(f * np.exp(cp * curve.atm * np.sqrt(t))) * np.expm1(_moves(moves, cp))
        shift = atm + np.clip(cp * z, -0.5, 1.75) * (wing - atm)
        _, _, vega = greeks(f, leg.strike, t, leg.iv, cp, curve.df)
        theta = price(f, leg.strike, next_t, leg.iv, cp, df) - baseline
        smile[:, j] = 100 * (theta + leg.delta * (ending - f) + 100 * vega * shift)
    if not np.isfinite(full).all() or not np.isfinite(smile).all():
        raise ArithmeticError("Nonfinite P&L forecast")
    return full, smile
