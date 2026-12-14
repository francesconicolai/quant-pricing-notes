"""Signed cash books on one linked expiry pair and joint stress repricing."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp

from .transport import audit

VANILLA = ("SPX_PUT", "SPX_CALL", "VIX_PUT", "VIX_CALL")
TRIGGERED = ("VIX_CALL_BELOW", "VIX_CALL_AT_OR_ABOVE")
COLUMNS = ("product", "quantity", "strike", "barrier")
MULTIPLIER = 100.0


@dataclass(frozen=True)
class Leg:
    product: str
    quantity: int
    strike: float
    barrier: float | None = None

    def __post_init__(self):
        if self.product not in VANILLA + TRIGGERED:
            raise ValueError(f"Unsupported contract {self.product}")
        if (
            not isinstance(self.quantity, (int, np.integer))
            or isinstance(self.quantity, bool)
            or not 0 < abs(self.quantity) <= 1_000_000
            or not np.isfinite(self.strike)
            or self.strike <= 0
        ):
            raise ValueError("Require signed integer lots and positive strikes")
        if self.product in TRIGGERED:
            if self.barrier is None or not np.isfinite(self.barrier) or self.barrier <= 0:
                raise ValueError("A triggered VIX call requires a positive SPX level")
        elif self.barrier is not None:
            raise ValueError("Vanillas cannot carry an SPX trigger")

    def values(self, w, grids):
        """Discounted per-contract payoff arrays in USD."""
        x, v, y = grids
        sign = -1 if self.product.endswith("_PUT") else 1
        if self.product.startswith("SPX_"):
            return None, MULTIPLIER * w.y.df * np.maximum(sign * (w.y.f * y - self.strike), 0)
        cash = MULTIPLIER * w.v.df * np.maximum(sign * (v - self.strike), 0)
        if self.product in TRIGGERED:
            inside = x * w.x.f < self.barrier
            if self.product == "VIX_CALL_AT_OR_ABOVE":
                inside = ~inside
            return inside[:, None] * cash[None, :], None
        return cash[None, :], None

    def unit_pv(self, law):
        early, late = self.values(law.w, law.grids)
        if late is not None:
            return float(law.marginals[2] @ late)
        return float((law.p.sum(2) * early).sum())


@dataclass(frozen=True)
class Book:
    legs: tuple[Leg, ...]

    def __post_init__(self):
        if not self.legs or not all(isinstance(k, Leg) for k in self.legs):
            raise ValueError("Use at least one valid position")

    @classmethod
    def from_frame(cls, frame):
        if not set(COLUMNS) <= set(frame):
            raise ValueError("Positions need product, quantity, strike and barrier")
        legs = []
        for r in frame[list(COLUMNS)].itertuples(index=False):
            qty = float(r.quantity)
            if not np.isfinite(qty) or qty != int(qty) or isinstance(r.quantity, bool):
                raise ValueError("Invalid position quantity")
            legs.append(
                Leg(
                    r.product,
                    int(qty),
                    float(r.strike),
                    None if pd.isna(r.barrier) else float(r.barrier),
                )
            )
        return cls(tuple(legs))

    @property
    def unit(self):
        """Normalize the LP to premium points per gross contract."""
        return MULTIPLIER * sum(abs(leg.quantity) for leg in self.legs)

    def components(self, w, grids):
        early = np.zeros((len(grids[0]), len(grids[1])))
        late = np.zeros(len(grids[2]))
        for k in self.legs:
            a, b = k.values(w, grids)
            if a is not None:
                early += k.quantity * a
            if b is not None:
                late += k.quantity * b
        return early, late

    def pv(self, law):
        early, late = self.components(law.w, law.grids)
        return float((early * law.p.sum(2)).sum() + law.p.sum((0, 1)) @ late)

    def report(self, law, equity=0.05, vol=1.0):
        """A simultaneous shock need not equal the sum of separate revaluations."""
        audit(law)
        if not 0 < equity < 1 or not np.isfinite(vol) or vol <= 0:
            raise ValueError("Use a fractional SPX change in (0,1) and VIX points above zero")
        base = self.pv(law)
        legs = []
        for leg in self.legs:
            amount = leg.unit_pv(law)
            legs.append(dict(**vars(leg), unit=amount, pv=leg.quantity * amount))
        if not np.isclose(sum(r["pv"] for r in legs), base, atol=1e-6, rtol=1e-10):
            raise ArithmeticError("Book value did not reconcile")
        cases = []
        separate = {}
        for ds, dv in (
            (-equity, 0),
            (equity, 0),
            (0, vol),
            (0, -vol),
            (-equity, vol),
            (equity, -vol),
            (-equity, -vol),
            (equity, vol),
        ):
            row = dict(spx_pct=100 * ds, vix_points=dv)
            try:
                changed = stress(law, ds, dv)
            except (ValueError, ArithmeticError) as exc:
                cases.append(
                    dict(
                        **row,
                        available=False,
                        pv=None,
                        change=None,
                        interaction=None,
                        reason=str(exc),
                    )
                )
                continue
            price = self.pv(changed)
            dt = price - base
            separate[ds, dv] = dt
            cross = dt - separate[ds, 0] - separate[0, dv] if ds and dv else 0.0
            cases.append(dict(**row, available=True, pv=price, change=dt, interaction=cross))
        return dict(
            pv=base,
            unit="USD",
            legs=legs,
            scenarios=cases,
            date=str(law.w.date.date()),
            vix_expiry=str(law.w.expiry.date()),
            spx_expiry=str((law.w.expiry + pd.Timedelta(days=30)).date()),
            spx_forward=law.w.y.f,
            early_forward=law.w.x.f,
            vix_forward=law.w.v.f,
            audit=audit(law),
        )


def stress(law, equity=0.0, vol=0.0):
    """Reweight V given X while preserving X and the conditional Y kernels.

    Each early SPX state retains its total mass. The exponential tilt is
    common across x, normalized within rows, and targets a VIX forward
    displacement in points. A separate proportional move shifts SPX spot
    and both forwards, leaving the normalized law unchanged. Original
    displayed quote bands are not constraints on this scenario.
    """
    if not np.isfinite([equity, vol]).all() or equity <= -1:
        raise ValueError("Invalid stress")
    check = audit(law)
    w = law.w
    shift = 1.0 + equity
    x = replace(w.x, f=shift * w.x.f)
    y = replace(w.y, f=shift * w.y.f)
    target = w.v.f + vol
    v = replace(w.v, f=target)
    p = law.p
    if vol:
        levels = law.grids[1]
        joint = p.sum(axis=2)
        mass = joint.sum(axis=1)
        current = joint > 0
        lower = mass @ np.where(current, levels, np.inf).min(axis=1, initial=levels[-1])
        upper = mass @ np.where(current, levels, -np.inf).max(axis=1, initial=levels[0])
        if not lower + 1e-9 < target < upper - 1e-9:
            raise ValueError(
                f"VIX forward {target:.6g} outside movable conditional support [{lower:.6g}, {upper:.6g}]"
            )
        logp = np.full_like(joint, -np.inf, dtype=float)
        np.log(joint, where=current, out=logp)
        live = mass > 0

        def weights(theta):
            z = logp[live] + theta * (levels - target)
            return mass[live, None] * np.exp(z - logsumexp(z, axis=1)[:, None])

        def gap(theta):
            return float(weights(theta).sum(0) @ levels - target)

        side = 1 if target > check["mean_v"] else -1
        extent = 1.0
        while side * gap(side * extent) < 0 and extent <= 1e5:
            extent *= 2
        if side * gap(side * extent) < 0:
            raise ValueError("Could not bracket VIX stress")
        root = brentq(gap, *sorted((0.0, side * extent)), xtol=1e-13)
        tilted = np.zeros_like(joint)
        tilted[live] = weights(root)
        p = (
            np.divide(p, joint[:, :, None], out=np.zeros_like(p), where=current[:, :, None])
            * tilted[:, :, None]
        )
        if not np.allclose(mass, p.sum((1, 2)), atol=1e-9, rtol=0):
            raise ArithmeticError("Tilt changed the early SPX distribution")
    changed = replace(
        law, p=p, w=replace(w, spot=w.spot * shift, x=x, v=v, y=y), status="conditional scenario"
    )
    audit(changed)
    return changed


def example():
    return pd.DataFrame(
        [
            ("SPX_PUT", -3, 4800, None),
            ("VIX_CALL", 12, 23, None),
            ("VIX_CALL_BELOW", -8, 23, 4650),
        ],
        columns=COLUMNS,
    )
