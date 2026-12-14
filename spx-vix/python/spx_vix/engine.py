"""A linked monthly law with visible-only quote inputs and explicit residuals."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import bounds
from .black import greeks, implied
from .gaps import mask
from .law import Law, payoff
from .market import Window, bracket, expiry_pair
from .peers import Peers
from .quote_range import intervals
from .quotes import Mask, merged, quantize, sample, weight
from .structured import calibrated
from .transport import audit, calibrate, distribution


@dataclass
class MarketRequest:
    w: Window
    v: Mask
    y: Mask


def request(day, expiry=None, spx=(), vix=()):
    e, u = expiry_pair(day, expiry)
    masks = []
    for ticker, t, targets in (("VIX", e, vix), ("SPX", u, spx)):
        k = np.asarray(targets, float)
        if k.ndim != 1 or not np.isfinite(k).all() or (k <= 0).any() or len(np.unique(k)) != len(k):
            raise ValueError("Supply distinct positive finite strikes")
        m = sample(day[day.ticker.eq(ticker) & day.exdate.eq(t)], targets=k)
        if len(np.intersect1d(m.obs.k, k)) or not np.array_equal(m.request.k, np.sort(k)):
            raise ArithmeticError("Invalid hidden strikes")
        masks.append(m)
    v, y = masks
    return MarketRequest(bracket(day, e, v.obs, y.obs), v, y)


def hide(day, expiry, fold, run):
    """Remove both rights. Do not return unbracketed hidden wings to the fit."""
    e, u = expiry_pair(day, expiry)
    drop = np.zeros(len(day), bool)
    targets = []
    for ticker, t in (("SPX", u), ("VIX", e)):
        take = day.ticker.eq(ticker) & day.exdate.eq(t)
        inside, outside = mask(day[take], fold, run)
        targets.append(inside)
        drop |= (take & day.k.isin(outside)).to_numpy()
    return request(day[~drop], e, *targets), int(drop.sum())


def _slice(m, models):
    if not len(m.request.k):
        return m.obs, np.empty(0)
    raw = models.estimate(m) if models else m.x.linear.to_numpy()
    if not np.isfinite(raw).all():
        raise ArithmeticError("Invalid quote correction")
    return merged(m, quantize(m, raw), weight(m)), raw


def _prices(m, law, j, raw, margin):
    if not len(m.request.k):
        return pd.DataFrame()
    s = m.request
    spot = s.f
    d = s.df
    k = s.k
    signs = np.where(k >= spot, 1, -1)
    linear = m.x.linear.to_numpy()
    rounded = distribution(merged(m, quantize(m, linear), weight(m)))
    local_cubic = linear + (m.x.poly11 * m.x.norm).to_numpy()
    polynomial = distribution(merged(m, quantize(m, local_cubic), weight(m)))
    model = payoff(s, law.grids[j]) @ law.marginals[j]
    bands = intervals(m.obs, k)
    vol = implied(spot, k, s.t, model, signs, d)
    delta, gamma, vega = greeks(spot, k, s.t, vol, signs, d)
    z = pd.DataFrame(
        dict(
            asset="VIX" if j == 1 else "SPX",
            strike=k,
            right=np.where(signs == 1, "C", "P"),
            forward=spot,
            linear_iv=linear,
            pchip_iv=linear + (m.x.cubic * m.x.norm).to_numpy(),
            quadratic_iv=linear + (m.x.quad7 * m.x.norm).to_numpy(),
            limited_iv=np.clip(linear, bands.lower, bands.upper),
            rounded_iv=payoff(s, rounded.grid) @ rounded.prob,
            rounded_cubic=payoff(s, polynomial.grid) @ polynomial.prob,
            raw=raw,
            standalone=payoff(s, margin.grid) @ margin.prob,
            model=model,
            low=bands.lower,
            high=bands.upper,
            widening=bands.widening,
            model_gap=bands.gap(model),
            implied_vol=vol,
            forward_delta=delta,
            forward_gamma=gamma,
            vega_per_point=vega,
            call=model + d * np.maximum(spot - k, 0),
            put=model + d * np.maximum(k - spot, 0),
            scored=m.hidden.scored.to_numpy(bool),
            withheld_mid=m.hidden.mid.to_numpy(),
            bid=m.hidden.bid.to_numpy(),
            ask=m.hidden.ask.to_numpy(),
        )
    )
    if not np.isfinite(z[["linear_iv", "rounded_iv", "model", "low", "high"]]).all().all():
        raise ArithmeticError("Nonfinite premium")
    return z


@dataclass
class Fit:
    law: Law
    prices: pd.DataFrame
    method: str
    correction: str
    solver: dict

    def summary(self, trigger=0.95, strike=25.0, include_range=False):
        law = self.law
        fit = law.quotes()
        report = dict(
            date=str(law.w.date.date()),
            vix_expiry=str(law.w.expiry.date()),
            spx_expiry=str((law.w.expiry + pd.Timedelta(days=30)).date()),
            method=self.method,
            correction=self.correction,
            solver=self.solver,
            audit=audit(law),
            visible={
                s.kind: dict(
                    n=len(s.k),
                    forward=s.f,
                    discount=s.df,
                    inside=fit.loc[fit.slice.eq(s.kind), "inside"].mean(),
                    worst=fit.loc[fit.slice.eq(s.kind), "outside"].max(),
                )
                for s in law.w.legs
            },
            quotes=self.prices.to_dict("records"),
            hybrid=bounds.hybrid(law, trigger, strike),
        )
        if include_range:
            report["fixed_marginals"] = bounds.envelope(law, trigger, strike)
        return report


def fit(req, models=None, rho=-0.72, fast=True):
    """Preserve both target marginals if possible. Audit every emitted law."""
    if not np.isfinite(rho) or abs(rho) >= 1:
        raise ValueError("The prior correlation must be strictly between -1 and 1")
    if isinstance(models, Peers):
        models.validate(req.w)
    elif models is not None and models.through >= req.w.date:
        raise ValueError("Training dates overlap pricing")
    with threadpool_limits(limits=1):
        v, rawv = _slice(req.v, models)
        y, rawy = _slice(req.y, models)
        w = replace(req.w, v=v, y=y)
        dv, dy = distribution(v), distribution(y)
        diag = {}
        law = None
        if fast:
            try:
                law, diag = calibrated(w, dv, dy, rho=rho)
                method = "structured23"
                audit(law)
            except (RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                diag = {"fallback": str(exc)}
                law = None
        if law is None:
            law, method = calibrate(w, dv, dy, rho=rho)
        law = replace(law, w=req.w)
        audit(law)
        records = [_prices(req.v, law, 1, rawv, dv), _prices(req.y, law, 2, rawy, dy)]
        frame = pd.concat(records, ignore_index=True)
    if isinstance(models, Peers):
        name = f"other expiries at this close, run {models.run}"
        diag["other_expiries"] = models.details()
    elif models is None:
        name = "IV, tick rounding and convex projection"
    else:
        name = "blocks" if models.blocks else "single"
    return Fit(law, frame, method, name, diag)


def value(day, expiry=None, spx=(), vix=(), models=None, rho=-0.72, fast=True):
    return fit(request(day, expiry, spx, vix), models, rho, fast)
