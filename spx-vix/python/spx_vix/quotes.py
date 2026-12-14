"""Predict only from the visible paired market."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .black import greeks, implied, price
from .market import Slice, infer_forward, otm

V_WEIGHT = 0.35
Y_WEIGHT = 0.18


@dataclass
class Mask:
    visible: pd.DataFrame
    hidden: pd.DataFrame
    obs: Slice
    request: Slice
    x: pd.DataFrame


def sample(q, vx=None, fold=0, targets=None):
    """Remove both rights before computing any features or parity statistics."""
    q = q.sort_values("k")
    if q.empty:
        raise ValueError("Empty chain")
    vix = q.ticker.iloc[0] == "VIX"
    if targets is None:
        m = (np.arange(len(q)) + q.date.iloc[0].dayofyear) % 5 == fold
        strikes = q.k.to_numpy()[m]
    else:
        strikes = np.unique(np.asarray(targets, float))
        m = q.k.isin(strikes).to_numpy()
    kept = q.iloc[~m]
    forward = infer_forward(kept) if vx is None else float(vx)
    a = otm(kept, forward)
    a = a[a.good & (a.width <= a.mid * 1.5) & np.isfinite(a.iv)].sort_values("k")
    if len(a) < 8:
        raise ValueError("Too few reliable strikes")
    inner = (strikes > a.k.iloc[0]) & (strikes < a.k.iloc[-1])
    if targets is not None and not inner.all():
        raise ValueError("Need strikes strictly within visible market")
    strikes = strikes[inner]
    if not len(strikes) and targets is None:
        raise ValueError("No bracketed hidden strikes")
    row = a.iloc[0]
    obs = Slice(
        "V" if vix else "Y",
        forward,
        float(row.df),
        float(row.t),
        a.k.values,
        a.bid.values,
        a.ask.values,
        f"{row.ticker} {row.exdate.date()} AM",
    )
    x = features(a, strikes) if len(strikes) else pd.DataFrame({"norm": [], "linear": []})
    # Evaluation columns are joined after features are complete. At inference a requested
    # strike need not have ever traded or have any stored price.
    h = otm(q.iloc[m], forward).set_index("k").reindex(strikes)
    h["scored"] = h.good.eq(True) & (h.width <= h.mid * 0.5)
    request = Slice(
        obs.kind,
        forward,
        obs.df,
        obs.t,
        strikes,
        h.bid.values,
        h.ask.values,
        obs.sources,
    )
    return Mask(a, h, obs, request, x)


def features(a, k):
    """All expressed in local price or volatility units to transport across eras."""
    f, df, t = a.f.iloc[0], a.df.iloc[0], a.t.iloc[0]
    is_vix = a.ticker.iloc[0] == "VIX"
    x = a.x.to_numpy()
    iv = a.iv.to_numpy()
    spread = a.width.to_numpy()
    mid = a.mid.to_numpy()
    volm = a.volume.to_numpy()
    parity = a.par.to_numpy()
    atm = np.interp(0, x, iv)
    sd = atm * np.sqrt(t)
    xx = np.log(k / f)
    right = np.searchsorted(x, xx)
    left = right - 1
    gap = x[right] - x[left]
    frac = (xx - x[left]) / gap
    q = np.where(k < f, -1, 1)
    linear = np.interp(xx, x, iv)

    def px(s):
        return price(f, k, t, np.maximum(s, 0.0001), q, df)

    p = px(linear)
    tick = 0.01 if is_vix else 0.05
    half = np.maximum(0.5 * np.interp(xx, x, spread), tick * 0.5)
    vega = a.vega.to_numpy()
    _, _, sense = greeks(f, k, t, linear, q, df)
    call = mid + df * np.maximum(f - a.k.to_numpy(), 0)
    add = df * np.maximum(f - k, 0)
    ks = a.k.to_numpy()
    low = ks[left]
    high = ks[right]
    gap_k = high - low
    li = np.maximum(left - 1, 0)
    ri = np.minimum(right + 1, len(x) - 1)
    lsl = np.where(left > 0, (call[left] - call[li]) / np.maximum(low - ks[li], 1e-8), -df)
    rsl = np.where(
        right + 1 < len(x),
        (call[ri] - call[right]) / np.maximum(ks[ri] - high, 1e-8),
        0.0,
    )
    cap = np.interp(k, ks, call) - add
    floor = np.maximum(call[left] + lsl * (k - low), call[right] + rsl * (k - high)) - add
    data = dict(
        linear=p,
        norm=half,
        z=xx / sd,
        x=xx,
        sd=sd,
        days=t * 365,
        atm=atm,
        reliv=linear / atm,
        timevalue=p / np.maximum(half, 1e-6),
        width=half / tick,
        vega=sense / half,
        cross=(x[left] * x[right] < 0).astype(float),
        frac=frac,
        gap=gap / sd,
        step=gap_k / k,
        nearATM=np.minimum(abs(x[left]), abs(x[right])) / sd,
        chord=(cap - p) / half,
        floor=(floor - p) / half,
        left_slope=lsl,
        right_slope=rsl,
        hinge=(rsl - lsl) * gap_k / half,
        call=(q > 0).astype(float),
        tick=p / tick,
        rel_tick=p / tick - np.rint(p / tick),
        round_strike=np.minimum(k % (1 if is_vix else 50), (-k) % (1 if is_vix else 50)) / gap_k,
        cubic=(px(PchipInterpolator(x, iv)(xx)) - p) / half,
    )
    # Averages in price and IV space react differently to rounding and spread changes.
    for j in (1, 2, 3, 5, 8):
        li2 = np.maximum(0, left + 1 - j)
        r = np.minimum(len(x) - 1, right + j - 1)
        slope = (iv[r] - iv[li2]) / (x[r] - x[li2])
        data[f"s{j}"] = slope * sd / atm
        data[f"iv{j}"] = (px(iv[li2] + slope * (xx - x[li2])) - p) / half
        for c, i in [("l", li2), ("r", r)]:
            data[f"{c}q{j}"] = (mid[i] - p) / half
            data[f"{c}k{j}"] = abs(xx - x[i]) / gap
            data[f"{c}w{j}"] = spread[i] / half
            data[f"{c}m{j}"] = np.log1p(volm[i])
            data[f"{c}v{j}"] = (iv[i] - linear) / atm
            data[f"{c}p{j}"] = (parity[i] - f) / half
            data[f"{c}t{j}"] = mid[i] / tick - np.rint(mid[i] / tick)
    for cp in ["C", "P"]:
        take = q == (1 if cp == "C" else -1)
        # Same-right midpoint reconstruction, including the two neighbors around parity.
        p2 = a[cp + "mid"].to_numpy()
        w2 = a[cp + "width"].to_numpy()
        theo = p2 - df * np.maximum((1 if cp == "C" else -1) * (f - ks), 0)
        gap_t = theo - mid
        adj = np.interp(xx, x, gap_t / np.maximum(vega, 1e-5)) * sense / half
        data[cp + "adj"] = np.where(take, adj, 0)
        data[cp + "w"] = np.interp(xx, x, w2) / half
    for name, side in [("bid", a.bid.to_numpy()), ("ask", a.ask.to_numpy())]:
        biv = implied(f, ks, t, side, a.sign.values, df)
        data[name] = (px(np.interp(xx, x, biv)) - p) / half
    data["pool"] = 0.5 * (data["bid"] + data["ask"])
    # Compare local volatility curvature at several noise scales.
    maxn = min(20, len(x))
    loc = np.clip(left[:, None] + np.arange(-maxn, maxn + 1), 0, len(x) - 1)
    dist = abs(x[loc] - xx[:, None])
    duplicated = np.column_stack([np.zeros(len(k), bool), np.diff(loc, axis=1) == 0])
    dist[duplicated] = np.inf
    order = np.argsort(dist, axis=1, kind="stable")[:, :maxn]
    loc = loc[np.arange(len(k))[:, None], order]
    for span in (4, 7, 11, 18):
        i = loc[:, :span]
        d = x[i] - xx[:, None]
        u = d / np.maximum(abs(d).max(axis=1)[:, None], 1e-6)
        w = vega[i] / np.maximum(tick, spread[i]) * np.exp(-u * u)
        w = (w / np.maximum(w.max(axis=1)[:, None], 1e-10)) ** 2
        mat = np.stack([np.ones_like(u), u, u * u], axis=2)
        wt = mat.transpose(0, 2, 1) * w[:, None, :]
        coef = np.linalg.solve(
            wt @ mat + 1e-8 * np.eye(3), wt @ (iv[i] - linear[:, None])[:, :, None]
        )[:, :, 0]
        data[f"quad{span}"] = (px(linear + coef[:, 0]) - p) / half
        data[f"curv{span}"] = coef[:, 2] * sense / half
        resid = iv[i] - linear[:, None] - (mat @ coef[:, :, None])[:, :, 0]
        data[f"noise{span}"] = np.median(abs(resid * vega[i] / half[:, None]), axis=1)
        if span >= 7:
            cubic = np.concatenate([mat, (u * u * u)[:, :, None]], axis=2)
            wc = cubic.transpose(0, 2, 1) * w[:, None, :]
            beta = np.linalg.solve(
                wc @ cubic + 1e-8 * np.eye(4),
                wc @ (iv[i] - linear[:, None])[:, :, None],
            )[:, 0, 0]
            data[f"poly{span}"] = (px(linear + beta) - p) / half
    # Reconstruct forward basis and time value from visible call/put pairs.
    # A noisy futures settlement can create a kink in OTM IV at the forward.
    wpar = a.Cwidth.to_numpy() + a.Pwidth.to_numpy()
    both = (
        (a.Cbid.to_numpy() > 0)
        & (a.Pbid.to_numpy() > 0)
        & (a.Cwidth.to_numpy() >= 0)
        & (a.Pwidth.to_numpy() >= 0)
    )
    rank = np.argsort(np.where(both, wpar / f + 0.08 * abs(x), np.inf))[: min(11, both.sum())]
    f2 = float(np.median(parity[rank])) if len(rank) >= 3 else f
    if not 0.5 * f < f2 < 1.5 * f:
        f2 = f
    fw_err = (f2 - f) * df
    data["basis"] = fw_err / half
    data["basis_local"] = np.interp(xx, x, parity - f) * df / half
    data["weighted_basis"] = (
        (
            np.average(parity[rank] - f, weights=1.0 / np.maximum(0.01, wpar[rank]) ** 2)
            if len(rank)
            else 0
        )
        * df
        / half
    )
    data["width_par"] = np.interp(xx, x, wpar) / half
    sign = a.sign.to_numpy()

    def interp_basis(vol):
        return (price(f2, k, t, np.maximum(vol, 0.0001), q, df) - p) / half

    if f2 != f:
        v2 = implied(f2, ks, t, mid, sign, df)
        v2 = np.where((v2 > 0) & np.isfinite(v2), v2, iv)
    else:
        v2 = iv
    data["basis_iv"] = interp_basis(np.interp(xx, x, v2))
    data["basis_cubic"] = interp_basis(PchipInterpolator(x, v2)(xx))
    for span in (4, 7):
        take = loc[:, :span]
        d = x[take] - xx[:, None]
        r = d / np.maximum(abs(d).max(axis=1)[:, None], 1.0e-8)
        mat = np.stack([np.ones_like(r), r, r * r], axis=2)
        weight = np.exp(-(r**2)) * vega[take] / np.maximum(tick, spread[take])
        wt = mat.transpose(0, 2, 1) * weight[:, None, :]
        beta = np.linalg.solve(
            wt @ mat + 1.0e-8 * np.eye(3), wt @ (v2[take] - linear[:, None])[:, :, None]
        )[:, 0, 0]
        data[f"basis_quad{span}"] = interp_basis(linear + beta)
        data[f"local_width{span}"] = np.median(spread[take], axis=1) / half
        data[f"local_parity{span}"] = np.median(parity[take] - f, axis=1) * df / half
    # Interpolate each right separately without using any hidden observation.
    same = np.where(q[:, None] > 0, a.Cmid.to_numpy(), a.Pmid.to_numpy())
    h = np.arange(len(k))
    for name, i, j in [("inner", left, right), ("outer", li, ri)]:
        mix = (k - ks[i]) / (ks[j] - ks[i])
        data["same_" + name] = ((1 - mix) * same[h, i] + mix * same[h, j] - p) / half
    # Infer the midpoint grid from posted sides. This permits historical tick changes.
    raw_sides = np.r_[a.bid.to_numpy(), a.ask.to_numpy()]
    visible_step = 0.005
    for step in (0.025, 0.0125, 0.005, 0.0025, 0.0005):
        if np.mean(abs(raw_sides / (2 * step) - np.rint(raw_sides / (2 * step))) < 0.0001) >= 0.97:
            visible_step = step
            break
    grid = np.full(len(k), visible_step)
    if not is_vix:
        large = raw_sides[raw_sides > 3.05]
        if len(large) >= 8 and np.mean(abs(large * 10 - np.rint(large * 10)) < 0.0001) > 0.97:
            grid = np.where(p > 3.10, 0.05, grid)
    data["quantum"] = grid
    data["ticks_half"] = half / grid
    data["grid_resid"] = (np.rint(p / grid) * grid - p) / half
    for name in ("basis_iv", "quad7", "poly11", "iv2", "floor", "chord"):
        guess = p + data[name] * half
        data["grid_" + name] = (np.rint(guess / grid) * grid - p) / half
    return pd.DataFrame(data).replace([np.inf, -np.inf], np.nan)


def quantize(m, values):
    """Closest midpoint grid inferred from displayed sides of the visible smile."""
    step = m.x.quantum.to_numpy()
    return np.maximum(0.0, np.rint(values / step) * step)


def merged(m, values, correction):
    s = m.obs
    k = np.r_[s.k, m.request.k]
    index = np.argsort(k)
    mids = np.r_[s.mid, values][index]
    floor = 0.005 if s.kind == "V" else 0.025
    wd = np.r_[np.maximum(floor, s.half), m.x.norm.to_numpy() * correction][index]
    return replace(s, k=k[index], bid=mids - wd, ask=mids + wd)


def weight(m):
    return V_WEIGHT if m.obs.kind == "V" else Y_WEIGHT
