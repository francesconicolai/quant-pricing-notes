"""Partition by strike rank. Estimate curvature for wider holes."""

import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline

from .black import price
from .quotes import sample

MIX = (0.45, 0.55)


def neighbors(m):
    """Add smile-wide liquidity and parity diagnostics on visible strikes only."""
    z = m.x.copy()
    g = m.visible
    weights = g.vega.clip(lower=0)
    widths = g.width
    df = g.df.iloc[0]
    err = (g.par - m.obs.f) * df
    ok = (g.Pbid > 0) & (g.Cbid > 0) & (g.Pwidth >= 0) & (g.Cwidth >= 0)
    z["num_visible"] = len(g)
    z["geom_spread"] = np.median(widths) / z.norm
    z["near_atm_width"] = np.average(widths, weights=weights.clip(lower=1.0e-8)) / z.norm
    z["same_side_turnover"] = np.log1p(g.volume.fillna(0).sum())
    z["missing_fraction"] = 1 - ok.mean()
    z["quote_width"] = np.quantile(widths, 0.75)
    z["curve_mad"] = abs(err[ok]).median() / z.norm
    z["wide_asymmetry"] = np.median(g.Pwidth / g.Cwidth.clip(lower=0.01))
    z["tick_disagreement"] = abs(np.interp(m.request.k, g.k, err)) / z.norm
    return z


def mask(q, fold, run=3):
    """Partition by listed strike rank alone, before seeing sides or turnover."""
    if fold not in range(5) or run not in (1, 3, 5):
        raise ValueError("Five folds and blocks of one, three or five strikes")
    z = q.sort_values("k")
    if (
        z.empty
        or z.k.duplicated().any()
        or z.date.nunique() != 1
        or z.exdate.nunique() != 1
        or z.ticker.nunique() != 1
    ):
        raise ValueError("Use one paired smile")
    pos = (np.arange(len(z)) + z.date.iat[0].dayofyear) // run
    test = pos % 5 == fold
    if not test.any():
        raise ValueError("No bracketed hidden strikes")
    strikes = z.k.to_numpy()[test]
    empty = sample(z.loc[~test], targets=())
    inner = strikes[(strikes > empty.obs.k[0]) & (strikes < empty.obs.k[-1])]
    if not len(inner):
        raise ValueError("No bracketed hidden strikes")
    excluded = np.setdiff1d(strikes, inner)
    return inner, excluded


def features(m):
    z = neighbors(m)
    g = m.visible
    k = m.request.k
    f = m.obs.f
    x = np.log(k / f)
    knots = g.x.to_numpy()
    iv = g.iv.to_numpy()
    s = np.where(k >= f, 1, -1)
    right = np.searchsorted(knots, x)
    left = right - 1
    h = knots[right] - knots[left]
    outer_left = np.maximum(0, left - 1)
    r = np.minimum(len(g) - 1, right + 1)
    # Extrapolating a noisy local curvature over a wide hole can be costly.
    # The learner sees three smooth estimates plus their disagreement.
    for name, a in (
        ("natural", CubicSpline(knots, iv, bc_type="natural")(x)),
        ("akima", Akima1DInterpolator(knots, iv, method="makima")(x)),
        ("variance", np.sqrt(np.interp(x, knots, iv * iv))),
    ):
        px = price(f, k, m.obs.t, np.maximum(1.0e-5, a), s, m.obs.df)
        z[name] = (px - z.linear) / z.norm
    z["ratioL"] = h / np.maximum(1.0e-8, knots[left] - knots[outer_left])
    z["ratioR"] = h / np.maximum(1.0e-8, knots[r] - knots[right])
    z["center"] = 4 * z.frac * (1 - z.frac)
    c = z[["natural", "akima", "cubic", "quad4", "poly7"]].clip(-60, 60)
    z["shape"] = c.median(axis=1)
    z["disagreement"] = c.sub(z["shape"], axis=0).abs().median(axis=1)
    z["adjacent"] = np.maximum(0, z.gap * z.gap * z.vega)
    z["tick_shape"] = (
        np.rint((z.linear + z["shape"] * z.norm) / z.quantum) * z.quantum - z.linear
    ) / z.norm
    z["scale"] = 1 + np.minimum(5, 0.3 * z.disagreement + 0.07 * z["shape"].abs())
    return z.replace([np.inf, -np.inf], np.nan)
