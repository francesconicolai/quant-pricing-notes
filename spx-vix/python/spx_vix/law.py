"""Three-marginal, finite-state pricing under a conditional 30-day log contract.

X and Y denote SPX divided by today's forwards. V denotes VIX in points.
The calibration softens quotes only. Probability and martingale conditions
are constraints. No unique joint distribution is implied by these inputs.
"""

from dataclasses import dataclass

import clarabel
import numpy as np
import pandas as pd
from scipy import sparse as sp

from .black import implied
from .market import Window
from .smile import project

TAU = 30 / 365


def nodes(s, n):
    # Adaptive strike grid: refine the largest interpolation gap measured
    # in local half spreads on a separately projected convex smile.
    scale = np.maximum(s.half, 0.005 if s.kind == "V" else 0.025)
    marks = project(s.k, s.mid, scale, s.f, s.df)
    calls = marks + s.df * np.maximum(s.f - s.k, 0)
    idx = [0, len(s.k) - 1, int(np.argmin(abs(s.k - s.f)))]
    for _ in range(min(len(s.k), n) - 3):
        idx.sort()
        err = (np.interp(s.k, s.k[idx], calls[idx]) - calls) / scale
        err[idx] = -np.inf
        idx.append(int(np.argmax(err)))
    if s.kind == "V":
        return np.unique(np.r_[max(0.2, s.k.min() * 0.65), s.k[idx], max(150.0, s.k.max() * 1.3)])
    k = s.k[idx] / s.f
    tail = (
        [max(0.09, min(0.5, k.min() * 0.85)), max(1.3, k.max() * 1.1)]
        if s.kind == "X"
        else [0.02, 0.13, 0.35, 1.6, 3.0]
    )
    return np.unique(np.r_[k, tail, 1.0])


def payoff(s, grid):
    level = grid if s.kind == "V" else grid * s.f
    sign = np.where(s.k >= s.f, 1.0, -1.0)
    return s.df * np.maximum(sign[:, None] * (level - s.k[:, None]), 0.0)


def geometry(grids, log_y=None):
    nx, nv, ny = map(len, grids)
    i, j, k = np.indices((nx, nv, ny)).reshape(3, -1)
    x, v, y = (g[idx] for g, idx in zip(grids, (i, j, k)))
    n = len(x)

    def scatter(row, vec, size):
        return sp.csr_matrix((vec, (row, np.arange(n))), shape=(size, n))

    marg = sp.vstack(
        [scatter(row, np.ones(n), size) for row, size in zip((i, j, k), (nx, nv, ny))],
        format="csr",
    )
    # E[R-1|X,V] = 0 and E[2(R-1-log R)|X,V] = tau*(V/100)^2.
    r = y / x
    log_r = np.log(r) if log_y is None else log_y[k] - np.log(x)
    pair = i * nv + j
    constraints = sp.vstack(
        [
            scatter(pair, (r - 1) * 10, nx * nv),
            scatter(pair, (2 * (r - 1 - log_r) - TAU * (v / 100) ** 2) * 100, nx * nv),
        ],
        format="csr",
    )
    return marg, constraints


def prior(w, g, rho):
    """Reference shape for quadratic smoothing. It is not a fitted physical law."""
    x, v, y = g

    def tsize(s):
        j = np.argmin(abs(s.k - s.f))
        return float(
            implied(s.f, s.k[j], s.t, s.mid[j], 1 if s.k[j] >= s.f else -1, s.df) * np.sqrt(s.t)
        )

    sx, sv = tsize(w.x), tsize(w.v)
    u = (np.log(x) + sx * sx / 2) / sx
    z = (np.log(v / w.v.f) + sv * sv / 2) / sv
    # Fat-tailed reference over the SPX-VIX pair, lognormal scale for Y/X.
    m = (u[:, None] ** 2 - 2 * rho * u[:, None] * z + z**2) / (1 - rho**2)
    pair = (1 + m / 6) ** (-4) * np.gradient(np.log(x))[:, None] * np.gradient(np.log(v))[None, :]
    pair /= pair.sum()
    step = np.sqrt(TAU) * v[None, :, None] / 100
    d = (np.log(y[None, None, :] / x[:, None, None]) + step**2 / 2) / step
    cond = (1 + d * d / 6) ** (-3.5) * np.gradient(np.log(y))
    cond /= cond.sum(axis=2, keepdims=True)
    prob = (pair[:, :, None] * cond).ravel()
    return 0.995 * prob + 0.005 / len(prob)


@dataclass
class Law:
    w: Window
    grids: tuple
    p: np.ndarray
    status: str
    rho: float

    @property
    def marginals(self):
        return (
            self.p.sum(axis=(1, 2)),
            self.p.sum(axis=(0, 2)),
            self.p.sum(axis=(0, 1)),
        )

    def audit(self):
        x, v, y = self.grids
        mass = self.p.sum(axis=2)
        r = y[None, None, :] / x[:, None, None]
        a = np.sum(self.p * (r - 1), axis=2)
        b = np.sum(
            self.p * (2 * (r - 1 - np.log(r)) - TAU * (v[None, :, None] / 100) ** 2),
            axis=2,
        )
        active = mass > 1e-6
        mx, mv, my = self.marginals
        return dict(
            total=float(self.p.sum()),
            minimum=float(self.p.min()),
            mean_x=float(mx @ x),
            mean_v=float(mv @ v),
            mean_y=float(my @ y),
            martingale_l1=float(abs(a).sum()),
            log_l1=float(abs(b).sum()),
            max_mart_active=float(np.max(abs(a[active]) / mass[active])),
            max_log_active=float(np.max(abs(b[active]) / mass[active])),
            variance_gap=float(mv @ ((v / 100) ** 2) + 2 * (my @ np.log(y) - mx @ np.log(x)) / TAU),
        )

    def quotes(self):
        frames = []
        for s, g, m in zip(self.w.legs, self.grids, self.marginals):
            val = payoff(s, g) @ m
            outside = np.maximum(abs(val - s.mid) - s.half, 0.0)
            frames.append(
                pd.DataFrame(
                    dict(
                        slice=s.kind,
                        strike=s.k,
                        bid=s.bid,
                        ask=s.ask,
                        mid=s.mid,
                        price=val,
                        error=val - s.mid,
                        outside=outside,
                        inside=outside < 1.0e-6,
                    )
                )
            )
        return pd.concat(frames, ignore_index=True)

    def pv(self, fn, at_end=False):
        """fn(SPX_T, VIX_T, SPX_U) in cash. U=T+30 days. Pay at T or U."""
        x, v, y = self.grids
        amounts = fn(
            x[:, None, None] * self.w.x.f,
            v[None, :, None],
            y[None, None, :] * self.w.y.f,
        )
        return float((self.w.y.df if at_end else self.w.x.df) * np.sum(self.p * amounts))

    def conditional(self, edges=(-1, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, np.inf), strike=30.0):
        x, v, _ = self.grids
        ret = x * self.w.x.f / self.w.spot - 1
        rows = []
        for lo, hi in zip(edges, edges[1:]):
            mass = self.p[(ret >= lo) & (ret < hi)].sum(axis=(0, 2))
            total = mass.sum()
            rows.append(
                dict(
                    lower=lo,
                    upper=hi,
                    prob=total,
                    mean_v=mass @ v / total if total > 1e-7 else None,
                    tail=mass[v >= strike].sum() / total if total > 1e-7 else None,
                )
            )
        return pd.DataFrame(rows)

    def envelope(self, fn, at_end=False):
        """Min and max PV on this support with calibrated marginals held fixed."""
        x, v, y = self.grids
        amount = fn(
            x[:, None, None] * self.w.x.f,
            v[None, :, None],
            y[None, None, :] * self.w.y.f,
        )
        c = np.broadcast_to(amount, self.p.shape).ravel()
        m, a = geometry(self.grids)
        eq = sp.vstack([m, a], format="csc")
        rhs = np.r_[np.concatenate(self.marginals), np.zeros(a.shape[0])]
        df = self.w.y.df if at_end else self.w.x.df

        def bound(sign):
            n = len(c)
            settings = clarabel.DefaultSettings()
            settings.verbose = False
            settings.max_threads = 2
            settings.tol_feas = 1e-9
            settings.tol_gap_abs = 1e-8
            # Small bands absorb solver precision in the original marginals.
            band = 2e-9
            nm = m.shape[0]
            mat = sp.bmat(
                [
                    [a, None],
                    [m, -sp.eye(nm)],
                    [-sp.eye(n), None],
                    [None, sp.eye(nm)],
                    [None, -sp.eye(nm)],
                ],
                format="csc",
            )
            marg = rhs[:nm]
            b = np.r_[np.zeros(a.shape[0] + nm + n), marg + band, band - marg]
            sol = clarabel.DefaultSolver(
                sp.csc_matrix((n + nm, n + nm)),
                np.r_[sign * c, np.zeros(nm)],
                mat,
                b,
                [
                    clarabel.ZeroConeT(a.shape[0] + nm),
                    clarabel.NonnegativeConeT(n + 2 * nm),
                ],
                settings,
            ).solve()

            def acceptable(z):
                return (
                    np.isfinite(z).all()
                    and z.min() >= -1e-8
                    and np.max(abs(eq @ z - rhs)) <= 1e-6
                    and np.sum(np.maximum(-z, 0.0)) < 1e-6
                )

            z = np.asarray(sol.x[:n])
            if str(sol.status) in ("Solved", "AlmostSolved") and acceptable(z):
                return float((c @ z) * df)
            # Degenerate payoffs and near-empty tail states can stall the conic
            # solver. Resolve the sparse LP with a different numerical method.
            from scipy.optimize import linprog

            lp = linprog(
                sign * c,
                A_eq=a,
                b_eq=np.zeros(a.shape[0]),
                A_ub=sp.vstack([m, -m], format="csc"),
                b_ub=np.r_[marg + band, band - marg],
                bounds=(0, None),
                method="highs-ipm",
                options={
                    "primal_feasibility_tolerance": 1.0e-9,
                    "dual_feasibility_tolerance": 1.0e-9,
                },
            )
            if not lp.success or not acceptable(lp.x):
                raise RuntimeError(f"Extremal pricing failed: {sol.status}, {lp.message}")
            return float((c @ lp.x) * df)

        return bound(1), bound(-1)


def fit(w, sizes=(41, 25, 49), rho=-0.72, regularization=0.002, terminal=None):
    if not (-0.99 < rho < 0.99 and regularization > 0):
        raise ValueError("Invalid prior settings")
    if abs(w.y.t - w.x.t - TAU) > 1e-8 or abs(w.v.t - w.x.t) > 1e-8:
        raise ValueError("Expiries do not define a 30-day window")
    g = tuple(nodes(s, n) for s, n in zip(w.legs, sizes))
    log_y = None
    if terminal is not None:
        fine, splits = terminal
        g = (g[0], g[1], splits @ fine)
        log_y = splits @ np.log(fine)
    x, v, y = g
    m, a = geometry(g, log_y)
    nmar, n = m.shape
    ref = prior(w, g, rho)
    # Variables: atom masses, marginal masses, scaled quote residuals, band violations.
    matrices = [payoff(s, z) for s, z in zip(w.legs, g)]
    if terminal is not None:
        matrices[2] = payoff(w.y, fine) @ splits.T
    mass_scale = 100.0 if terminal is not None else 1.0
    pay = sp.block_diag(matrices, format="csr") / mass_scale
    mid = np.concatenate([s.mid for s in w.legs])
    width = np.concatenate([s.half for s in w.legs])
    scale = np.concatenate([np.maximum(s.half, 0.005 if s.kind == "V" else 0.025) for s in w.legs])
    weight = np.concatenate([np.full(len(s.k), 1 / len(s.k)) for s in w.legs])
    nq = len(mid)
    fw = np.zeros((3, nmar))
    fw[0, : len(x)] = 1.0
    fw[1, : len(x)] = (x - 1) * 10.0
    fw[2, len(x) : len(x) + len(v)] = v / w.v.f - 1.0
    ident = sp.eye(nq)
    eq = sp.bmat(
        [
            [a, None, None, None],
            [m, -sp.eye(nmar), None, None],
            [None, sp.csr_matrix(fw), None, None],
            [None, pay, -sp.diags(scale), sp.csr_matrix((nq, nq))],
        ],
        format="csc",
    )
    rhs = np.r_[np.zeros(a.shape[0] + nmar), mass_scale, 0.0, 0.0, mid]
    ineq = sp.bmat(
        [
            [-sp.eye(n), sp.csr_matrix((n, nmar)), None, None],
            [None, None, ident, -ident],
            [None, None, -ident, -ident],
        ],
        format="csc",
    )
    obj = np.r_[regularization / (ref * mass_scale**2), np.zeros(nmar), weight, 24 * weight]
    constraints = sp.vstack([eq, ineq], format="csc")
    b = np.r_[rhs, np.zeros(n), width / scale, width / scale]
    settings = clarabel.DefaultSettings()
    settings.max_threads = 2
    settings.verbose = False
    settings.tol_feas = 1e-10
    settings.tol_gap_abs = 1e-9
    settings.tol_gap_rel = 1e-9
    solver = clarabel.DefaultSolver(
        sp.diags(obj, format="csc"),
        np.zeros(len(obj)),
        constraints,
        b,
        [clarabel.ZeroConeT(eq.shape[0]), clarabel.NonnegativeConeT(ineq.shape[0])],
        settings,
    )
    sol = solver.solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(f"Joint calibration failed: {sol.status}")
    p = np.array(sol.x[:n]).reshape(tuple(map(len, g)))
    p = np.maximum(0, p)
    if terminal is not None:
        p = p @ splits
        g = (x, v, fine)
    law = Law(w, g, p / p.sum(), str(sol.status), rho)
    errors = law.audit()
    if (
        not np.isfinite(list(errors.values())).all()
        or max(
            abs(errors["mean_x"] - 1),
            abs(errors["mean_y"] - 1),
            errors["martingale_l1"],
            errors["log_l1"],
        )
        > 1e-6
        or abs(errors["mean_v"] - w.v.f) > 1.0e-4
    ):
        raise ArithmeticError(f"Joint residuals too large {errors}")
    return law
