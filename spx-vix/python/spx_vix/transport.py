"""Couple two fine price distributions through an unobserved SPX settlement.

A shape-restricted reconstruction gives the VIX and late-SPX marginals.
The transport step keeps those marginals, infers early SPX using the two
bracketing smiles and enforces both conditional identities in every state.
"""

from dataclasses import dataclass, replace

import clarabel
import numpy as np
from scipy import sparse as sp

from .law import TAU, Law, fit, geometry, nodes, payoff, prior
from .smile import terminal_groups


@dataclass
class Distribution:
    grid: np.ndarray
    prob: np.ndarray
    prices: np.ndarray


def options():
    s = clarabel.DefaultSettings()
    s.verbose = False
    s.max_threads = 1
    s.tol_feas = 2.0e-10
    s.tol_gap_abs = 1.0e-9
    s.tol_gap_rel = 1.0e-9
    s.max_iter = 120
    return s


def distribution(s, lo=None, hi=None):
    """Weighted projection onto probability masses at listed and two outer strikes.

    Impose both finite tails explicitly. In the absence of a binding tail,
    this has the same optimum as the ordinary convex repair.
    """
    if s.kind not in ("Y", "V") or s.f <= 0 or s.df <= 0:
        raise ValueError("Bad slice")
    size = s.f if s.kind == "Y" else 1.0
    f = s.f / size
    k = s.k / size
    if len(k) < 3 or not np.all(np.diff(k) > 0) or not k[0] < f < k[-1]:
        raise ValueError("Need strikes on both sides")
    low = k[0] * (0.6 if s.kind == "V" else 0.62) if lo is None else lo
    high = (
        max(
            (1.55 if s.kind == "V" else 1.22) * k[-1],
            f * (2.4 if s.kind == "V" else 1.4),
        )
        if hi is None
        else hi
    )
    grid = np.r_[low, k, high]
    n = len(k)
    if not 0 < low < k[0] or not k[-1] < high:
        raise ValueError("Bad endpoints")
    call = np.r_[f - low, s.mid / (s.df * size) + np.maximum(f - k, 0.0), 0.0]
    slopes = np.diff(call) / np.diff(grid)
    mass = np.diff(np.r_[-1.0, slopes, 0.0])
    # The negative discrete Laplacian of undiscounted calls is minus mass.
    if mass.min() < -1.0e-12:
        width = np.maximum(s.half, 1.0e-6) / (s.df * size)
        diff = sp.diags(
            [-np.ones(n + 1), np.ones(n + 1)],
            [0, 1],
            shape=(n + 1, n + 2),
            format="csc",
        )
        a = (diff.T @ sp.diags(1.0 / np.diff(grid)) @ diff)[:, 1:-1] @ sp.diags(width)
        # Equalize the norm of constraints on narrow interior ticks and remote tails.
        # A second, independent active-set method covers degenerate plateaus.
        row_scale = 1.0 / np.maximum(np.sqrt(a.multiply(a).sum(axis=1).A1), 1.0e-12)
        normal = (sp.diags(row_scale) @ a).tocsc()
        rhs = mass * row_scale
        sol = clarabel.DefaultSolver(
            sp.eye(n, format="csc"),
            np.zeros(n),
            normal,
            rhs,
            [clarabel.NonnegativeConeT(n + 2)],
            options(),
        ).solve()
        adj = np.asarray(sol.x)
        if (
            str(sol.status) not in ("Solved", "AlmostSolved")
            or not np.isfinite(adj).all()
            or (a @ adj - mass).max() > 1.0e-8
        ):
            from scipy.optimize import LinearConstraint, minimize

            result = minimize(
                lambda u: 0.5 * (u @ u),
                np.zeros(n),
                jac=lambda u: u,
                constraints=LinearConstraint(normal.toarray(), -np.inf, rhs),
                method="SLSQP",
                options=dict(ftol=1.0e-11, maxiter=500),
            )
            if (
                not result.success
                or not np.isfinite(result.x).all()
                or (a @ result.x - mass).max() > 1.0e-8
            ):
                raise RuntimeError(f"Finite tail repair failed: {sol.status}, {result.message}")
            adj = result.x
        mass -= a @ adj
    if mass.min() < -2.0e-8:
        raise ArithmeticError("Negative repaired density")
    # Drop numerical dust, restore the mass and first moment exactly.
    use = mass > 2.0e-9
    grid, mass = grid[use], mass[use]
    if not len(mass) >= 2 or not grid[0] < f < grid[-1]:
        raise ArithmeticError("Degenerate distribution")
    mass /= mass.sum()
    gap = f - mass @ grid
    j = 0 if gap < 0 else -1
    extra = gap / (grid[j] - f)
    mass[j] += extra
    mass /= mass.sum()
    return Distribution(grid, mass, payoff(s, grid) @ mass)


def buckets(y, bins):
    """Conditional distribution on fine Y points within each non-empty band."""
    rank = y.prob.cumsum() - y.prob * 0.5
    edges = np.unique(
        np.r_[0.001, 0.005, 0.02, np.linspace(0.04, 0.96, bins - 5), 0.98, 0.995, 0.999]
    )
    key = np.digitize(rank, edges)
    key[0] = -1
    key[-1] = len(edges) + 1
    mat = (np.unique(key)[:, None] == key) * y.prob
    mass = mat.sum(axis=1)
    return mass, mat / mass[:, None]


def audit(law):
    z = law.audit()
    if (
        not np.isfinite(list(z.values())).all()
        or max(
            abs(z["total"] - 1),
            abs(z["mean_x"] - 1),
            abs(z["mean_y"] - 1),
            z["martingale_l1"],
            z["log_l1"],
            abs(z["variance_gap"]),
        )
        > 1.0e-6
        or abs(z["mean_v"] - law.w.v.f) > 1.0e-5
        or z["minimum"] < 0
    ):
        raise ArithmeticError(f"Failed joint identities {z}")
    return z


def couple(w, v, y, bins=23, nx=33, rho=-0.72, reg=0.002):
    """Exact V and Y marginals. Fit the synthetic early SPX at market scales."""
    if abs(w.x.t - w.v.t) > 1.0e-8 or abs(w.y.t - w.x.t - TAU) > 1.0e-8:
        raise ValueError("Wrong maturities")
    if not -0.99 < rho < 0.99 or reg <= 0:
        raise ValueError("Invalid prior")
    py, cond = buckets(y, bins)
    x = nodes(w.x, nx)
    # No x outside the convex hull of conditional terminal means can carry probability.
    yc = cond @ y.grid
    x = x[(x > yc[0]) & (x < yc[-1])]
    if len(x) < 5:
        raise ArithmeticError("Insufficient early SPX support")
    g = (x, v.grid, yc)
    nx, nv, ny = map(len, g)
    p0 = prior(w, g, rho)
    m, a = geometry(g, cond @ np.log(y.grid))
    n = len(p0)
    # Remove a redundant equality. All Y masses and every V mass but the largest are fixed.
    take = np.arange(nx, nx + nv + ny)
    keep = np.arange(nv + ny) != np.argmax(v.prob)
    marg = m[take[keep]]
    rhs = np.r_[v.prob, py][keep]
    scale = 100.0
    nq = len(w.x.k)
    width = np.maximum(w.x.half, 0.025)
    pay = sp.csc_matrix(payoff(w.x, x) / scale)
    mat = sp.bmat(
        [
            [a, None, None],
            [marg, None, None],
            [m[:nx], -sp.eye(nx), None],
            [None, pay, -sp.diags(width)],
        ],
        format="csc",
    )
    bounds = np.r_[np.zeros(a.shape[0]), scale * rhs, np.zeros(nx), w.x.mid]
    aa = sp.vstack([mat, sp.hstack([-sp.eye(n), sp.csr_matrix((n, nx + nq))])], format="csc")
    cost = np.r_[reg / (scale**2 * p0), np.zeros(nx), np.full(nq, 1.0 / nq)]
    sol = clarabel.DefaultSolver(
        sp.diags(cost, format="csc"),
        np.zeros(len(cost)),
        aa,
        np.r_[bounds, np.zeros(n)],
        [clarabel.ZeroConeT(len(bounds)), clarabel.NonnegativeConeT(n)],
        options(),
    ).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError("Transport failed: " + str(sol.status))
    atoms = np.maximum(np.array(sol.x[:n]).reshape((nx, nv, ny)), 0.0)
    p = (atoms / atoms.sum()) @ cond
    law = Law(w, (x, v.grid, y.grid), p, str(sol.status), rho)
    audit(law)
    if (
        max(
            np.abs(law.marginals[1] - v.prob).sum(),
            np.abs(law.marginals[2] - y.prob).sum(),
        )
        > 2.0e-7
    ):
        raise ArithmeticError("Marginal drift")
    return law


def calibrate(w, v, y, rho=-0.72):
    """Expand the state space on failure, then allow prices to move if required."""
    for bins, nx in [(23, 33), (39, 45)]:
        try:
            model = couple(w, v, y, bins, nx, rho)
            return model, f"fixed{bins}"
        except (ArithmeticError, RuntimeError):
            pass

    # Infeasible empirical marginals can arise from a variance inconsistency.
    # Never use the standalone prices when the common-law optimization fails.
    def target(s, z):
        return replace(s, bid=z.prices, ask=z.prices)

    calib = replace(w, v=target(w.v, v), y=target(w.y, y))
    for bins in (28, 43):
        try:
            model = fit(
                calib,
                (41, len(w.v.k), 49),
                rho=rho,
                regularization=0.0006,
                terminal=terminal_groups(calib.y, bins),
            )
            model.w = w
            audit(model)
            return model, f"soft{bins}"
        except (ArithmeticError, RuntimeError):
            if bins == 43:
                raise
