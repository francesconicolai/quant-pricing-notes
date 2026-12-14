"""Structured interior-point method for the fixed-marginal monthly problem.

Use the very same probability objective as transport.couple. Eliminate the
two conditional identities analytically inside each (X,V) block, leaving
only the marginal multipliers and a small vector for the early SPX fit.
"""

from dataclasses import dataclass

import numpy as np

from .law import TAU, Law, nodes, payoff, prior
from .transport import audit, buckets


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


@dataclass
class KKT:
    """Row and column incidence operators for the surviving (x,v) pairs."""

    i: np.ndarray
    j: np.ndarray
    n: int
    m: int
    k: int
    keep: np.ndarray

    def sum(self, a):
        # First m rows are V, then k rows Y and finally n rows X.
        t = a.sum(axis=1)
        return np.r_[
            np.bincount(self.j, t, self.m),
            a.sum(axis=0),
            np.bincount(self.i, t, self.n),
        ][self.keep]

    def lift(self, d):
        q = np.zeros(len(self.keep))
        q[self.keep] = d
        return (q[self.j] + q[self.m + self.k + self.i])[:, None] + q[self.m : self.m + self.k]

    def gram(self, d, a, b):
        # P = diag(d) - a a' - b b' on each surviving block.
        m, k, n = self.m, self.k, self.n
        mat = np.zeros((m + k + n, m + k + n))
        yy = mat[m : m + k, m : m + k]
        yy[:] = np.diag(d.sum(axis=0)) - a.T @ a - b.T @ b
        t = d - a * a.sum(axis=1)[:, None] - b * b.sum(axis=1)[:, None]
        # Fill the V-X, V-Y, X-Y blocks and the diagonal.
        vx = mat[:m, m + k :]
        vx[self.j, self.i] = t.sum(axis=1)
        mat[m + k :, :m] = vx.T
        mat[np.arange(m), np.arange(m)] = vx.sum(axis=1)
        mat[m + k + np.arange(n), m + k + np.arange(n)] = vx.sum(axis=0)
        target = np.zeros((n, m, k))
        target[self.i, self.j] = t
        mat[:m, m : m + k] = target.sum(axis=0)
        mat[m + k :, m : m + k] = target.sum(axis=1)
        mat[m : m + k, :m] = mat[:m, m : m + k].T
        mat[m : m + k, m + k :] = mat[m + k :, m : m + k].T
        return mat[self.keep][:, self.keep]


def newton(op, first, second, d, Q, p):
    # Weighted Gram-Schmidt, with a second pass for unequal barrier scales.
    a = d * first
    alpha = dot(a, first)
    v = second - first * (dot(a, second) / alpha)[:, None]
    v -= first * (dot(a, v) / alpha)[:, None]
    a /= np.sqrt(alpha)[:, None]
    b = d * v
    beta = dot(b, v)
    b /= np.sqrt(beta)[:, None]
    c1 = dot(first, p) / np.sqrt(alpha)
    c2 = dot(v, p) / np.sqrt(beta)
    repair = -a * c1[:, None] - b * c2[:, None]

    def project(y):
        return d * y - a * dot(a, y)[:, None] - b * dot(b, y)[:, None]

    S = op.gram(d, a, b)
    n = op.n
    J = np.zeros((len(S) + n, len(S) + n))
    J[:-n, :-n] = S
    J[-n:, -n:] = -Q
    J[-2 * n : -n, -n:] = J[-n:, -2 * n : -n] = np.eye(n)
    scale = np.ones(len(J))
    for _ in range(3):
        t = 1 / np.sqrt(np.max(abs(J), axis=0))
        J *= t[:, None] * t
        scale *= t

    def solve(q, g, goal):
        chart = np.r_[op.sum(p + repair + project(q)) - goal, g]
        update = scale * np.linalg.solve(J, scale * chart)
        lam, dx = update[:-n], update[-n:]
        q = q - op.lift(lam)
        local = a * (c1 + dot(a, q))[:, None] + b * (c2 + dot(b, q))[:, None]
        dp = d * q - local
        return dp, lam, dx, local / d

    return solve


def fraction(v, step):
    return 1 / max(1, -(step / v).min())


def optimize(op, first, second, H, B, t, rhs, x0):
    """Minimize (p'Hp + ||Bu-t||²)/2 for p≥0 and u the early marginal.

    For a step, D = diag(1 / (H + z/p)). With C the two local
    constraints at every surviving (X,V), use P = D - DC'(CDC')^-1 CD.
    For G the three marginal sums and E embedding the last n entries,
    the remaining symmetric Newton matrix is [[GPG', E], [E', -B'B]].
    Solve an affine predictor and a centered corrector with the same
    elimination. Compute both steps as increments to avoid cancellation.
    """
    Q = B.T @ B
    n = op.n
    u = x0.copy()
    p = 1.0 / H
    p /= p.sum()
    p = 0.9 * p + 0.1 / p.size
    z = 50.0 / (p * p.size)
    lam = np.zeros(len(op.keep) - 1)
    local1 = dot(first, first)
    y = second - first * (dot(first, second) / local1)[:, None]
    local2 = dot(y, y)

    def normal(r):
        return first * (dot(first, r) / local1)[:, None] + y * (dot(y, r) / local2)[:, None]

    for iteration in range(105):
        gap = dot(p, z).sum()
        err = B @ u - t
        obj = 0.5 * (dot(H * p, p).sum() + err @ err)
        g = B.T @ err
        goal = np.r_[rhs, u]
        dual = H * p - z + op.lift(lam)
        # Remove components in the span of the conditional constraints.
        dual -= normal(dual)
        ep = max(
            np.linalg.norm(op.sum(p) - goal, 1),
            np.linalg.norm(dot(first, p), 1),
            np.linalg.norm(dot(second, p), 1),
        )
        if gap < 1.0e-10 * (1 + obj) and ep < 1.0e-10:
            # Fenchel inequality with the fitted residual as the dual vector
            # for the quote loss. This fixes the X multipliers to B'err.
            # Minimize each remaining scalar quadratic over p >= 0.
            # Compare the resulting lower bound with the primal objective.
            ll = lam.copy()
            ll[-n:] = g
            r = op.lift(ll)
            f = r - z + H * p
            reduced = r - normal(f)
            dualval = (
                -0.5 * (err @ err)
                - err @ t
                - lam[:-n] @ rhs
                - 0.5 * dot(np.minimum(0, reduced) ** 2, 1 / H).sum()
            )
            if abs(dualval - obj) < 1.0e-8 * (1 + obj):
                return p, dict(
                    objective=float(obj),
                    dual=float(dualval),
                    complementarity=float(gap),
                    steps=iteration,
                    primal_error=float(ep),
                    active_pairs=len(p),
                )
        d = p / (z + p * H)
        delta = newton(op, first, second, d, Q, p)

        def step(r):
            a = -dual - z + r / p
            dp, dl, dx, local = delta(a, g - lam[-n:], goal)
            dz = H * dp + dual + op.lift(dl) + local
            return dp, dz, dx, dl

        pa, za, _, _ = step(0.0)
        pa_len = fraction(p, pa)
        za_len = fraction(z, za)
        sigma = min(1.0, (dot(p + pa_len * pa, z + za_len * za).sum() / gap) ** 3)
        dp, dz, dx, dl = step(sigma * gap / p.size - pa * za)
        alpha = min(1.0, 0.995 / max(1.0e-30, -(dp / p).min()))
        beta = min(1.0, 0.995 / max(1.0e-30, -(dz / z).min()))
        p += alpha * dp
        z += beta * dz
        u += alpha * dx
        lam += beta * dl
        if (
            not np.isfinite(p + z).all()
            or p.min() <= 0
            or z.min() <= 0
            or p.max() > 1.0e6
            or z.max() > 1.0e24
        ):
            raise ArithmeticError("Iterate overflow")
    raise ArithmeticError("Did not converge")


def calibrated(w, v, y, bins=23, nx=33, rho=-0.72, reg=0.002):
    """Calibrate on the same coarse support as the first monthly joint fit."""
    if abs(w.x.t - w.v.t) > 1.0e-8 or abs(w.y.t - w.x.t - TAU) > 1.0e-8:
        raise ValueError("Wrong maturities")
    if not -0.99 < rho < 0.99 or not reg > 0 or bins < 7 or nx < 5:
        raise ValueError("Invalid grid or prior")
    py, cond = buckets(y, bins)
    x = nodes(w.x, nx)
    yc = cond @ y.grid
    log_y = cond @ np.log(y.grid)
    x = x[(x > yc[0]) & (x < yc[-1])]
    if len(x) < 5:
        raise ArithmeticError("Insufficient support")
    g = (x, v.grid, yc)
    n, m, k = map(len, g)
    p0 = prior(w, g, rho).reshape(n, m, k)
    # The expected log at any feasible pair must lie inside the
    # convex hull of the terminal conditional means and log means.
    if np.any(np.diff(np.diff(log_y) / np.diff(yc)) > 1.0e-12):
        raise ArithmeticError("Invalid conditional log hull")
    floor = np.interp(x, yc[[0, -1]], log_y[[0, -1]])
    ceiling = np.interp(x, yc, log_y)
    target = np.log(x)[:, None] - 0.5 * TAU * (v.grid / 100) ** 2
    i, j = np.nonzero((floor[:, None] - 1.0e-13 <= target) & (target <= ceiling[:, None] + 1.0e-13))
    if len(np.unique(j)) != m:
        raise ArithmeticError("Infeasible implied variances")
    ratio = yc / x[i, None]
    first = 10 * (ratio - 1)
    second = 100 * (
        2 * (ratio - 1 - log_y + np.log(x[i, None])) - TAU * (v.grid[j, None] / 100) ** 2
    )
    keep = np.arange(m + k + n) != np.argmax(v.prob)
    op = KKT(i, j, n, m, k, keep)
    rhs = np.r_[v.prob, py][keep[:-n]]
    width = np.maximum(0.025, w.x.half) * np.sqrt(len(w.x.k))
    B = payoff(w.x, x) / width[:, None]
    t = w.x.mid / width
    x0 = p0.sum(axis=(1, 2))
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        p, stats = optimize(op, first, second, reg / p0[i, j], B, t, rhs, x0)
    atoms = np.zeros_like(p0)
    atoms[i, j] = p
    law = Law(w, (x, v.grid, y.grid), (atoms / atoms.sum()) @ cond, "Solved", rho)
    audit(law)
    if (
        max(
            np.abs(law.marginals[1] - v.prob).sum(),
            np.abs(law.marginals[2] - y.prob).sum(),
        )
        > 2.0e-7
    ):
        raise ArithmeticError("Marginal drift")
    # Re-evaluate at the emitted, normalized law, including the implied
    # early marginal. Independent convergence and martingale checks apply.
    pp = p / atoms.sum()
    err = B @ law.marginals[0] - t
    actual = 0.5 * (reg * np.sum(pp * pp / p0[i, j]) + err @ err)
    if not np.isfinite(actual) or abs(actual - stats["dual"]) > 2.0e-8 * (1 + actual):
        raise ArithmeticError("Unverified primal objective")
    stats.update(
        emitted_objective=float(actual),
        dual_difference=float(abs(actual - stats["dual"])),
    )
    return law, stats
