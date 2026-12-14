"""Static price constraints and terminal support."""

import clarabel
import numpy as np
from scipy import sparse


def project(k, mids, uncertainty, f, df):
    """Nearest convex undiscounted call curve including the zero-strike endpoint.

    Input/output are OTM premiums. Return the repaired values at every node.
    """
    k = np.asarray(k)
    if (
        len(k) < 2
        or np.any(np.diff(k) <= 0)
        or np.any(k <= 0)
        or not np.isfinite(mids).all()
        or np.any(np.asarray(uncertainty) <= 0)
    ):
        raise ValueError("Need positive, sorted, unique strikes, finite marks and positive scales")
    n = len(k)
    calls = np.asarray(mids) / df + np.maximum(f - k, 0)
    ds = np.diff(np.r_[0, k])
    d = sparse.diags((1 / ds, -1 / ds[1:]), (0, -1), shape=(n, n), format="csc")
    # Slopes = d @ calls + offset. -1 <= first <= ... <= last <= 0.
    offset = np.zeros(n)
    offset[0] = -f / ds[0]
    slopes = d @ calls + offset
    diff = sparse.diags((np.ones(n), -np.ones(n)), (0, -1), shape=(n + 1, n), format="csc")
    diff = -diff
    rhs = np.r_[1.0, np.zeros(n)] - diff @ slopes
    a = sparse.vstack([diff @ d, -sparse.eye(n)], format="csc")
    b = np.r_[rhs, np.asarray(mids) / df]
    if b.min() >= -1e-12:
        return np.asarray(mids).copy()
    scale = np.asarray(uncertainty) / df
    a = (a @ sparse.diags(scale)).tocsc()
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.tol_feas = 1e-10
    settings.tol_gap_abs = 1e-10
    sol = clarabel.DefaultSolver(
        sparse.eye(n, format="csc"),
        np.zeros(n),
        a,
        b,
        [clarabel.NonnegativeConeT(len(b))],
        settings,
    ).solve()
    if str(sol.status) not in ["Solved", "AlmostSolved"] or np.max(a @ sol.x - b) > 1e-7:
        raise RuntimeError(f"Convex price projection failed: {sol.status}")
    return np.maximum(0, np.asarray(mids) + np.asarray(sol.x) * uncertainty)


def terminal_groups(s, bins=24):
    """Conditional probability vectors on non-overlapping bands of terminal SPX."""
    marks = project(s.k, s.mid, np.maximum(0.025, s.half), s.f, s.df)
    k = s.k / s.f
    fine = np.r_[min(0.02, k.min() / 2), k, max(3.0, k.max() + 0.5)]
    calls = np.r_[1 - fine[0], marks / (s.df * s.f) + np.maximum(0, 1 - k), 0.0]
    mass = np.maximum(0, np.diff(np.r_[-1.0, np.diff(calls) / np.diff(fine), 0.0]))
    # Tail groups by log return and a dense region of equal mass groups.
    mass = mass / mass.sum()
    order = mass.cumsum() - 0.5 * mass
    edges = np.unique(
        np.r_[0.001, 0.005, 0.02, np.linspace(0.04, 0.96, bins - 5), 0.98, 0.995, 0.999]
    )
    marks = np.digitize(order, edges)
    marks[0] = -1
    marks[-1] = len(edges) + 1
    groups = []
    for b in np.unique(marks):
        row = mass * (marks == b)
        if row.sum() > 1.0e-12:
            groups.append(row / row.sum())
    return fine, np.stack(groups)
