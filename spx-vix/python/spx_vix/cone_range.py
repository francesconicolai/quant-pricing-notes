"""Cutting planes for the dual inequality at every exact conditional terminal atom."""

import clarabel
import numpy as np
from scipy import sparse as sp


def generate(mat, rhs, obj, shape, baseline, band, verbose=False):
    nx, nv, ny = shape
    n = nx * nv * ny
    original = mat[:, :n]
    # Index slack variables for the fitted marginal bands.
    nm = len(obj) - n
    var = mat.shape[0]
    scale = 100.0
    m = mat[:, n:].T
    size = sp.eye(nm, format="csc")
    bounds = sp.bmat([[m, -size], [-m, -size]], format="csc")
    anchor = original @ baseline.ravel()
    # The master stays feasible under sparsification by allowing the whole
    # fitted distribution as one column. Leave its actual moment residuals in.
    cap = float(obj[:n] @ baseline.ravel())
    anchor_row = sp.hstack([sp.csc_matrix(anchor[None, :]), sp.csc_matrix((1, nm))], format="csc")
    common = sp.vstack([bounds, anchor_row], format="csc")
    objective = scale * np.r_[-rhs, np.full(nm, band)]
    ref = np.zeros(n, dtype=bool)
    r = np.arange(nx * nv)
    # Start with coarse tail and body locations and the mode of each conditional.
    buckets = np.unique(np.r_[0, ny - 1, np.rint(np.linspace(0, ny - 1, 9)).astype(int)])
    ref.reshape(-1, ny)[:, buckets] = True
    ref[r * ny + r % ny] = True
    ref[r * ny + baseline.reshape(-1, ny).argmax(axis=1)] = True
    pg = sp.csc_matrix((var + nm, var + nm))
    option = clarabel.DefaultSettings()
    option.verbose = False
    option.max_threads = 1
    option.max_iter = 140
    option.tol_gap_abs = 5.0e-7
    option.tol_gap_rel = 1.0e-9
    option.tol_feas = 1.0e-9
    for it in range(48):
        sub = original[:, ref].T
        block = sp.hstack([sub, sp.csc_matrix((ref.sum(), nm))], format="csc")
        full = sp.vstack([common, block], format="csc")
        right = np.r_[np.zeros(2 * nm), cap, obj[:n][ref]]
        solved = clarabel.DefaultSolver(
            pg, objective, full, right, [clarabel.NonnegativeConeT(len(right))], option
        ).solve()
        dual = np.asarray(solved.x[:var])
        reduced = obj[:n] - original.T @ dual
        z = np.array(solved.z)[2 * nm :] / scale
        p = z[0] * baseline.ravel()
        p[ref] += z[1:]
        val = float(obj[:n] @ p)
        lower = rhs @ dual - abs(m @ dual).sum() * band + min(0.0, reduced.min())
        if verbose:
            print(
                it,
                solved.status,
                int(ref.sum()),
                "val",
                val,
                "gap",
                val - lower,
                "anchor",
                z[0],
                "min",
                reduced.min(),
                "error",
                np.max(abs(original @ p - rhs)),
                flush=True,
            )
        if -1.0e-6 < val - lower < 2.0e-5 and str(solved.status) in (
            "Solved",
            "AlmostSolved",
        ):
            return np.flatnonzero(ref), dual
        reduced[ref] = np.inf
        grid = reduced.reshape(-1, ny)
        t = min(ny, 4)
        index = np.argpartition(grid, t - 1, axis=1)[:, :t] + r[:, None] * ny
        best = grid.argmin(axis=0) * ny + np.arange(ny)
        keep = np.unique(np.r_[index.ravel(), best])
        next_cols = keep[reduced[keep] < -1.0e-7]
        if len(next_cols) == 0:
            break
        ref[next_cols] = True
    raise RuntimeError("Joint range needs a different LP solver")
