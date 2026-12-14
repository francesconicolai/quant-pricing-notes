"""Dependence risk at fixed vanilla prices, for a signed single-pair book.

The LP prices the entire portfolio in one law. The reference distribution
provides a feasible first column. Other columns have at most three terminal
atoms per early pair. A dual check covers all such conditional distributions.
"""

from dataclasses import replace

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from .conditionals import fan
from .law import TAU
from .market_bounds import SCALE, Master, Range
from .portfolio import MULTIPLIER, TRIGGERED, Book
from .transport import audit

OPTIONS = {"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9}


def _free(x, v, score, sign):
    """Unrestricted two-way coupling without the later SPX and conditional restrictions."""
    nx, nv = len(x), len(v)
    design = sp.vstack(
        (
            sp.kron(sp.eye(nx), np.ones((1, nv))),
            sp.kron(np.ones((1, nx)), sp.eye(nv)),
        ),
        format="csc",
    )
    b = np.r_[x, v]
    c = sign * score.ravel()
    sol = linprog(c, A_eq=design, b_eq=b * SCALE, method="highs-ds", options=OPTIONS)
    if not sol.success:
        raise ArithmeticError("Unrestricted transport failed. " + sol.message)
    dual = sol.eqlin.marginals
    lower = b @ dual + min(0.0, float((c - design.T @ dual).min())) * x.sum()
    gap = sol.fun / SCALE - lower
    if not -1e-7 <= gap <= 1e-6:
        raise ArithmeticError("Unverified unrestricted coupling")
    return sign * lower


def _start_columns(m):
    """Add conditional solutions near one and two 30-day volatility moves.

    These are initial columns only. No truncation, volatility model or
    directional view enters the optimizing set or the dual check.
    """
    p = m.poly
    y = p.y
    width = p.v[:, None] * np.sqrt(TAU) / 100
    targets = np.log(p.x[:, None]) + width * np.array([-2.0, -1.0, 1.0, 2.0])
    centers = np.searchsorted(0.5 * (np.log(y[:-1]) + np.log(y[1:])), targets)
    for center in np.unique(centers):
        if center in (0, len(y) // 2, len(y) - 1):
            continue
        ids = np.flatnonzero(np.any(centers == center, axis=1))
        triangles, weights, _ = p.locate(fan(len(y), center), ids)
        m.insert(ids, triangles, weights)


def _endpoint(m, score, sign, tol):
    """A fixed-marginal equality per node. Include the given law as one whole column."""
    source = m.source
    d = np.concatenate(source.marginals)
    anchor = sp.csc_matrix(d[:, None] * SCALE)
    x, v, y = source.grids
    # Total mass fixes one V node. Conditional mass, first moment and log
    # moment determine three Y nodes. Eliminate these four dependent rows
    # and independently verify every node in the final witnesses.
    keep_row = np.ones(len(d), bool)
    keep_row[len(x) + np.argmax(source.marginals[1])] = False
    keep_row[len(x) + len(v) + np.array([0, len(y) // 2, len(y) - 1])] = False
    poly = m.poly
    c = sign * score[poly.i, poly.j]
    baseline = float(sign * np.sum(score * source.p.sum(2)))
    for count in range(1, 101):
        matrix = sp.hstack((anchor, m.incidence()), format="csc")
        objective = np.r_[baseline * SCALE, c[m.pair]]
        out = linprog(
            objective,
            A_eq=matrix[keep_row],
            b_eq=d[keep_row] * SCALE,
            method="highs-ipm",
            options={
                "primal_feasibility_tolerance": 1e-8,
                "dual_feasibility_tolerance": 1e-8,
                "ipm_optimality_tolerance": 1e-9,
            },
        )
        if not out.success:
            raise ArithmeticError("Fixed-marginal optimization failed. " + out.message)
        # A candidate dual assigns one potential to each index node.
        # Subtract the worst shortfall in cash. This makes every early
        # state safe, including those absent from the restricted LP.
        u = np.zeros_like(d)
        u[keep_row] = out.eqlin.marginals
        ids, prob, upper = poly.oracle(u[-len(y) :])
        value = c - u[poly.i] - u[len(x) + poly.j]
        correction = min(0.0, float((value - upper).min()), baseline - d @ u)
        lower = float(d @ u + correction * source.p.sum())
        masses = np.maximum(out.x, 0.0) / SCALE
        gap = objective @ masses - lower
        if not np.isfinite(gap) or gap < -1e-7:
            raise ArithmeticError("Invalid dependence dual bound")
        if gap <= tol:
            # Reconstruct an explicit distribution. The anchor is a single
            # feasible law and must retain its original conditional kernels.
            p = masses[0] * SCALE * source.p
            t = masses[1:]
            keep = t > 0
            j = m.pair[keep]
            np.add.at(
                p,
                (poly.i[j, None], poly.j[j, None], m.terminal[keep]),
                m.prob[keep] * t[keep, None],
            )
            attained = replace(source, p=p, status="fixed-smile witness", rho=0.0)
            stats = audit(attained)
            delta = float(np.max(abs(np.concatenate(attained.marginals) - d)))
            witness = float(np.sum(score * p.sum(2)))
            if (
                delta > 2e-9
                or max(stats["martingale_l1"], stats["log_l1"]) > 1e-8
                or abs(sign * witness - objective @ masses) > 1e-7
            ):
                raise ArithmeticError("Unverified fixed-marginal witness")
            return attained, sign * lower, max(0.0, gap), delta, count
        feasible = value - (prob * u[-len(y) :][ids]).sum(1)
        rows = np.flatnonzero(feasible < -1e-9)
        if not m.insert(rows, ids[rows], prob[rows]):
            raise ArithmeticError(f"Unresolved dependence gap {gap:g}")
    raise RuntimeError("Fixed-marginal solve exhausted its iteration budget")


def envelope(law, book: Book, tol=1e-6):
    """Signed dollar bounds and leg prices evaluated in the same endpoint laws."""
    stats = audit(law)
    if (
        max(stats["martingale_l1"], stats["log_l1"], abs(stats["total"] - 1)) > 1e-8
        or abs(law.w.v.t - law.w.x.t) > 1e-8
        or abs(law.w.y.t - law.w.x.t - TAU) > 1e-8
        or not 1e-10 <= tol <= 1e-5
    ):
        raise ValueError("Need an accurate monthly reference law and a small dual tolerance")
    reference = book.pv(law)
    triggered = tuple(leg for leg in book.legs if leg.product in TRIGGERED)
    # Every vanilla contributes exactly the same amount in every solution.
    # Strip out those legs before optimizing, including the VIX-only part
    # of the trigger, to avoid cancellation with large vanilla inventories.
    unit = MULTIPLIER * max(1, sum(abs(k.quantity) for k in triggered))
    score = np.zeros(law.p.shape[:2])
    if triggered:
        early, _ = Book(triggered).components(law.w, law.grids)
        score = (early - early[:1]) / unit
    middle = float(np.sum(score * law.p.sum(2)))
    fixed = reference - unit * middle
    if np.max(abs(score)) < 1e-13:
        lo = hi = (law, 0.0, 0.0, 0.0, 0)
        free_lo = free_hi = reference
    else:
        with threadpool_limits(limits=1):
            m = Master(law, None, None, book=book)
            _start_columns(m)
            dx, dv, _ = law.marginals
            free_lo = fixed + unit * _free(dx, dv, score, 1)
            free_hi = fixed + unit * _free(dx, dv, score, -1)
            lo = _endpoint(m, score, 1, tol)
            hi = _endpoint(m, score, -1, tol)
    low = fixed + unit * lo[1]
    high = fixed + unit * hi[1]
    low_cash, high_cash = book.pv(lo[0]), book.pv(hi[0])
    # Report the actual cash under both primal laws and do not tighten
    # the covering interval on the basis of roundoff.
    gap = unit * max(lo[2], hi[2])
    residual = max(abs(low_cash - low), abs(high_cash - high))
    if (
        not np.isfinite([low, high, low_cash, high_cash, free_lo, free_hi]).all()
        or low > reference + 1e-6 * unit
        or high < reference - 1e-6 * unit
        or residual > gap + 2e-7 * unit
        or low < free_lo - gap - 1e-6 * unit
        or high > free_hi + gap + 1e-6 * unit
    ):
        raise ArithmeticError("Fixed-smile price ladder does not reconcile")
    low = min(low, reference, low_cash)
    high = max(high, reference, high_cash)
    attribution = []
    for i, leg in enumerate(book.legs, 1):
        at_mark = leg.quantity * leg.unit_pv(law)
        left = leg.quantity * leg.unit_pv(lo[0])
        right = leg.quantity * leg.unit_pv(hi[0])
        attribution.append(
            dict(
                leg=i,
                product=leg.product,
                quantity=leg.quantity,
                strike=leg.strike,
                barrier=leg.barrier,
                at_low=left,
                mark=at_mark,
                at_high=right,
                change_at_low=left - at_mark,
                change_at_high=right - at_mark,
            )
        )
    for field, target in (("at_low", low_cash), ("mark", reference), ("at_high", high_cash)):
        if not np.isclose(sum(row[field] for row in attribution), target, rtol=1e-10, atol=1e-6):
            raise ArithmeticError("Endpoint attribution mismatch")
    return Range(
        dict(
            currency="USD",
            reference=reference,
            low=low,
            high=high,
            low_witness=low_cash,
            high_witness=high_cash,
            downside=reference - low,
            upside=high - reference,
            free_low=free_lo,
            free_high=free_hi,
            attribution=attribution,
            max_marginal_delta=max(lo[3], hi[3]),
            max_dual_gap=gap,
            max_cash_gap=residual,
            iterations=[lo[4], hi[4]],
        ),
        lo[0],
        hi[0],
    )


def trigger_range(law, trigger=0.95, strike=25.0):
    """Fixed-smile trigger in premium points, with an analytic two-marginal check.

    The fixed-marginal LP for a book with one leg gives the same problem.
    Work with the forward ratio directly to avoid an ambiguous comparison
    when a trigger coincides with a support node to machine precision.
    """
    from .bounds import hybrid, rearrange

    stats = audit(law)
    if max(stats["martingale_l1"], stats["log_l1"], abs(stats["total"] - 1)) > 1.0e-8:
        raise ValueError("Need an accurate reference for fixed marginal prices")
    ref = hybrid(law, trigger, strike)
    x, v, _ = law.grids
    call = law.w.x.df * np.maximum(v - strike, 0)
    free = rearrange(call, law.marginals[1], ref["probability"])
    score = (x[:, None] < trigger) * call[None, :]
    if free[1] - free[0] < 1e-11:
        lo = hi = (law, ref["premium"], 0.0, 0.0, 0)
    else:
        with threadpool_limits(limits=1):
            m = Master(law, trigger, strike)
            _start_columns(m)
            lo = _endpoint(m, score, 1, 1e-6)
            hi = _endpoint(m, score, -1, 1e-6)
    lower = max(free[0], lo[1])
    upper = min(free[1], hi[1])
    p, q = [float((a[0].p.sum(2) * score).sum()) for a in (lo, hi)]
    gap = max(lo[2], hi[2])
    if (
        not np.isfinite([lower, upper, p, q]).all()
        or lower > ref["premium"] + 1e-7
        or upper < ref["premium"] - 1e-7
        or max(abs(lower - p), abs(upper - q)) > gap + 1e-7
    ):
        raise ArithmeticError("Failed to reconcile fixed-smile trigger range")
    errors = [audit(a[0]) for a in (lo, hi)]
    return dict(
        states=law.p.size,
        reference=ref["premium"],
        vanilla=ref["vanilla"],
        probability=ref["probability"],
        free_low=free[0],
        free_high=free[1],
        low=min(lower, p, ref["premium"]),
        high=max(upper, q, ref["premium"]),
        low_witness=p,
        high_witness=q,
        max_dual_gap=gap,
        max_marginal_delta=max(lo[3], hi[3]),
        max_moment_residual=max(d["martingale_l1"] + d["log_l1"] for d in errors),
        iterations=[lo[4], hi[4]],
    )
