"""Conditional payoff range under fixed fitted marginals and both state restrictions.

The reference prior is absent. Optimize on every fitted atom of the three
indices. Certify each outer estimate using an independently checked dual
inequality. The tolerance on marginal masses is reported with the witness.
"""

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from .law import TAU, geometry
from .transport import audit


def rearrange(value, prob, trigger_mass):
    """Extrema when only the event probability and VIX marginal are known."""
    if not np.isfinite(trigger_mass) or not -1.0e-9 <= trigger_mass <= 1 + 1.0e-9:
        raise ArithmeticError("Trigger probability outside unit range")
    idx = np.argsort(value, kind="stable")

    def allocate(order):
        p = prob[order]
        used = np.minimum(np.maximum(trigger_mass - np.r_[0.0, np.cumsum(p)[:-1]], 0.0), p)
        return float(used @ value[order])

    return allocate(idx), allocate(idx[::-1])


def envelope(law, trigger=0.95, strike=25.0, band=2.0e-10):
    audit(law)
    if not 0 < band <= 2.0e-9:
        raise ValueError("Mass tolerance must be positive and small")
    ref = hybrid(law, trigger, strike)
    x, v, y = law.grids
    span = law.w.y.t - law.w.x.t
    if span <= 0 or abs(law.w.v.t - law.w.x.t) > 1.0e-8:
        raise ValueError("Invalid clock")
    # Geometry uses a standard month. Rescale only the internal variance term.
    m, a = geometry((x, v * np.sqrt(span / TAU), y))
    d = np.concatenate(law.marginals)
    q = law.w.x.df * np.maximum(v - strike, 0.0)
    coarse = rearrange(q, law.marginals[1], ref["probability"])
    c = np.broadcast_to((x[:, None, None] < trigger) * q[None, :, None], law.p.shape).ravel()
    n = len(c)
    info = dict(
        states=n,
        mass_tolerance=band,
        reference=ref["premium"],
        vanilla=ref["vanilla"],
        probability=ref["probability"],
        free_low=coarse[0],
        free_high=coarse[1],
    )
    if coarse[1] - coarse[0] < 1.0e-11:
        return dict(
            **info,
            low=coarse[0],
            high=coarse[1],
            low_witness=ref["premium"],
            high_witness=ref["premium"],
            max_dual_gap=0.0,
            max_marginal_delta=0.0,
            max_moment_residual=0.0,
        )
    # Use just one slack per marginal state to keep the constraint matrix small.
    scale = 1000.0
    mat = sp.bmat(
        [[a, None], [m, -sp.eye(len(d))], [sp.csc_matrix(np.ones((1, n))), None]],
        format="csc",
    )
    rhs = np.r_[np.zeros(a.shape[0]), d, 1.0]
    limits = np.vstack(
        (
            np.tile([0.0, np.inf], (n, 1)),
            np.tile([-band * scale, band * scale], (len(d), 1)),
        )
    )

    def candidate(sign, reduced):
        obj = np.r_[sign * c, np.zeros(len(d))]
        if reduced:
            from .cone_range import generate

            # Restrict only the primal witness. The certificate still has to
            # satisfy every inequality, even for atoms excluded here.
            chosen, dual = generate(mat, rhs, obj, law.p.shape, law.p, band)
            keep = np.r_[chosen, np.arange(n, len(obj))]
            restricted = mat[:, keep]
        else:
            chosen, keep, restricted = np.arange(n), slice(None), mat
        result = linprog(
            obj[keep],
            A_eq=restricted,
            b_eq=rhs * scale,
            bounds=limits[keep],
            method="highs-ipm",
            options=dict(
                primal_feasibility_tolerance=1.0e-8,
                dual_feasibility_tolerance=1.0e-9,
                ipm_optimality_tolerance=1.0e-9,
            ),
        )
        if not result.success:
            raise RuntimeError("Conditional range solve failed. " + result.message)
        p = np.zeros(n)
        p[chosen] = np.maximum(0.0, result.x[: len(chosen)]) / scale
        marginal = np.max(abs(m @ p - d))
        moment = np.sum(abs(a @ p))
        if (
            not np.isfinite(p).all()
            or marginal > band + 2.0e-9
            or moment > 1.0e-6
            or abs(p.sum() - 1.0) > 1.0e-8
        ):
            raise ArithmeticError("Excessive primal drift")
        if not reduced:
            dual = np.asarray(result.eqlin.marginals)
        # For probabilities p with sum one, violation of the pointwise
        # inequality costs at most the worst overstatement on any atom.
        residual = obj - mat.T @ dual
        lower = rhs @ dual + min(0.0, float(residual[:n].min())) - band * abs(residual[n:]).sum()
        witness = float(c @ p)
        gap = sign * witness - lower
        if not np.isfinite([lower, gap]).all() or gap < -1.0e-6 or gap > 2.0e-4:
            raise ArithmeticError(f"Unverified dual gap {gap:g}")
        return float(sign * lower), witness, float(gap), float(marginal), float(moment)

    def extremum(sign):
        if n > 40000:
            try:
                return candidate(sign, True)
            except (RuntimeError, ArithmeticError, ImportError):
                # Regression to the full LP only costs time. Never release an
                # unchecked reduced solution if either certificate failed.
                pass
        return candidate(sign, False)

    with threadpool_limits(limits=1):
        lo = extremum(1.0)
        hi = extremum(-1.0)
    low = max(coarse[0], lo[0])
    high = min(coarse[1], hi[0])
    if not low - 1.0e-6 <= ref["premium"] <= high + 1.0e-6 or low > high + 1.0e-8:
        raise ArithmeticError("Base law outside envelope")
    return dict(
        **info,
        low=low,
        high=high,
        low_witness=lo[1],
        high_witness=hi[1],
        max_dual_gap=max(lo[2], hi[2]),
        max_marginal_delta=max(lo[3], hi[3]),
        max_moment_residual=max(lo[4], hi[4]),
    )


def hybrid(law, trigger, strike):
    """Pay at the VIX maturity. The SPX trigger is a fraction of the T forward."""
    if not (0 < trigger < 3 and 0 < strike < 1000):
        raise ValueError("Use a positive forward ratio below 3 and VIX strike below 1000")
    x, v, _ = law.grids
    p = law.p.sum(axis=2)
    take = x < trigger
    m = p[take].sum(axis=0)
    call = np.maximum(v - strike, 0.0) * law.w.x.df
    return dict(
        trigger=trigger,
        threshold=law.w.x.f * trigger,
        strike=strike,
        premium=m @ call,
        vanilla=p.sum(axis=0) @ call,
        probability=m.sum(),
        conditional_vix=m @ v / m.sum() if m.sum() > 1.0e-9 else None,
    )
