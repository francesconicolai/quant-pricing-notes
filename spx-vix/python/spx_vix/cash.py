"""Reprice existing fills at different costs without changing hedge decisions.

For each start let G be the gross terminal residual and C the recorded
charge, both valued at the same time. At a scale s, mean squared error
is E[G^2] - 2*s*E[G*C] + s^2*E[C^2]. The cross term matters.
"""

import math

import numpy as np
import pandas as pd

MOMENTS = "gross_rms cost_rms mean_gross_cost mean_net loss_rate downside_rms".split()


def summarize(net, charges):
    """Moments for one method and one aligned set of start dates."""
    a, b = np.asarray(net, float), np.asarray(charges, float)
    if (
        a.ndim != 1
        or a.shape != b.shape
        or not a.size
        or not np.isfinite([a, b]).all()
        or np.min(b) < 0
    ):
        raise ValueError("Expected paired finite residuals and nonnegative charges")
    g = a + b
    return dict(
        gross_rms=float(np.sqrt(np.mean(g * g))),
        cost_rms=float(np.sqrt(np.mean(b * b))),
        mean_gross_cost=float(g @ b / len(g)),
        mean_net=float(a.mean()),
        loss_rate=float(np.mean(a < 0)),
        downside_rms=float(np.sqrt(np.mean(np.minimum(0.0, a) ** 2))),
    )


def audit_moments(execution):
    """Validate grouped exposures without the private signed records."""
    if not set(MOMENTS) <= set(execution):
        raise ValueError("Missing cost sensitivity columns")
    present = execution[MOMENTS].notna()
    if not present.eq(execution.dates.ge(10), axis=0).all().all():
        raise ValueError("Need the complete set of cost moments for ten or more starts")
    z = execution.loc[present.all(axis=1)]
    if z.empty:
        return
    mean_gross = z.mean_net + z.mean_cost
    rms2 = z.gross_rms**2 - 2 * z.mean_gross_cost + z.cost_rms**2
    downside = z.downside_rms
    counts = z.dates * z.loss_rate
    atol = 1.0e-5
    if (
        not np.isfinite(z[MOMENTS].to_numpy()).all()
        or (z[["gross_rms", "cost_rms", "downside_rms", "loss_rate"]] < 0).any().any()
        or (z.loss_rate > 1).any()
        or not np.allclose(counts, np.rint(counts), rtol=0, atol=atol)
        or (z.mean_cost > z.cost_rms + atol).any()
        or (mean_gross.abs() > z.gross_rms + atol).any()
        or (z.mean_net.abs() > z.rms + atol).any()
        or (z.mean_gross_cost.abs() > z.cost_rms * z.gross_rms * (1.0 + 1.0e-8) + atol).any()
        or (downside > z.rms + atol).any()
        or (downside > z.largest_loss * np.sqrt(z.loss_rate) + atol).any()
        or (downside + atol < z.largest_loss / np.sqrt(z.dates)).any()
        or not np.allclose(rms2, z.rms**2, rtol=3.0e-8, atol=atol)
    ):
        raise ValueError("Cost sensitivity or downside moments do not reconcile")


def _coeffs(row):
    return np.array([row.cost_rms**2, -2.0 * row.mean_gross_cost, row.gross_rms**2])


def intersections(left, right):
    """Nonnegative cost multiples with equal RMS. None denotes identical polynomials."""
    diff = _coeffs(left) - _coeffs(right)
    if not np.isfinite(diff).all():
        raise ValueError("Non-finite cost moments")
    scale = np.max(np.abs(diff))
    if scale == 0:
        return None
    a, b, c = diff / scale
    if a == 0:
        candidates = [] if b == 0 else [-c / b]
    else:
        d = b * b - 4 * a * c
        if d < 0:
            return []
        root = -0.5 * (b + math.copysign(math.sqrt(d), b))
        candidates = [0.0] if root == 0 else [root / a, c / root]
    return sorted(set(float(x) for x in candidates if x >= 0))


def _rms(row, scale):
    coeff = _coeffs(row)
    value = (scale * coeff[0] + coeff[1]) * scale + coeff[2]
    # Rounded moments of a perfectly hedged position can fall just below zero.
    if not math.isfinite(value) or value < -1.0e-8 * max(1.0, coeff[0] * scale**2 + coeff[2]):
        raise ArithmeticError("Invalid scaled tracking error")
    return math.sqrt(max(0.0, value))


def cost_multiples(scales):
    """Check the input before starting a potentially expensive replay."""
    scales = np.asarray(scales, float)
    if (
        scales.ndim != 1
        or not len(scales)
        or not np.isfinite(scales).all()
        or (scales < 0).any()
        or len(set(scales)) != len(scales)
    ):
        raise ValueError("Use distinct, nonnegative finite cost scales")
    return scales


def sensitivity(execution, scales):
    """Compare the same trades with all recorded charges multiplied by each scale."""
    scales = cost_multiples(scales)
    rows = []
    ties = []
    skipped = []
    for sample, group in execution.groupby("sample"):
        if group[MOMENTS].isna().all().all():
            skipped.append(sample)
            continue
        if (
            group[MOMENTS].isna().any().any()
            or group.model.duplicated().any()
            or "full" not in set(group.model)
            or group.dates.nunique() != 1
        ):
            raise ValueError("Need aligned cost observations for every method")
        methods = {x.model: x for x in group.itertuples()}
        full = methods.pop("full")
        for name, other in methods.items():
            header = dict(sample=sample, n=int(full.dates), control=name)
            roots = intersections(full, other)
            ties.append(
                dict(
                    **header,
                    same_at_all_scales=roots is None,
                    equal_rms_at=roots if roots is not None else [],
                )
            )
            for s in scales:
                a, b = _rms(full, s), _rms(other, s)
                rows.append(
                    dict(
                        **header,
                        scale=float(s),
                        model=a,
                        baseline=b,
                        gain=100 * (1 - a / b) if b > 0 else None,
                    )
                )
    return dict(fixed_costs=rows, equal_rms=ties, no_cost_moments=skipped)


def from_books(books, scales):
    """Compute the same diagnostics from the signed ledger of a batch."""
    if books.empty or books.duplicated(["case", "mode", "date"]).any():
        raise ValueError("Empty or duplicate book results")
    rows = []
    for case, g in books.groupby("case"):
        if g.groupby("date")["mode"].nunique().ne(g["mode"].nunique()).any():
            raise ValueError("Methods must have identical start dates")
        for mode, part in g.groupby("mode"):
            rows.append(
                dict(
                    sample=case,
                    model=mode.lower().replace(" ", "_"),
                    dates=len(part),
                    **summarize(part.net_at_end, part.costs_at_end),
                )
            )
    return sensitivity(pd.DataFrame(rows), scales)
