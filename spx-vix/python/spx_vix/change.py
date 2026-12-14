"""Attribution of the change in a fixed book between two valuation dates.

Let c be the discounted vanilla call value, p the risk-neutral probability
of the SPX trigger and d the discounted covariance of the indicator and
the VIX call payoff. The conditional claim has value p*c + d. Use the
average of the two possible orders for changing p and c. This identity
does not assume that an independent coupling is feasible.
"""

import math

import numpy as np

from .portfolio import TRIGGERED, Book, Leg
from .transport import audit

FACTORS = ("vanilla", "probability", "dependence")


def level(law, leg):
    """All prices and contributions are for one long contract in USD."""
    mark = leg.unit_pv(law)
    if leg.product not in TRIGGERED:
        return dict(vanilla=mark, event=1.0, covariance=0.0, unit=mark)
    x = law.grids[0] * law.w.x.f
    event = x < leg.barrier
    if leg.product == "VIX_CALL_AT_OR_ABOVE":
        event = ~event
    p = float(law.marginals[0][event].sum())
    vanilla = Leg("VIX_CALL", 1, leg.strike).unit_pv(law)
    return dict(vanilla=vanilla, event=p, covariance=mark - p * vanilla, unit=mark)


def _leg(a, b, position, i):
    x, y = level(a, position), level(b, position)
    q = position.quantity
    terms = dict(
        vanilla=q * (y["vanilla"] - x["vanilla"]) * (x["event"] + y["event"]) * 0.5,
        probability=q * (y["event"] - x["event"]) * (x["vanilla"] + y["vanilla"]) * 0.5,
        dependence=q * (y["covariance"] - x["covariance"]),
    )
    return dict(
        leg=i,
        **vars(position),
        first=q * x["unit"],
        last=q * y["unit"],
        change=q * (y["unit"] - x["unit"]),
        **terms,
        before=x,
        after=y,
    )


def explain(first, last, book: Book):
    """Decompose a pure change in mark with strikes, triggers and lots unchanged."""
    audit(first)
    audit(last)
    if first.w.expiry != last.w.expiry:
        raise ValueError("Compare one common expiry without rolling the book")
    if not first.w.date < last.w.date < first.w.expiry:
        raise ValueError("Expected two increasing dates before the first expiry")
    if not math.isclose(first.w.x.t - first.w.v.t, 0.0, abs_tol=1.0e-9) or not math.isclose(
        last.w.x.t - last.w.v.t, 0.0, abs_tol=1.0e-9
    ):
        raise ValueError("The VIX call and SPX trigger must have a common time")
    rows = [_leg(first, last, k, i) for i, k in enumerate(book.legs, 1)]
    a, b = book.pv(first), book.pv(last)
    totals = dict(
        first=a, last=b, change=b - a, **{k: math.fsum(r[k] for r in rows) for k in FACTORS}
    )
    for row in [*rows, totals]:
        v = math.fsum(row[k] for k in FACTORS)
        err = abs(row["change"] - v)
        scale = max(1.0, abs(row["first"]), abs(row["last"]), sum(abs(row[k]) for k in FACTORS))
        if not math.isfinite(err) or err > 1.0e-6 + 1.0e-10 * scale:
            raise ArithmeticError("Unexplained change in valuation")
    for col in ("first", "last", "change"):
        if not np.isclose(math.fsum(r[col] for r in rows), totals[col], rtol=1.0e-10, atol=1.0e-5):
            raise ArithmeticError("Leg values do not add to the portfolio")
    return dict(
        start=str(first.w.date.date()),
        end=str(last.w.date.date()),
        expiry=str(first.w.expiry.date()),
        currency="USD",
        legs=rows,
        totals=totals,
        scope="Mark change only. No financing, hedge trades, fees or cash flows.",
    )


def interval(before, after, scope):
    """An outer interval for the change, allowing each date its own law.

    Extremizers on the two dates need not arise in one multi-date model.
    Never infer a path or a probability from this range.
    """
    if (
        before.get("currency") != "USD"
        or after.get("currency") != "USD"
        or before.get("proxy") != after.get("proxy")
        or before.get("refined") != after.get("refined")
    ):
        raise ValueError("Use dollar bounds with the same constraints")
    for q in before, after:
        if not np.isfinite([q["low"], q["high"], q["reference"]]).all() or q["low"] > q["high"]:
            raise ValueError("Invalid bounds")
    low = after["low"] - before["high"]
    high = after["high"] - before["low"]
    reference = after["reference"] - before["reference"]
    covered = all(d.get("reference_within_bands", True) for d in [before, after])
    if covered and not low - 1.0e-5 <= reference <= high + 1.0e-5:
        raise ArithmeticError("Feasible change outside the cross-date limits")
    # Use attainable witnesses on each date to confirm a sign reversal.
    # A residual numerical gap around zero is not proof of ambiguity.
    inner_low = after["low_witness"] - before["high_witness"]
    inner_high = after["high_witness"] - before["low_witness"]
    if not (low - 1.0e-5 <= inner_low <= inner_high + 1.0e-5 and inner_high <= high + 1.0e-5):
        raise ArithmeticError("Invalid witness interval")
    if low > 1.0e-5:
        direction = "positive"
    elif high < -1.0e-5:
        direction = "negative"
    elif inner_low < -1.0e-5 and inner_high > 1.0e-5:
        direction = "both signs"
    else:
        direction = "unresolved"
    return dict(
        scope=scope,
        first_low=before["low"],
        first_high=before["high"],
        last_low=after["low"],
        last_high=after["high"],
        low=low,
        reference=reference,
        high=high,
        inner_low=inner_low,
        inner_high=inner_high,
        direction=direction,
        first_widening=before.get("widening_used", 0.0),
        last_widening=after.get("widening_used", 0.0),
        reference_feasible=covered,
    )
