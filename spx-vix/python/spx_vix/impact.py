"""Optional order-size impact and a forecast of the bid-ask spread on exit.

The ledger always uses actual contemporaneous spreads and rationed fills.
These functions use lagged volume at decision time, including when an open
position has become ineligible as a new hedge.
"""

from dataclasses import dataclass

import numpy as np

from .history import FEES


@dataclass(frozen=True)
class Charges:
    old: np.ndarray
    entry: np.ndarray
    exit: np.ndarray
    entry_impact: np.ndarray
    exit_impact: np.ndarray

    def amounts(self, target, indices=slice(None)):
        """One vector of dollar charges per sqrt(remaining sessions).

        The last position is constrained to one and carries payments already
        made. Indices may repeat because both buy and sell moves are scored.
        """
        change = np.abs(target - self.old[indices])
        leave = np.abs(target)
        return change * (
            self.entry[indices] + self.entry_impact[indices] * np.sqrt(change)
        ) + leave * (self.exit[indices] + self.exit_impact[indices] * np.sqrt(leave))


def forecast_charges(days, i, legs, limits, setting, h, paid):
    """Prepare the nonlinear decision cost and the linear warm start.

    Use the quoted spread to enter. Estimate the exit spread halfway between
    today's observation and the median of usable observations in the prior
    ten sessions, falling back to today if fewer than five exist. Estimate
    exit impact against at least one lot when a position cannot currently
    trade. Actual execution still requires positive capacity.
    """
    if not 0 <= i < len(days) or h not in range(1, 6) or not np.isfinite(paid) or paid < 0:
        raise ValueError("Check the forecast horizon and confirmed costs")
    past = days[max(0, i - 10) : i]
    if any(d.date >= days[i].date for d in past):
        raise ValueError("Lagged exit spreads include the decision time")
    width = np.array([x.cash_spread for x in legs], float)
    out = width.copy()
    for j, x in enumerate(legs):
        if x.future:
            continue
        history = [
            day.get(x.key).cash_spread
            for day in past
            if x.key in day.records and not day.get(x.key).mark_only
        ]
        if len(history) >= 5:
            out[j] = 0.5 * (width[j] + np.median(history))
    fees = np.array([FEES[x.root] for x in legs])
    scale = setting.cost / np.sqrt(h)
    paid_scaled = paid / np.sqrt(h)
    cap = np.sqrt(np.maximum(1, limits.trade))
    charges = Charges(
        np.r_[limits.old, 1],
        np.r_[scale * (width + fees), 0.0],
        np.r_[scale * (out + fees), paid_scaled],
        np.r_[scale * 0.4 * width / cap, 0.0],
        np.r_[scale * 0.4 * out / cap, 0.0],
    )
    # The continuous relaxation assumes half capacity. Only the initial
    # point uses these two arrays. Feasible comparisons use exact amounts.
    c = np.r_[scale * (width * (1 + 0.4 * np.sqrt(0.5)) + fees), 0.0]
    e = np.r_[scale * (out * (1 + 0.4 * np.sqrt(0.5)) + fees), paid_scaled]
    return charges, c, e


def cheaper(group, estimates, setting):
    """Choose one alternative that is cheap in dollars given its depth.

    Each group has one expiry, side of client delta and distance band.
    The score adds a full unit of penalty for a one-lot hedge, shrinking
    like the inverse square root of its available clip.
    """

    def rank(item):
        (_, distance, _, _), key = item
        leg = estimates[key]
        cap = leg.capacity(setting)
        cash = (leg.cash_spread + FEES[leg.root]) * (1 + 1 / np.sqrt(cap))
        return cash, distance, -cap, leg.strike

    return min(group, key=rank)[1]
