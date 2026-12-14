"""Two exact monthly models with the same three smiles and opposite trigger prices.

Ratios of the early and late index levels are powers of 21/20. Dividing
log identities by log(21/20) therefore makes the certificate rational.
"""

from fractions import Fraction as F
from math import log, sqrt

import numpy as np
import pandas as pd

from .bounds import envelope, hybrid
from .law import TAU, Law
from .market import Slice, Window
from .transport import audit

R = F(21, 20)
SCALE = F(40, 41)
X = (SCALE, SCALE * R)
Y = tuple(SCALE * R**i for i in (-1, 0, 2))
VAR = (F(1, 32), F(9, 200))


def conditional(i, w):
    """Match total mass, index mean and E[log(X/Y)] / log(R) = w."""
    high = (R**i - 1 + (1 / R - 1) * (i - w)) / (R * R + 2 / R - 3)
    low = 2 * high - i + w
    middle = 1 - low - high
    q = (low, middle, high)
    if (
        min(q) < 0
        or sum(q) != 1
        or sum(p * y for p, y in zip(q, Y, strict=True)) != X[i]
        or i + low - 2 * high != w
    ):
        raise ArithmeticError("Invalid rational conditional law")
    return q


def joint(mass):
    """The low-index, high-VIX cell has mass between zero and one half."""
    mass = F(mass)
    if not 0 <= mass <= F(1, 2):
        raise ValueError("Require a cross probability in [0, 1/2]")
    p = np.empty((2, 2, 3), dtype=object)
    for i in range(2):
        for j, w in enumerate(VAR):
            weight = F(1, 2) - mass if i == j else mass
            p[i, j] = [weight * x for x in conditional(i, w)]
    if sum(p.flat) != 1 or min(p.flat) < 0:
        raise ArithmeticError("Invalid rational probability")
    return p


def as_law(prob):
    grids = tuple(
        np.asarray(v, float)
        for v in (X, [100 * sqrt(2 * log(float(R)) * float(w) / TAU) for w in VAR], Y)
    )

    def empty(label, forward, t):
        blank = np.empty(0)
        return Slice(label, forward, 1.0, t, blank, blank, blank, "rational example")

    day = pd.Timestamp("2025-04-21")
    w = Window(
        day,
        day + pd.Timedelta(days=30),
        1.0,
        empty("X", 1.0, TAU),
        empty("V", grids[1].mean(), TAU),
        empty("Y", 1.0, 2 * TAU),
    )
    law = Law(w, grids, prob.astype(float), "exact example", 0.0)
    audit(law)
    return law


def verify():
    a, b = joint(0), joint(F(1, 2))
    marginals = []
    for axes in ((1, 2), (0, 2), (0, 1)):
        p = a.sum(axis=axes)
        if not np.array_equal(p, b.sum(axis=axes)):
            raise ArithmeticError("Different vanilla prices")
        marginals.append([str(v) for v in p])
    left, right = as_law(a), as_law(b)
    floor = hybrid(left, 1.0, 21.0)
    cap = hybrid(right, 1.0, 21.0)
    if not (floor["premium"] == 0 and cap["premium"] == cap["vanilla"] > 0):
        raise ArithmeticError("Extrema not attained")
    # Check the general numerical routine separately at the interior law.
    result = envelope(as_law(joint(F(1, 4))), 1.0, 21.0)
    if not np.allclose([result["low"], result["high"]], [0.0, cap["vanilla"]], atol=1e-7, rtol=0.0):
        raise ArithmeticError("Numerical limits disagree with the certificate")
    return dict(
        x=list(map(str, X)),
        y=list(map(str, Y)),
        vix=left.grids[1].tolist(),
        x_mass=marginals[0],
        vix_mass=marginals[1],
        y_mass=marginals[2],
        trigger=1.0,
        strike=21.0,
        vanilla=cap["vanilla"],
        low=floor["premium"],
        high=cap["premium"],
        numerical_low=result["low"],
        numerical_high=result["high"],
        max_dual_gap=result["max_dual_gap"],
    )
