"""Independent linear programs for vertical and butterfly price limits."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.special import ndtr

from spx_vix.market import Slice
from spx_vix.quote_range import intervals


def program(s, target):
    x = np.unique(np.r_[0.0, s.k, target])
    n = len(x)
    eye = np.eye(n + 1)
    slope = np.diff(eye[:n], axis=0) / np.diff(x)[:, None]
    intrinsic = np.maximum(0.0, s.df * (s.f - x))
    quoted = np.searchsorted(x, s.k)
    width = np.maximum(0.005, s.half)
    matrix = np.vstack(
        [
            slope,
            -slope,
            slope[:-1] - slope[1:],
            eye[quoted] - width[:, None] * eye[-1],
            -eye[quoted] - width[:, None] * eye[-1],
        ]
    )
    rhs = np.r_[
        np.zeros(n - 1),
        np.full(n - 1, s.df),
        np.zeros(n - 2),
        s.ask + intrinsic[quoted],
        -s.bid - intrinsic[quoted],
    ]
    bounds = [(v, s.df * s.f) for v in intrinsic] + [(0.0, None)]

    def optimize(obj):
        fit = linprog(
            obj,
            A_ub=matrix,
            b_ub=rhs,
            bounds=bounds,
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        assert fit.success, fit.message
        return fit.fun

    amount = optimize(eye[-1])
    bounds[-1] = (amount, amount)
    j = np.searchsorted(x, target)
    return amount, optimize(eye[j]) - intrinsic[j], -optimize(-eye[j]) - intrinsic[j]


def example(seed, error):
    rnd = np.random.default_rng(seed)
    n = rnd.integers(6, 19)
    f = 100.0
    k = rnd.choice(np.arange(50, 151), size=n, replace=False)
    k.sort()
    df = rnd.uniform(0.95, 1.02)
    vol = rnd.uniform(0.14, 0.6)
    d = np.log(f / k) / vol + 0.5 * vol
    sign = np.where(k >= f, 1, -1)
    mark = sign * df * (f * ndtr(sign * d) - k * ndtr(sign * (d - vol)))
    width = rnd.uniform(0.0, 0.3, size=n)
    width[2] = 0.0
    if error:
        mark[n // 2] += 20.0
    return Slice("V", f, df, 0.25, k, np.maximum(0, mark - width), mark + width, "example")


@pytest.mark.parametrize("error", [False, True])
def test_extrema_and_minimum_repair_against_independent_lp(error):
    for seed in range(15):
        s = example(seed, error)
        q = np.array([s.k[0], (s.k[2] + s.k[3]) / 2.0, s.k[2], s.k[-1] - 0.5, s.k[-1]])
        vals = intervals(s, q)
        assert (vals.widening > 0) == error
        assert (vals.conflict > 1e-8) == error
        for k, lo, hi in zip(q, vals.lower, vals.upper, strict=True):
            want = program(s, k)
            np.testing.assert_allclose((vals.widening, lo, hi), want, atol=1.0e-6, rtol=1.0e-8)
        assert not np.any(vals.gap(vals.lower))
        np.testing.assert_allclose(vals.gap(vals.upper + 0.25), 0.25)


def test_static_limits_and_intrinsic():
    s = Slice(
        "Y",
        100.0,
        0.97,
        0.1,
        np.array([80.0, 90.0, 110.0, 120.0]),
        np.zeros(4),
        np.zeros(4),
        "zero",
    )
    r = intervals(s, [100.0, 115.0, 85.0])
    np.testing.assert_allclose(r.lower, 0, atol=1e-10)
    np.testing.assert_allclose(r.upper, [4.85, 0.0, 0.0], atol=1e-10)
    assert r.widening == 0
    assert intervals(s, []).lower.shape == (0,)
    for q in ([-1], [np.nan], [125], [[90, 91]]):
        with pytest.raises(ValueError):
            intervals(s, q)
    for case in (
        replace(s, f=np.nan),
        replace(s, df=-1),
        replace(s, k=s.k[::-1]),
        replace(s, ask=np.full(4, -1.0)),
    ):
        with pytest.raises(ValueError):
            intervals(case, [100])
