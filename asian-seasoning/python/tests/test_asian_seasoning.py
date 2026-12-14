"""Unit tests for asian_seasoning."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction as Q

from asian_seasoning.models import (
    black_call,
    choi_two_fixing_integral,
    rebooking_params,
    sharp_atm_overcharge,
    smooth_smile_density_factor,
    sofr_collar_excess,
    tw_asian_call,
    wti_static_threshold,
)


class TestAsianSeasoning(unittest.TestCase):
    def test_minimal_two_fixing_bug(self) -> None:
        # Verify the two vanilla nodes are arbitrage-free (increasing slopes in [-1, 0]).
        c50 = black_call(100.0, 50.0, 0.50)
        c100 = black_call(100.0, 100.0, 0.20)
        self.assertAlmostEqual(c50, 51.306935, places=5)
        self.assertAlmostEqual(c100, 7.965567, places=5)
        slopes = [(c50 - 100.0) / 50.0, (c100 - c50) / 50.0, (0.0 - c100) / 100.0, 0.0]
        self.assertTrue(all(-1.0 <= a <= b <= 0.0 for a, b in zip(slopes, slopes[1:])))

        def smile(_i: int, strike: float) -> float:
            return (0.50 if abs(strike - 50.0) < 1e-9 else 0.20) ** 2

        v_bug = tw_asian_call([100.0], smile, m=2, strike=100.0, past_sum=100.0, use_buggy_lookup=True)
        v_exact = tw_asian_call([100.0], smile, m=2, strike=100.0, past_sum=100.0, use_buggy_lookup=False)
        self.assertAlmostEqual(v_bug, 9.870632568, places=6)
        self.assertAlmostEqual(v_exact, 3.982783728, places=6)
        self.assertAlmostEqual(2.0 * v_bug - c100, 11.775698, places=5)

    def test_smooth_smile_valid_and_decreasing(self) -> None:
        prev_v = 1.0
        for step in range(-80, 81):
            u = step / 10.0
            v, factor = smooth_smile_density_factor(u)
            self.assertGreater(factor, 0.8)
            self.assertLess(v, prev_v)
            prev_v = v

    def test_theorem2_atm_overcharge_bound(self) -> None:
        bound = sharp_atm_overcharge(0.5)
        self.assertAlmostEqual(bound, 0.19594, places=4)
        self.assertLessEqual(0.5 * bound, 0.25)

    def test_choi_two_fixing_discrepancy(self) -> None:
        rho = 1.0 / math.sqrt(2.0)
        c_hi = choi_two_fixing_integral(100.0, 100.0, 0.30 / math.sqrt(2.0), 0.30, rho, 240.0, m=3)
        c_lo = choi_two_fixing_integral(100.0, 100.0, 0.18 / math.sqrt(2.0), 0.18, rho, 240.0, m=3)
        cover = (black_call(100.0, 120.0, 0.18 / math.sqrt(2.0)) + black_call(100.0, 120.0, 0.18)) / 3.0
        self.assertAlmostEqual(c_hi, 2.208213, places=5)
        self.assertAlmostEqual(c_lo, 0.498163, places=5)
        self.assertAlmostEqual(cover, 0.691280, places=5)
        self.assertGreater(c_hi, cover)

    def test_wti_threshold_and_sofr_collar(self) -> None:
        d_sofr = Q(1) / (Q(1) + Q(394, 10000) / Q(360))
        pair_credit = Q(35) * (Q(1) - d_sofr) * Q(1000)
        self.assertAlmostEqual(float(pair_credit), 3.83, delta=0.01)
        self.assertEqual(wti_static_threshold(Q(1)), Q(0))

        # SOFR collar identity: U >= B >= D > 0 implies nonnegative interaction.
        u_prod = Q(102, 100)
        b_prod = Q(101, 100)
        d_prod = Q(100, 100)
        excess = sofr_collar_excess(u_prod, d_prod, b_prod)
        self.assertEqual(excess, Q(1, 10100))

    def test_rebooking_params(self) -> None:
        p = rebooking_params(m=3, n=2, strike=5100.0, past_sum=4500.0)
        self.assertAlmostEqual(p.alpha, 2.0 / 3.0, places=12)
        self.assertAlmostEqual(p.residual_strike, 5400.0, places=12)
        self.assertAlmostEqual(p.contribution_strike, 3600.0, places=12)


if __name__ == "__main__":
    unittest.main()
