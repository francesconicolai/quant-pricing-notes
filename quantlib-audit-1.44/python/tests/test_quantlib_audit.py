"""Unit tests verifying mathematical ground truth for the QuantLib 1.44 audit."""

from __future__ import annotations

import math
import unittest

from quantlib_audit.references import (
    bachelier_asset_digital_call,
    bachelier_cash_digital_call,
    bachelier_gap_call,
    bachelier_put,
    bachelier_vanna,
    bachelier_volga,
    black_volga,
    cir_conditional_variance,
    clayton_copula,
    frank_copula,
    g2_instantaneous_cov,
    student_t_pdf,
)


class TestQuantLibAuditReferences(unittest.TestCase):
    def test_cir_variance_and_g2_cov(self) -> None:
        self.assertAlmostEqual(cir_conditional_variance(0.04, 0.04, 0.5, 0.1, 1.0), 0.000252848, places=8)
        self.assertAlmostEqual(cir_conditional_variance(0.09, 0.04, 0.5, 0.1, 1.0), 0.000491499, places=8)
        v1, cov12, v2 = g2_instantaneous_cov(0.01, 0.03, 0.5)
        self.assertAlmostEqual(v1, 0.0001, places=12)
        self.assertAlmostEqual(cov12, 0.00015, places=12)
        self.assertAlmostEqual(v2, 0.0009, places=12)

    def test_bachelier_put_and_nonvanillas(self) -> None:
        p = bachelier_put(110.0, 100.0, 1.0, 0.95)
        self.assertLess(p, 1e-20)
        self.assertEqual(bachelier_put(110.0, 100.0, 0.0, 0.95), 0.0)
        self.assertAlmostEqual(bachelier_cash_digital_call(100.0, 100.0, 20.0, 10.0, 0.95), 4.75, places=6)
        self.assertAlmostEqual(bachelier_asset_digital_call(100.0, 100.0, 20.0, 0.95), 55.079903, places=5)
        self.assertAlmostEqual(bachelier_gap_call(100.0, 100.0, 110.0, 20.0, 0.95), 2.829903, places=5)

    def test_volga_and_vanna(self) -> None:
        self.assertAlmostEqual(black_volga(110.0, 100.0, 0.20, 0.25, 0.95), 57.08890, places=4)
        self.assertAlmostEqual(black_volga(110.0, 100.0, 0.20, 4.0, 0.95), 6.35306, places=4)
        self.assertAlmostEqual(bachelier_volga(110.0, 100.0, 10.0, 4.0, 0.95), 0.016723, places=5)
        self.assertAlmostEqual(bachelier_vanna(110.0, 100.0, 20.0, 1.0, 0.95), -0.008362, places=5)

    def test_distributions_and_copulas(self) -> None:
        self.assertAlmostEqual(student_t_pdf(0.0, 400.0), 0.39869302, places=7)
        self.assertEqual(clayton_copula(0.01, 0.01, -0.5), 0.0)
        self.assertEqual(clayton_copula(0.01, 0.01, -0.7), 0.0)
        f50 = frank_copula(0.75, 0.75, 50.0)
        self.assertTrue(math.isfinite(f50))
        self.assertGreaterEqual(f50, 0.5)
        self.assertLessEqual(f50, 0.75)


if __name__ == "__main__":
    unittest.main()
