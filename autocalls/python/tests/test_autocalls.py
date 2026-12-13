"""Unit and regression tests for autocalls_bounds."""

from __future__ import annotations

import itertools
import tempfile
import unittest
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from autocalls_bounds.certificate import build_rational_certificate, verify_certificate
from autocalls_bounds.contracts import build_memory_autocall, build_memoryless_autocall
from autocalls_bounds.market import CallQuote, Market, forward_normalize_quotes, solve_lp
from autocalls_bounds.single_autocall import verify_all_constructions, verify_six_level_example

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TOL = 1.0e-7


class TestCertificate(unittest.TestCase):
    def test_supplied_certificate_exact(self) -> None:
        res = verify_certificate(DATA_DIR / "static.csv", DATA_DIR / "dynamic.csv")
        self.assertEqual(res.static_cost, Q(7396300831, 112500000000))
        self.assertEqual(res.initial_reserve, Q(-7, 100))
        self.assertEqual(res.lower_bound_per_100, Q(112978699169, 1125000000))
        self.assertEqual(res.cash_flow_tests, 1080)
        self.assertEqual(res.nonzero_static_positions, 26)

    def test_tampered_certificate_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            static_text = (DATA_DIR / "static.csv").read_text(encoding="ascii")
            dynamic_lines = (DATA_DIR / "dynamic.csv").read_text(encoding="ascii").splitlines()
            # Perturb the initial reserve slightly downward so cash flow fails.
            header, rest = dynamic_lines[0], dynamic_lines[1:]
            mutated = [header]
            for line in rest:
                parts = line.split(",")
                if parts[0] == "1" and parts[1] == "1" and parts[2] == "1":
                    parts[3] = str(Q(parts[3]) - Q(1, 10**6))
                mutated.append(",".join(parts))
            (tmp_dir / "static.csv").write_text(static_text, encoding="ascii")
            (tmp_dir / "dynamic.csv").write_text("\n".join(mutated) + "\n", encoding="ascii")
            with self.assertRaises(ValueError):
                verify_certificate(tmp_dir / "static.csv", tmp_dir / "dynamic.csv")

    def test_regenerate_and_verify(self) -> None:
        model = build_memoryless_autocall(n_dates=12, step=5, half_spread=0.0001)
        with tempfile.TemporaryDirectory() as tmp:
            bound = build_rational_certificate(model, save_dir=tmp)
            self.assertGreater(bound, Q(10042, 100))
            res = verify_certificate(Path(tmp) / "static.csv", Path(tmp) / "dynamic.csv")
            self.assertEqual(res.lower_bound_per_100, bound)


class TestBoundaryAndStructure(unittest.TestCase):
    def test_local_shadow_reversal(self) -> None:
        x = [1, 2, 4, 5]
        g = [Q(1, 6), Q(1, 4), Q(1, 12), Q(0)]
        h = [Q(1, 4), Q(1, 8), Q(1, 8), Q(0)]
        for u in (g, h):
            self.assertEqual(sum(u), Q(1, 2))
            self.assertEqual(sum(q * p for q, p in zip(x, u)), Q(1))
            self.assertTrue(all(Q(0) <= p <= Q(1, 4) for p in u))
        put = lambda u, k: sum(max(0, k - q) * p for q, p in zip(x, u))
        self.assertTrue(all(put(g, k) <= put(h, k) for k in x))
        wide = lambda u: sum(p * (6 - q) * 10 for q, p in zip(x, u) if q < 3)
        self.assertEqual([20 * put(u, 3) for u in (g, h)], [Q(35, 3), Q(25, 2)])
        self.assertEqual([wide(u) for u in (g, h)], [Q(55, 3), Q(35, 2)])

    def test_pinned_trigger_and_open_endpoint(self) -> None:
        digital = lambda i, s, x: (s, (float(x < 1.0), 0.0), (0.0, 0.0))
        m_pinned = Market([1.0], [(1, 1.0, 0.0, 0.0)], [[1]], digital)
        red = m_pinned.reduce()
        self.assertAlmostEqual(m_pinned.optimize(m_pinned.a).value, 1.0, delta=TOL)
        self.assertAlmostEqual(m_pinned.optimize(m_pinned.a, reduced=red).value, 0.0, delta=TOL)

        m_open = Market([1.0], [], [[1]], digital)
        self.assertAlmostEqual(m_open.optimize(m_open.a).value, 1.0, delta=TOL)
        self.assertFalse(m_open.is_attained(m_open.a, 1.0))

    def test_flat_calendar_digital(self) -> None:
        def crossing(i: int, s: int, x: float):
            return int(s and x < 1.0), (float(i == 2 and s and x > 1.0), 0.0), (0.0, 0.0)

        m = Market([1.0], [(1, 1.0, 0.1, 0.1), (2, 1.0, 0.1, 0.1)], [[1], [1, 0]], crossing)
        red = m.reduce()
        self.assertAlmostEqual(m.optimize(m.a).value, 0.9, delta=TOL)
        self.assertAlmostEqual(m.optimize(m.a, reduced=red).value, 0.0, delta=TOL)

    def test_343_path_comparison(self) -> None:
        X = np.arange(1, 8) / 4.0
        paths = list(itertools.product(X, repeat=3))
        arr = np.array(paths)
        for seed in range(5):
            rng = np.random.default_rng(seed)
            mu = np.eye(7)[3]
            A, b, quotes = [], [], []
            for i in range(3):
                d = rng.uniform(0.1, 0.45, 7)
                d[0] = d[-1] = 0.0
                mu = mu * (1.0 - 2.0 * d) + np.roll(mu * d, 1) + np.roll(mu * d, -1)
                for k in np.arange(2, 15) / 8.0:
                    c = float(mu @ np.maximum(X - k, 0.0))
                    quotes.append((i + 1, float(k), c, c))
                for j, x in enumerate(X):
                    A.append(arr[:, i] == x)
                    b.append(mu[j])
                if i:
                    for prev in itertools.product(X, repeat=i):
                        A.append((arr[:, i] - prev[-1]) * np.all(arr[:, :i] == prev, axis=1))
                        b.append(0.0)

            def rule(i: int, s: int, x: float):
                return (
                    int(s and x < 1.0),
                    (float(s and x >= 0.75), 0.0),
                    (1.0, -1.0) if i == 3 and s and x < 0.75 else (0.0, 0.0),
                )

            model = Market([q[1] for q in quotes], quotes, [[1], [1, 0], [1, 0]], rule)
            red = model.reduce()
            f = []
            for path in paths:
                v, s = 0.0, 1
                for i, x in enumerate(path, 1):
                    s, (a1, b1), (c1, d1) = rule(i, s, float(x))
                    v += 0.04 * (a1 + b1 * x) - c1 - d1 * x
                f.append(v)

            for sign in (-1, 1):
                want = float(-sign * solve_lp(-sign * np.array(f), np.array(A), np.array(b), None, None).fun)
                got = model.optimize(0.04 * model.a - model.b, sign=sign, reduced=red).value
                self.assertAlmostEqual(want, got, delta=TOL)

    def test_paper_reference_1bp(self) -> None:
        model = build_memoryless_autocall(n_dates=12, step=5, half_spread=0.0001)
        self.assertEqual(model.n, 1060)
        lo_c = 100.0 * model.optimize(model.a, sign=-1, ratio=True).value
        hi_c = 100.0 * model.optimize(model.a, sign=1, ratio=True).value
        lo_v = 100.0 * (1.0 + model.optimize(0.014 * model.b - model.a, sign=-1).value)
        hi_v = 100.0 * (1.0 + model.optimize(0.014 * model.b - model.a, sign=1).value)
        self.assertAlmostEqual(lo_c, 0.003587, places=5)
        self.assertAlmostEqual(hi_c, 1.303071, places=5)
        self.assertAlmostEqual(lo_v, 100.425510, places=5)
        self.assertAlmostEqual(hi_v, 110.452773, places=5)

    def test_memory_autocall_duality(self) -> None:
        model = build_memory_autocall(n_dates=6, step=10, half_spread=0.0002)
        for sign in (-1, 1):
            opt = model.optimize(0.02 * model.b - model.a, sign=sign)
            hedge = model.hedge(0.02 * model.b - model.a, sign=sign)
            self.assertAlmostEqual(hedge.cost, sign * opt.value, delta=TOL)

    def test_forward_normalization_knot_inflation(self) -> None:
        quotes = [CallQuote(date=i, strike=1.0, bid=0.05, ask=0.06) for i in range(1, 5)]
        norm_zero, k_zero = forward_normalize_quotes(quotes, [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(k_zero, 1)
        self.assertEqual(len(norm_zero), 4)
        _, k_carry = forward_normalize_quotes(
            quotes,
            [1.01, 1.02, 1.03, 1.04],
            [0.99, 0.98, 0.97, 0.96],
        )
        self.assertEqual(k_carry, 4)

    def test_single_autocall_six_level_and_general_family(self) -> None:
        ex = verify_six_level_example()
        self.assertEqual(ex.note_price, Q(49, 160))
        self.assertEqual(ex.call_prob_cap, Q(9, 40))
        self.assertEqual(ex.support, (Q(0), Q(37, 38), Q(1), Q(3, 2), Q(2), Q(4)))
        cases = verify_all_constructions(max_k=20)
        self.assertEqual(cases, 420)


if __name__ == "__main__":
    unittest.main()
