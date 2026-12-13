"""Unit and regression tests for swaption_bounds."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from swaption_bounds import solver as sb
from swaption_bounds import verifier as vf

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class TestSwaptionVerification(unittest.TestCase):
    def test_exact_rational_suite(self) -> None:
        # Verifies same-expiry 3.50208 bp, all threshold events (19.6 vs 9.8 bp),
        # five-leg ticket, and all 12 exact rational tree + dual certificates.
        vf.verify_all(DATA_DIR / "outputs" / "exact_trees.json")

    def test_ticket_and_forward_pv_equivalence(self) -> None:
        ticket = json.loads((DATA_DIR / "examples" / "ticket.json").read_text(encoding="ascii"))
        forward = json.loads((DATA_DIR / "examples" / "forward.json").read_text(encoding="ascii"))
        out_t = sb.audit(ticket)
        out_f = sb.audit(forward)
        self.assertFalse(out_t["feasible"])
        self.assertFalse(out_f["feasible"])
        self.assertAlmostEqual(out_t["five_leg"]["credit_bp"], 4.9665384158, places=6)
        self.assertAlmostEqual(
            out_t["five_leg"]["credit_bp"],
            out_f["five_leg"]["credit_bp"],
            places=9,
        )

    def test_blocks_bermudan_and_midcurve_bounds(self) -> None:
        book = json.loads((DATA_DIR / "examples" / "blocks.json").read_text(encoding="ascii"))
        out = sb.audit(book)
        self.assertTrue(out["feasible"])
        self.assertAlmostEqual(out["midcurve"]["low"]["value_bp"], 5.8870071936, places=5)
        self.assertAlmostEqual(out["midcurve"]["high"]["value_bp"], 23.7372458141, places=5)
        self.assertAlmostEqual(out["bermudan"]["low"]["value_bp"], 52.3251571725, places=5)
        self.assertAlmostEqual(out["bermudan"]["high"]["value_bp"], 70.1753957930, places=5)

    def test_repaired_book_feasible(self) -> None:
        repaired = json.loads((DATA_DIR / "examples" / "repaired.json").read_text(encoding="ascii"))
        out = sb.audit(repaired)
        self.assertTrue(out["feasible"])
        self.assertFalse(out["five_leg"]["positive"])


if __name__ == "__main__":
    unittest.main()
