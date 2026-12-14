"""Command-line entry point for seasoned Asian option checks."""

from __future__ import annotations

import argparse
from fractions import Fraction as Q

from .models import (
    black_call,
    choi_two_fixing_integral,
    sharp_atm_overcharge,
    smooth_smile_density_factor,
    tw_asian_call,
    wti_static_threshold,
)


def cmd_check() -> None:
    # 1. Minimal two-fixing example: 50% vol at strike 50, 20% at strike 100.
    def smile(_i: int, strike: float) -> float:
        return (0.50 if abs(strike - 50.0) < 1e-9 else 0.20) ** 2

    v_bug = tw_asian_call([100.0], smile, m=2, strike=100.0, past_sum=100.0, use_buggy_lookup=True)
    v_exact = tw_asian_call([100.0], smile, m=2, strike=100.0, past_sum=100.0, use_buggy_lookup=False)
    over_pct = 100.0 * (v_bug / v_exact - 1.0)
    print(f"Two-fixing example: buggy={v_bug:.6f}, exact={v_exact:.6f}, overvaluation={over_pct:.2f}%")

    # 2. Theorem 2 sharp ATM overcharge at alpha = 1/2.
    over_half = sharp_atm_overcharge(0.5)
    print(f"Sharp ATM overcharge (alpha=1/2): {100.0 * over_half:.4f}% of residual forward")

    # 3. Smooth smile density factor check.
    min_fac = min(smooth_smile_density_factor(u / 10.0)[1] for u in range(-80, 81))
    print(f"Smooth smile min density factor on [-8, 8]: {min_fac:.6f} (> 0.8)")

    # 4. Choi two-fixing synthetic example (Appendix E).
    rho = 1.0 / (2.0 ** 0.5)
    c_hi = choi_two_fixing_integral(100.0, 100.0, 0.30 * (0.5 ** 0.5), 0.30, rho, 240.0, m=3)
    c_lo = choi_two_fixing_integral(100.0, 100.0, 0.18 * (0.5 ** 0.5), 0.18, rho, 240.0, m=3)
    cover = (black_call(100.0, 120.0, 0.18 * (0.5 ** 0.5)) + black_call(100.0, 120.0, 0.18)) / 3.0
    print(f"Choi two-fixing (K=100 vs K=120): {c_hi:.6f} vs {c_lo:.6f} (vanilla cover {cover:.6f})")

    # 5. WTI threshold at 3.94% 1-day ACT/360 SOFR.
    d_sofr = Q(1) / (Q(1) + Q(394, 10000) / Q(360))
    credit_pair = Q(35) * (Q(1) - d_sofr) * Q(1000)
    print(f"WTI threshold h < {float(wti_static_threshold(d_sofr)):.6f} $/bbl (pair credit ${float(credit_pair):.2f})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="asian-seasoning")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Run all paper numerical verifications")
    args = parser.parse_args(argv)
    if args.command == "check":
        cmd_check()


if __name__ == "__main__":
    main()
