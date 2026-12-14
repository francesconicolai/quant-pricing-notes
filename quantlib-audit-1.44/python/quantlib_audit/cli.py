"""Command-line check for the QuantLib 1.44 audit mathematical references."""

from __future__ import annotations

import argparse

from .references import (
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


def cmd_check() -> None:
    print(f"R4 CIR Var(x=0.04): {cir_conditional_variance(0.04, 0.04, 0.5, 0.1, 1.0):.9f}")
    print(f"R4 CIR Var(x=0.09): {cir_conditional_variance(0.09, 0.04, 0.5, 0.1, 1.0):.9f}")
    print(f"R6 G2 cov(0.01,0.03,0.5): {g2_instantaneous_cov(0.01, 0.03, 0.5)}")
    print(f"O1 Bachelier put (s=1): {bachelier_put(110, 100, 1.0, 0.95):.3e}")
    print(f"O2 Bachelier cash/asset/gap: {bachelier_cash_digital_call(100,100,20,10,0.95):.6f}, "
          f"{bachelier_asset_digital_call(100,100,20,0.95):.6f}, "
          f"{bachelier_gap_call(100,100,110,20,0.95):.6f}")
    print(f"O3 Black volga (T=0.25, 4): {black_volga(110,100,0.20,0.25,0.95):.5f}, {black_volga(110,100,0.20,4.0,0.95):.5f}")
    print(f"O3 Bachelier volga (T=4): {bachelier_volga(110,100,10.0,4.0,0.95):.6f}")
    print(f"O4 Bachelier vanna: {bachelier_vanna(110,100,20.0,1.0,0.95):.6f}")
    print(f"M1 Student-t pdf(0, nu=400): {student_t_pdf(0.0, 400.0):.8f}")
    print(f"C1 Clayton(0.01, 0.01, -0.5): {clayton_copula(0.01, 0.01, -0.5)}")
    print(f"C3 Frank(0.75, 0.75, 50): {frank_copula(0.75, 0.75, 50.0):.8f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="quantlib-audit")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Print verified reference values for headline findings")
    args = parser.parse_args(argv)
    if args.command == "check":
        cmd_check()


if __name__ == "__main__":
    main()
