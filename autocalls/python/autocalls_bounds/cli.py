"""Command-line entry point for verification and paper benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

from .certificate import verify_certificate
from .single_autocall import verify_all_constructions, verify_six_level_example

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def cmd_single_autocall(max_k: int) -> None:
    ex = verify_six_level_example()
    print(f"Six-level example: V = {ex.note_price}, Q(A) <= {ex.call_prob_cap}, support = {ex.support}")
    cases = verify_all_constructions(max_k=max_k)
    print(f"Rational construction and forcing inequalities verified for {cases} pairs (K = 1..{max_k}).")


def cmd_verify(data_dir: Path) -> None:
    res = verify_certificate(data_dir / "static.csv", data_dir / "dynamic.csv")
    print(
        f"Static cost {res.static_cost} reserve {res.initial_reserve} "
        f"nonzero_calls {res.nonzero_static_positions} cash-flow tests {res.cash_flow_tests}"
    )
    print(
        f"Pathwise lower certificate per 100 {res.lower_bound_per_100} "
        f"({float(res.lower_bound_per_100):.12f})"
    )


def cmd_benchmark() -> None:
    import numpy as np

    from .contracts import build_memoryless_autocall

    print("step, halfspread, variables, low coupon %, high coupon %, low/high value per 100")
    for step, spread in [(10, 0.0), (5, 0.0), (5, 0.0001), (5, 0.0005), (2, 0.0)]:
        model = build_memoryless_autocall(n_dates=12, step=step, half_spread=spread)
        vals = []
        for sign in (-1, 1):
            c_res = model.optimize(model.a, sign=sign, ratio=True)
            p_res = model.optimize(0.014 * model.b - model.a, sign=sign)
            model.hedge(model.a - c_res.value * model.b, sign=sign)
            model.hedge(0.014 * model.b - model.a, sign=sign)
            vals.append((100.0 * c_res.value, 100.0 * (1.0 + p_res.value)))
        flat = [round(x, 6) for x in np.array(vals).T.ravel()]
        print(step, spread, model.n, *flat)


def cmd_generate_cert(out_dir: Path) -> None:
    from .certificate import build_rational_certificate
    from .contracts import build_memoryless_autocall

    model = build_memoryless_autocall(n_dates=12, step=5, half_spread=0.0001)
    bound = build_rational_certificate(model, save_dir=out_dir)
    print(f"Generated rational certificate in {out_dir}: {bound} ({float(bound):.12f})")
    cmd_verify(out_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="autocalls-bounds")
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Verify supplied rational certificate (stdlib only)")
    p_verify.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    p_single = sub.add_parser(
        "single-autocall",
        help="Verify six-level example and general K+J+2 lower-bound constructions (stdlib only)",
    )
    p_single.add_argument("--max-k", type=int, default=20)

    sub.add_parser("benchmark", help="Run the paper's numerical LP table")

    p_gen = sub.add_parser("generate-cert", help="Regenerate rational certificate CSVs")
    p_gen.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "verify":
        cmd_verify(args.data_dir)
    elif args.command == "single-autocall":
        cmd_single_autocall(args.max_k)
    elif args.command == "benchmark":
        cmd_benchmark()
    elif args.command == "generate-cert":
        cmd_generate_cert(args.out_dir)


if __name__ == "__main__":
    main()
