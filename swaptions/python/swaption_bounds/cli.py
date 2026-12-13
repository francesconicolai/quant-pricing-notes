"""Command-line entry point for swaption verification and numerical LP bounds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from .verifier import DEFAULT_EXACT_TREES, verify_all


def cmd_verify(exact_trees_path: Path) -> None:
    verify_all(exact_trees_path)


def cmd_check_book(book_path: Path, witness: Path | None) -> None:
    from . import solver as sb

    book = json.loads(book_path.read_text(encoding="ascii"))
    out = sb.audit(book, witness is not None)
    payload = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if witness is not None:
        witness.write_text(payload, encoding="ascii")
        print("Saved", witness)
    else:
        print(payload, end="")


def cmd_compare_solvers() -> None:
    from . import solver as sb

    run = sb.linprog
    methods = ("highs-ipm", "highs-ds")
    worst = 0.0
    for name, half, step in [("coarse", 0, 4), ("mid", 0, 2), ("wide", 0.5, 2)]:
        book, _ = sb.blocks(half, step)
        for kind in ("midcurve", "bermudan"):
            for high in (False, True):
                values = []
                for method in methods:
                    def wrapped(*args, **kw):
                        kw["method"] = method
                        return run(*args, **kw)

                    with patch.object(sb, "linprog", wrapped):
                        calc = sb.solve(book, kind, high, True)
                    values.append(calc["value_bp"])
                worst = max(worst, abs(values[0] - values[1]))
                print(name, kind, "high" if high else "low", dict(zip(methods, values)))
    print("Max absolute difference in premium bp", worst)
    if worst >= 1.0e-9:
        raise ArithmeticError(f"Solver difference {worst} >= 1e-9 bp")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="swaption-bounds")
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Run exact rational verification (stdlib only)")
    p_verify.add_argument("--exact-trees", type=Path, default=DEFAULT_EXACT_TREES)

    p_book = sub.add_parser("check-book", help="Analyze a JSON quote book")
    p_book.add_argument("book", type=Path)
    p_book.add_argument("--witness", type=Path, default=None)

    sub.add_parser("compare-solvers", help="Cross-check HiGHS IPM vs dual simplex on all 12 LPs")

    args = parser.parse_args(argv)
    if args.command == "verify":
        cmd_verify(args.exact_trees)
    elif args.command == "check-book":
        cmd_check_book(args.book, args.witness)
    elif args.command == "compare-solvers":
        cmd_compare_solvers()


if __name__ == "__main__":
    main()
