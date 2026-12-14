"""Price the repository's quote books with the local C++ build."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here / "build"), str(here.parent / "swaptions/python")]
import qp_native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="product", required=True)
    swaps = modes.add_parser("swaptions")
    swaps.add_argument("book", type=Path)
    swaps.add_argument("--serial", action="store_true")
    auto = modes.add_parser("autocall")
    auto.add_argument("book", type=Path, nargs="?",
                      default=here.parent / "autocalls/data/static.csv")
    auto.add_argument("--dates", type=int, default=12)
    auto.add_argument("--first-call", type=int, default=4)
    auto.add_argument("--coupon", type=float, default=.014)
    args = parser.parse_args()
    if args.product == "swaptions":
        book = json.loads(args.book.read_text(encoding="utf-8"))
        values = qp_native.swaptions(book, parallel=not args.serial)
        result = {"feasible": values is not None}
        if values is not None:
            result.update(midcurve_bp=values[:2], bermudan_bp=values[2:])
    else:
        with args.book.open(encoding="utf-8-sig", newline="") as fp:
            quotes = [(int(row["date"]), *(float(Fraction(row[k]))
                       for k in ("strike", "bid", "ask"))) for row in csv.DictReader(fp)]
        values = qp_native.autocall(args.dates, args.first_call, args.coupon, quotes)
        result = {"raw_bounds_per_100": values}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
