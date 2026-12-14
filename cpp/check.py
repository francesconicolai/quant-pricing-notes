"""Compare the native bounds to the paper and optionally time both solvers."""
from pathlib import Path
import json
import sys
from statistics import median
from time import perf_counter

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / name / "python") for name in ("swaptions", "autocalls")]
import numpy as np
from autocalls_bounds.contracts import build_memoryless_autocall
from swaption_bounds import solver
import qp_native

def compare(name, native, reference, expected=None):
    def run(fn):
        times = []
        for _ in range(3 if "--benchmark" in sys.argv else 1):
            start = perf_counter()
            values = fn()
            times.append(perf_counter() - start)
        return values, median(times)
    result, elapsed = run(native)
    if expected is None or "--benchmark" in sys.argv:
        ref, baseline = run(reference)
        if expected is not None:
            np.testing.assert_allclose(ref, expected, atol=2e-5, rtol=0)
        expected = ref
        print(f"{name} Python {baseline:.5f}s, speedup {baseline/elapsed:.2f}x")
    np.testing.assert_allclose(result, expected, atol=2e-5, rtol=0)
    print(f"{name} native {elapsed:.5f}s {result}", flush=True)

def read(name):
    return json.loads((root / f"swaptions/data/examples/{name}.json").read_text())

def original(book):
    # Same four bounds. Exclude the Python scanner and separate feasibility pass.
    return [solver.solve(book, product, high)["value_bp"]
            for product in ("midcurve", "bermudan") for high in (False, True)]

def check_autocall(dates, first, coupon):
    def market():
        return build_memoryless_autocall(n_dates=dates, first_call=first, half_spread=.0001)
    template = market()
    quotes = [(q.date, q.strike, q.bid, q.ask) for q in template.quotes]
    def reference():
        m = type(template)(template.K, quotes, template.states, template.rule)
        return [100*(1+m.optimize(coupon*m.b-m.a, sign=s).value) for s in (-1, 1)]
    compare(f"autocall-{dates}", lambda: qp_native.autocall(dates,first,coupon,quotes), reference)

if __name__ == "__main__":
    for name in ("ticket", "forward"):
        if qp_native.swaptions(read(name)) is not None:
            raise AssertionError(f"{name} unexpectedly feasible")
    check_autocall(4, 2, .01)
    check_autocall(12, 4, .014)
    for name, expected in [("blocks", [5.88700719, 23.73724581, 52.32515717, 70.17539579]),
                           ("repaired", [19.6, 19.6, 68.6, 68.6])]:
        book = read(name)
        compare(name, lambda: qp_native.swaptions(book), lambda: original(book), expected)
    for book in (solver.example_book(True, .1, 200), solver.blocks(.5, 4)[0]):
        np.testing.assert_allclose(qp_native.swaptions(book, parallel=False),
                                   original(book), atol=2e-5, rtol=0)
    try:
        qp_native.autocall(4, 2, .01, [(1, .75, .30, .20)])
    except ValueError:
        pass
    else:
        raise AssertionError("Crossed quote accepted")
