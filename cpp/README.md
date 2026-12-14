# C++ pricing and QuantLib 1.44 corrections

The C++20 extension solves pricing bounds with HiGHS. The separate [QuantLib patch](quantlib-1.44.patch) uses C++17 and Boost.Math. The extension works independently of QuantLib.

## Try the local build

From the repository root with Python 3.12 on this Windows machine, run

```powershell
python cpp/price.py autocall
python cpp/price.py swaptions swaptions/data/examples/blocks.json
python cpp/price.py swaptions swaptions/data/examples/repaired.json --serial
python cpp/price.py swaptions swaptions/data/examples/ticket.json
./cpp/build/regression.exe
```

The first command reads [the static call book](../autocalls/data/static.csv). It returns about 100.42551037 to 110.45277326 per 100. The last swaption book is infeasible. The commands use ignored local binaries. Build them as described below on another machine.

## What the bounds mean

* **Autocalls.** `qp_native.autocall(dates, first_call, coupon, quotes, coupon_barrier=.75, call_barrier=1., ki_barrier=.60)` accepts normalized call tuples `(date, strike, bid, ask)` and returns the low and high prices per 100. Dates start at one. The default example pays a 1.4% quarterly coupon without memory, with first call at date 4. The LP merges columns with identical cash flows and transitions, retains the left limit at discontinuities, and includes a separate tail moment. These are raw LP bounds. A tight book may require face reduction to establish attainability. Use the Python implementation for that, memory coupons, hedge construction and exact rational verification.
* **Swaptions.** `qp_native.swaptions(book, parallel=True)` returns midcurve low/high followed by Bermudan low/high in basis points, or `None` for infeasibility. It uses the [existing contract validator](../swaptions/python/swaption_bounds/solver.py) and premium conventions. Make `swaptions/python` importable. Each optimization already tests feasibility. The four solves run independently with one HiGHS thread each. For one remaining accrual, every later payoff is affine in the adjacent bond ratio between consecutive strikes. Splitting the state price over the two endpoints preserves all prices and eliminates interior variables. Longer schedules retain the full bond vectors. The code reprices the curve, quotes and target from the solution. Use Python for the five-leg scanner and witness export.
* **Numerics.** The LPs use floating point. The swaption checks allow 0.00002 bp for reconstructed premiums and target prices and 0.00000002 for bond identities. A tiny reversed interval within tolerance can occur at a point price. The Python and Lean certificates remain separate checks.

## Rebuild

Use a C++ toolchain, CMake, Ninja, Python with development headers, and a HiGHS CMake installation. These commands use PowerShell in a developer shell. Change the paths to match your environment. The example builds HiGHS from a pinned release in a separate directory.

```powershell
python -m pip install numpy scipy pybind11
$deps = Join-Path $env:TEMP "qp-dependencies"
git clone --depth 1 --branch v1.11.0 https://github.com/ERGO-Code/HiGHS "$deps/highs"
cmake -S "$deps/highs" -B "$deps/hb" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF
cmake --build "$deps/hb" --parallel 4
cmake --install "$deps/hb" --prefix "$deps/hi"
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -Dhighs_DIR="$deps/hi/lib/cmake/highs" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
$env:PYTHONPATH = (Resolve-Path cpp/build).Path
python cpp/check.py --benchmark
```

### QuantLib

Use a clean, disposable QuantLib 1.44 source tree with Boost headers available. The patch changes the calculator class layouts. Rebuild the library and every client together. A previously installed QuantLib or Python wheel will continue using its own implementation. The patch includes two test fixture corrections described below. QuantLib's [license](QuantLib-LICENSE.txt) applies to the changes.

```powershell
$src = (Resolve-Path ../QuantLib-1.44-clean).Path
$patch = (Resolve-Path cpp/quantlib-1.44.patch).Path
git -C $src apply --check $patch
git -C $src apply $patch
$qb = Join-Path $env:TEMP "qp-patched-build"
cmake -S $src -B $qb -G Ninja -DCMAKE_BUILD_TYPE=Release -DQL_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_UNITY_BUILD=ON -DCMAKE_UNITY_BUILD_BATCH_SIZE=10
cmake --build $qb --parallel 4
& "$qb/test-suite/quantlib-test-suite.exe" --report_level=short
cmake -S cpp -B cpp/audit/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQP_BOUNDS=OFF -DQP_AUDIT=ON -DQuantLib_DIR="$qb/cmake"
cmake --build cpp/audit/build
ctest --test-dir cpp/audit/build --output-on-failure
Push-Location cpp/audit/build
./regression.exe --benchmark
./audit_grid.exe > patched.csv
Pop-Location
```

Set `Boost_INCLUDE_DIR` when configuring QuantLib if Boost is outside the search path. Set `QP_STATIC_CRT=OFF` for a dynamic MSVC runtime. The grid executable writes `copulas.csv` in its working directory. Run it in a build directory to preserve the original evidence. To reproduce the baseline, configure a second audit build against an unmodified 1.44 build and run `regression --baseline`. This mode skips the extended Poisson and Frank sweeps in both builds. A failure exit code is expected on stock 1.44.

## Results

Medians of three local release runs with MSVC 19.42, Python 3.12.8, NumPy 2.3.4, SciPy 1.17.1 and native HiGHS 1.11.0. The [bound comparisons](results/bounds.txt) include LP assembly and solution with input data already loaded. The reference performs four sequential swaption solves, excluding the scanner and separate feasibility pass. The C++ version uses four concurrent solves. Background test activity and solver versions affect timings. These ratios apply to these inputs and include algorithm and concurrency changes.

| Workload | Reference | C++ | Speedup |
| --- | ---: | ---: | ---: |
| 4-date memoryless autocall | 97.17 ms | 8.11 ms | 11.98× |
| 12-date memoryless autocall | 331.68 ms | 37.49 ms | 8.85× |
| Swaptions, blocks | 4.002 s | 1.949 s | 2.05× |
| Swaptions, repaired | 41.353 s | 1.176 s | 35.18× |
| Turnbull–Wakeman, 1,000 prices with 64 future fixings | 22.60 ms | 14.82 ms | 1.52× |
| Turnbull–Wakeman, 1,000 prices with 256 future fixings | 171.45 ms | 42.83 ms | 4.00× |

The autocall benchmark generates unrounded quotes. The CSV uses rational rounding. Both swaption books matched the reference within 0.00002 bp. The Asian benchmark compares stock and patched C++ on a strike-dependent surface. Prices change because the smile lookup changes. A separate quadratic reference checks the 256-fixing result. The running weighted sum reduces the second-moment calculation from quadratic to linear time.

## Audit coverage and compatibility

[Original failures](results/original.txt) cover all 25 audit IDs and the seasoned Asian examples. The patched build passed those cases and the extended checks in [regression.cpp](regression.cpp). The [patched audit output](results/patched.csv) includes the CIR convergence sequence. All 2,178 valid copula grid rows passed the existing grid diagnostics. The [six disjoint QuantLib test groups](results/quantlib-tests.txt) total 1,570 passing cases and 614,521 passing assertions.

| Finding | Change and interpretation |
| --- | --- |
| R1–R2 | Use Boost's noncentral chi-square CDF and handle coincident maturities analytically. Convert numerical exceptions to QuantLib errors and use the existing Heston fallback mesh when quantile spacing exhausts the probability range. |
| R3–R4 | Evaluate the Feller condition on the candidate vector and use the current rate in CIR diffusion and conditional variance. Handle zero variance explicitly. |
| R5 | Build the recombining tree in the square-root coordinate. Match the conditional rate mean and leading local variance. This approximation requires 4κθ ≥ σ². The five-year bond error falls from 0.00192 at 50 steps to 0.000119 at 800. Check convergence for each application. |
| R6–R8 | Correct G2 loading, use the zero-reversion Hull–White limit and bypass the Bates jump draw at zero intensity. |
| O1–O6 | Preserve option side, include truncated first moments for normal digital and gap payoffs, apply discount and maturity factors to Greeks and handle deterministic and zero-strike limits. |
| O7 | The probability methods return the option's ITM side. This convention changes put results for callers that relied on an upper-tail probability. |
| O8–O9 | Use the positive Black price slope and differentiate both payoff coefficients for digital and gap vanna and volga. |
| M1–M3 | Use log Student density, bracketed Poisson inversion and regularized gamma tails. Extreme parameters still depend on Boost.Math and floating-point range. |
| C1–C5 | Truncate Clayton before exponentiation, evaluate boundaries directly, stabilize Frank and Plackett and reject Marshall–Olkin parameters outside [0,1]. |
| Seasoned Asians | Query the smile at the residual strike in both engines, including Choi correlations and marginals. One remaining fixing gives 3.9827837277 instead of 9.8706325683. Multiple-fixing prices retain the engines' modeling approximations. |

Two cached tests needed revisions. The Bachelier vanna fixture now includes its 0.95 discount factor. Five SABR put volatilities were independently recovered from the original option prices using the Black formula and Brent inversion. The maximum absolute repricing error was below 1e-17. No test tolerance was relaxed.

### Upstream review

A source comparison with [QuantLib 1.45-dev at fd3264d](https://github.com/lballabio/QuantLib/tree/fd3264ddba2fef0ce94270ec89fbd46234910087) found overlapping changes to R1, O4, M1, M2 and the gamma portion of M3. The Poisson CDF still called the earlier incomplete-gamma routine. Both Asian engines still used the contribution strike for variance. The other audited patterns remained visible in that snapshot. Only 1.44 was built and tested. Reconcile each change with current upstream before proposing it for inclusion.
