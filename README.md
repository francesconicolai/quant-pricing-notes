# quant-pricing-notes

A teaching project where we check the pricing of a few financial products mainly for fun.

**Disclaimer.** This repository is for educational and exploratory purposes only. I take absolutely no responsibility for anyone using these notes, scripts, patches, or proofs for trading, risk management, valuation, or any other purpose. Use at your own risk.

Each subdirectory picks a concrete derivative or library routine, derives the model-free bounds or exact identities in a short note, reproduces the numbers in Python, and formalizes the core algebra and inequalities in Lean 4.

## What is inside

The product folders share a few conventions.

- `paper/` contains a LaTeX note and compiled PDF where available. The SPX and VIX guide lives in its README.
- `data/` contains the synthetic quote books, audit tables, or exact rational certificates.
- `python/` contains a self-contained Python package and unit tests.
- `lean/` contains Lean 4 proofs of the key theorems and algebraic invariants.

## Products

| Directory | What we show | Python | Lean 4 |
| --- | --- | --- | --- |
| [`autocalls/`](autocalls/README.md) | Model-free bounds for autocalls from finitely many call quotes, the sharp $K + J + 2$ common-support bound, and an exact rational lower hedge (`100.42551` per `100`) | `autocalls_bounds` (11 tests) | Core theorems + executable verifier |
| [`swaptions/`](swaptions/README.md) | When three valid swaption smiles ($S$, $L$, $F$) cannot coexist in any positive-bond model, a five-option `4.97 bp` arbitrage ticket, and sharp Bermudan bounds (`52.33` to `70.18 bp`) | `swaption_bounds` (4 tests) | Numeraire identities, five-leg hedge, counterexamples |
| [`asian-seasoning/`](asian-seasoning/README.md) | Why two QuantLib 1.44 Asian engines overprice a seasoned call by `147.83%`, when a shifted smile still passes static checks, sharp error caps, a WTI strip threshold, and four related bounds | `asian_seasoning` (6 tests) | Rebooking, vanilla hedge, WTI threshold, SOFR collar, FX cut |
| [`quantlib-audit-1.44/`](quantlib-audit-1.44/README.md) | 25 numerical and mathematical bugs in QuantLib 1.44 (14 high-priority, including negative CIR bond puts, Bachelier puts flipping into calls, and volga off by $1/\sqrt{T}$) | `quantlib_audit` (4 tests) | Violated no-arbitrage and covariance invariants |
| [`spx-vix/`](spx-vix/README.md) | Valuing a VIX call with an SPX trigger. After a ten-lot turnover screen, missing-quote errors on 155 historical dates fall 17.6% for SPX and 15.6% for VIX vs linear IV. Costs can reverse the hedge ranking. | `spx_vix` | Two joint laws with matching smiles and different trigger prices |

## C++ implementations

See [the C++ guide](cpp/README.md) for the QuantLib 1.44 patch, regression tests, and native autocall and swaption pricing commands. The original audit tables below the product folders describe the unpatched library.

## Quick start

```bash
# Autocalls
cd autocalls/python
python -m autocalls_bounds.cli verify
python -m autocalls_bounds.cli single-autocall
python -m unittest discover -s tests -v
cd ../lean && lake build && lake exe verify-cert ../data/static.csv ../data/dynamic.csv

# Swaptions
cd ../../swaptions/python
python -m swaption_bounds.cli verify
python -m unittest discover -s tests -v
cd ../lean && lake build

# Seasoned Asians
cd ../../asian-seasoning/python
python -m asian_seasoning.cli check
python -m unittest discover -s tests -v
cd ../lean && lake build

# QuantLib 1.44 audit
cd ../../quantlib-audit-1.44/python
python -m quantlib_audit.cli check
python -m unittest discover -s tests -v
cd ../lean && lake build

# Joint SPX and VIX pricing and risk
cd ../../spx-vix/python
python -m pip install ".[test]"
python -m spx_vix.cli verify
python -m spx_vix.cli demo --policy protected --market-bounds both
python -m pytest -q
cd ../lean && lake build
```
