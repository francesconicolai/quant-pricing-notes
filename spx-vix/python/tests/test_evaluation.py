import json
from fractions import Fraction as F

import numpy as np
import pandas as pd
import pytest

from spx_vix import cli, synthetic
from spx_vix.certificate import VAR, R, X, Y, conditional, joint, verify
from spx_vix.evaluation import compare, comparisons, hedge_errors, price_errors, walk_forward


def test_rational_models_hit_both_payoff_extrema():
    for i, x in enumerate(X):
        for w in VAR:
            kernel = conditional(i, w)
            assert min(kernel) > 0
            assert sum(kernel) == 1
            assert sum(p * y for p, y in zip(kernel, Y, strict=True)) == x
            assert sum(p * (i - j) for p, j in zip(kernel, (-1, 0, 2), strict=True)) == w
            assert np.allclose(
                np.log(np.array(Y, float) / float(x)) / np.log(float(R)), np.array([-1, 0, 2]) - i
            )
    ref = joint(0)
    for p in [F(1, 8), F(1, 4), F(3, 8), F(1, 2)]:
        same = joint(p)
        for axes in [(0, 1), (0, 2), (1, 2)]:
            assert np.array_equal(ref.sum(axis=axes), same.sum(axis=axes))
        assert same[0, 1, :].sum() == p
    limits = verify()
    assert limits["low"] == 0.0 and limits["high"] == limits["vanilla"]
    assert limits["high"] == pytest.approx(1.0569491828)
    assert limits["max_dual_gap"] < 1.0e-7
    with pytest.raises(ValueError):
        joint(F(2, 3))


def test_paired_loss_and_threshold():
    x = np.arange(1, 201, dtype=float)
    r = compare(x, 2 * x, 2)
    np.testing.assert_allclose([r["gain"], r["lo"], r["hi"]], 50.0)
    assert r["clear"] and r["wins"] == len(x)
    few = compare(x[:17], 2 * x[:17])
    assert not few["clear"] and few["lo"] is None
    assert compare(x, np.zeros_like(x))["gain"] is None
    with pytest.raises(ValueError):
        compare(x, x[1:])
    with pytest.raises(ValueError):
        compare([1.0], [np.nan])
    with pytest.raises(ValueError, match="unique"):
        comparisons(
            pd.DataFrame(dict(date=["2025-10-16"] * 2, sample=["a"] * 2, asset=["SPX"] * 2))
        )


def test_held_out_aggregation(panel):
    errors, coverage = price_errors(panel, first=synthetic.ASOF, last=synthetic.ASOF)
    assert set(errors.asset) == {"SPX", "VIX"} and len(coverage) == 5
    assert errors["count"].sum() == coverage.scored.sum()
    assert (errors.repaired >= 0).all()
    np.testing.assert_allclose(errors.model, errors.rounded_iv, atol=1.0e-6)


def test_rolling_no_time_leakage(panel):
    pytest.importorskip("catboost")
    cutoff = pd.Timestamp("2025-01-13")
    a, b = walk_forward(panel, cutoff, cutoff, iterations=5)
    assert len(a) == 2 and len(b) == 5
    assert (a.through == pd.Timestamp("2025-01-10")).all()
    assert (b.date > b.through).all()
    with pytest.raises(ValueError, match="earlier"):
        walk_forward(panel, panel.date.min())


def test_fixed_book_aggregate(days, start):
    results, audit = hedge_errors(
        days, [days[start].date], synthetic.SPX, synthetic.VIX, (-30, -120), minimum=8
    )
    assert len(audit) == 4
    tab = comparisons(results.assign(sample="one example"), hedges=True)
    assert tab.n.eq(1).all() and set(tab.control) == {"smile", "matched_smile", "delta"}
    assert not tab.clear.any()
    with pytest.raises(ValueError, match="unique"):
        hedge_errors(days, [days[start].date] * 2, 4800, 23, (-30, -120), minimum=8)


def test_cli_offline_roundtrip(tmp_path, capsys):
    target = tmp_path / "input"
    cli.main(["example", str(target)])
    assert (target / "options.csv").is_file()
    capsys.readouterr()
    args = [str(target / "options.csv")]
    terms = ["--date", "2025-01-27", "--spx", "4800", "--vix", "23", "--json"]
    cli.main(["quote", *args, *terms])
    report = json.loads(capsys.readouterr().out)
    assert len(report["pricing"]["quotes"]) == 2
    assert report["pricing"]["audit"]["total"] == pytest.approx(1.0)
    order_file = tmp_path / "orders.csv"
    risks = [
        *args,
        str(target / "futures.csv"),
        *terms,
        "--minimum",
        "8",
        "--orders",
        str(order_file),
    ]
    cli.main(["replay", *risks])
    report = json.loads(capsys.readouterr().out)
    assert len(report["ledgers"]) == 4
    assert pd.read_csv(order_file).filled.abs().sum() > 0
    original = order_file.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(["hedge", *risks])
    assert original == order_file.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(["example", str(target)])
