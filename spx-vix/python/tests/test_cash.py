from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from spx_vix.cash import (
    audit_moments,
    cost_multiples,
    from_books,
    intersections,
    sensitivity,
    summarize,
)
from spx_vix.evidence import check

DATA = Path(__file__).resolve().parents[2] / "data"


def test_signed_ledger_including_positive_residuals():
    rng = np.random.default_rng(17)
    costs = rng.uniform(1, 15, size=(2, 19))
    gross = rng.normal(2, 40, size=costs.shape)
    net = gross - costs
    rows = []
    for j, mode in enumerate(("Full", "Smile")):
        for d in range(net.shape[1]):
            rows.append(
                dict(mode=mode, date=d, case="base", net_at_end=net[j, d], costs_at_end=costs[j, d])
            )
    books = pd.DataFrame(rows)
    scales = [0, 0.25, 1, 1.5, 3]
    report = from_books(books, scales)
    for entry, s in zip(report["fixed_costs"], scales, strict=True):
        a, b = np.sqrt(((gross - s * costs) ** 2).mean(axis=1))
        assert entry["model"] == pytest.approx(a)
        assert entry["baseline"] == pytest.approx(b)
        assert entry["gain"] == pytest.approx(100 * (1 - a / b))
    for s in report["equal_rms"][0]["equal_rms_at"]:
        a, b = np.sqrt(((gross - s * costs) ** 2).mean(axis=1))
        assert a == pytest.approx(b)
    with pytest.raises(ValueError, match="identical"):
        from_books(books.iloc[1:], scales)
    with pytest.raises(ValueError, match="duplicate"):
        from_books(pd.concat([books, books]), scales)


def test_crossover_handles_equal_linear_and_double_intersections():
    # Absolute values |3-2s| and |2-s| cross at 1 and 5/3.
    def one(g, c):
        return SimpleNamespace(**summarize([g - c], [c]))

    a = one(3, 2)
    assert intersections(a, a) is None
    assert intersections(a, one(2, 1)) == pytest.approx([1, 5 / 3])
    assert intersections(a, one(1, 2)) == pytest.approx([1])
    assert intersections(a, one(0, 0)) == pytest.approx([1.5])
    assert intersections(one(2, 0), one(1, 0)) == []
    assert intersections(one(-1, 1), one(0, 0)) == []
    assert summarize([-1, 0, 2], [1, 2, 0])["downside_rms"] == pytest.approx(1 / np.sqrt(3))
    with pytest.raises(ValueError, match="nonnegative"):
        summarize([1, 2], [1, -1])


@pytest.mark.parametrize("scales", [[-1], [np.inf], [], [np.nan], [1, 1]])
def test_invalid_cost_multiples(scales):
    with pytest.raises(ValueError):
        cost_multiples(scales)


def test_cost_moments_and_misreported_results():
    e = pd.read_csv(DATA / "execution_summary.csv")
    audit_moments(e)
    result = sensitivity(e, [1])
    idx = e.set_index(["sample", "model"])
    for row in result["fixed_costs"]:
        sample, control = row["sample"], row["control"]
        assert row["model"] == pytest.approx(idx.loc[(sample, "full"), "rms"], rel=1.0e-7)
        assert row["baseline"] == pytest.approx(idx.loc[(sample, control), "rms"], rel=1.0e-7)
    assert "etf_exchange" in result["no_cost_moments"]
    bad = e[e.dates.ge(10)].copy()
    for field, value in [
        ("mean_gross_cost", 1e10),
        ("downside_rms", 1e10),
        ("loss_rate", 0.00000091),
        ("cost_rms", np.nan),
    ]:
        edited = bad.copy()
        edited.at[bad.index[0], field] = value
        with pytest.raises(ValueError, match="moment"):
            audit_moments(edited)


def test_earlier_hedge_ranking_changes_with_costs():
    report = check(DATA, samples=["complete_earlier_base"], cost_scales=[0, 1])
    simple = [r for r in report["fixed_costs"] if r["control"] == "smile"]
    assert simple[0]["gain"] < 0 < simple[1]["gain"]
    cross = next(r for r in report["equal_rms"] if r["control"] == "smile")
    assert cross["equal_rms_at"] == pytest.approx([0.49588], abs=1e-5)
    with pytest.raises(ValueError, match="hedge experiment"):
        check(DATA, samples=["single_2025"], cost_scales=[0])
