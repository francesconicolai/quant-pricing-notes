from pathlib import Path

import pandas as pd
import pytest

from spx_vix.evidence import audit, check, influence

DATA = Path(__file__).resolve().parents[2] / "data"


def test_published_measurements():
    samples = [
        "single_2025",
        "single_exchange",
        "complete_crisis_base",
        "complete_earlier_base",
        "complete_development_base",
        "complete_offset_base",
    ]
    report = check(DATA, samples=samples)
    price = pd.DataFrame(report["pricing_scores"]).set_index(["sample", "asset", "control"])
    hedge = pd.DataFrame(report["hedge_scores"]).set_index(["sample", "control"])
    for name, asset, total, gain in [
        ("single_2025", "SPX", 63088, 20.1),
        ("single_2025", "VIX", 7987, 15.7),
        ("single_exchange", "SPX", 1291, 20.2),
        ("single_exchange", "VIX", 155, 7.9),
    ]:
        row = price.loc[name, asset, "linear_iv"]
        assert row.contracts == total and row.gain == pytest.approx(gain, abs=0.06)
        assert bool(row.clear) == (name == "single_2025")
    for label, total, gain, match, clear in [
        ("crisis", 100, 26.4, -0.59, True),
        ("earlier", 174, 15.0, -1.78, True),
        ("development", 142, 19.2, 1.21, True),
        ("offset", 141, 6.27, 2.40, False),
    ]:
        name = f"complete_{label}_base"
        row = hedge.loc[name, "smile"]
        assert row.n == total and row.gain == pytest.approx(gain, abs=0.03)
        assert bool(row.clear) == clear
        strong = hedge.loc[name, "matched_smile"]
        assert strong.gain == pytest.approx(match, abs=0.03)
        assert not strong.clear


def test_december_observation_is_separate_and_has_no_interval():
    samples = [
        "single_dec14",
        "blocks_dec14",
        "history_single_dec14",
        "history_blocks_dec14",
        "peers_single_dec14",
        "peers_blocks_dec14",
        "exchange_fit_single_dec14",
        "exchange_fit_blocks_dec14",
        "etf_dec14_short",
        "etf_dec14_small",
        "etf_dec14_insured",
    ]
    report = check(DATA, samples=samples)
    for key in ("pricing_scores", "hedge_scores"):
        for row in report[key]:
            assert row["n"] == 1 and not row["clear"]
            assert pd.isna(row["lo"]) and pd.isna(row["hi"])
    price = pd.DataFrame(report["pricing_scores"]).set_index(["sample", "asset", "control"])
    for asset, count, gain in [("SPX", 450, 8.49), ("VIX", 53, 10.62)]:
        primary = price.loc["single_dec14", asset, "linear_iv"]
        assert primary.contracts == count
        assert primary.gain == pytest.approx(gain, abs=0.01)
        for sample in ("history_single_dec14", "peers_single_dec14", "exchange_fit_single_dec14"):
            other = price.loc[sample, asset, "linear_iv"]
            assert other.contracts == count
            assert other.baseline == pytest.approx(primary.baseline, abs=1e-10)
    assert price.loc["single_dec14", "VIX", "rounded_iv"].gain < 0
    hedge = pd.DataFrame(report["hedge_scores"]).set_index(["sample", "control"])
    for control in ("smile", "matched_smile", "delta"):
        assert hedge.loc["etf_dec14_short", control].gain == pytest.approx(0.0, abs=1e-9)
    assert hedge.loc["etf_dec14_small", "smile"].gain > 0
    assert hedge.loc["etf_dec14_small", "delta"].gain < 0


def test_identical_masks_and_alternative_estimator():
    data = [
        pd.read_csv(DATA / f"{name}.csv")
        for name in ("pricing_errors", "hedge_errors", "execution_summary", "coverage")
    ]
    p = data[0]
    mask = p["sample"].eq("history_single_2025")
    assert mask.sum() == 330
    assert p.loc[mask, "count"].sum() == 70978
    audit(*data)
    index = p.index[mask][0]
    p.loc[index, "same_close"] += 0.01
    with pytest.raises(ValueError, match="different controls"):
        audit(*data)
    p.loc[index, "same_close"] -= 0.01
    p.loc[index, "quadratic_iv"] += 0.01
    with pytest.raises(ValueError, match="different controls"):
        audit(*data)


def test_check_full_sample_before_display():
    with pytest.raises(ValueError, match="Unknown samples"):
        check(DATA, samples=["not_a_test"])


@pytest.mark.parametrize(
    "table,column,message",
    [
        (0, "count", "Invalid fields"),
        (0, "model_inside", "inside rate"),
        (0, "linear_iv_outside", "pricing distance"),
        (1, "smile", "RMS"),
        (2, "mean_fees", "costs"),
        (2, "missed", "fills"),
        (3, "missing", "starts"),
    ],
)
def test_detect_inconsistent_reports(table, column, message):
    data = [
        pd.read_csv(DATA / f"{name}.csv")
        for name in ("pricing_errors", "hedge_errors", "execution_summary", "coverage")
    ]
    data[table].loc[0, column] = -1 if column == "count" else 10**8
    with pytest.raises(ValueError, match=message):
        audit(*data)


def test_peers_and_hedge_concentration():
    report = check(
        DATA, samples=["peers_single_2025", "diversified_modern_simultaneous"], with_influence=True
    )
    bands = pd.DataFrame(report["quote_bands"]).set_index(["asset", "model"])
    assert bands.loc["VIX", "model"].inside > bands.loc["VIX", "linear_iv"].inside
    assert 0 < bands.loc["SPX", "model"].distance < bands.loc["SPX", "model"].mae
    p = pd.DataFrame(report["pricing_scores"]).set_index(["asset", "control"])
    assert p.loc["VIX", "linear_iv"].gain == pytest.approx(6.83, abs=0.01)
    assert p.loc["SPX", "linear_iv"].gain == pytest.approx(16.93, abs=0.01)
    h = pd.DataFrame(report["hedge_influence"]).set_index("control")
    assert h.loc["smile"].largest_date == "2020-03-04"
    assert h.loc["smile"].largest_share == pytest.approx(0.806, abs=0.001)
    assert h.loc["smile"].gain_without == pytest.approx(15.53, abs=0.01)
    assert h.loc["smile"].min_gain > 9
    assert h.loc["matched_smile"].max_gain < 0


def test_influence_uses_dates_and_handles_zero_denominators():
    scores = [dict(sample="a", control="smile")]
    frame = pd.DataFrame(
        dict(
            date=["2024-01-02", "2024-01-01", "2024-01-03"],
            sample="a",
            full=[1e18, 2, 2],
            smile=[1e18, 4, 4],
        )
    )
    r = influence(frame, scores, hedge=True)[0]
    assert r["model_without"] == 2 and r["gain_without"] == 50
    assert r["undefined"] == 0
    frame["smile"] = [1.0, 0.0, 0.0]
    r = influence(frame, scores, hedge=True)[0]
    assert r["undefined"] == 1 and r["gain_without"] is None
    frame["smile"] = 0.0
    r = influence(frame, scores, hedge=True)[0]
    assert r["undefined"] == 3 and r["min_gain"] is None and r["max_date"] is None
    assert influence(frame.head(1), scores, hedge=True) == []
    price = frame.rename(columns={"full": "model", "smile": "linear_iv"}).assign(asset="VIX")
    price["model"] = [4, 4, 1]
    price["linear_iv"] = [2, 3, 1]
    r = influence(price, [dict(sample="a", asset="VIX", control="linear_iv")])[0]
    assert r["largest_date"] == "2024-01-01"
    assert r["model_without"] == 2.5
    assert r["gain_without"] == pytest.approx(100 * (1 - 5 / 3))
