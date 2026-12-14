from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spx_vix.evaluation import price_errors
from spx_vix.evidence import check
from spx_vix.liquidity import KEYS, Turnover
from spx_vix.synthetic import ASOF


def series():
    calendar = pd.bdate_range("2025-01-02", periods=12)
    expiry = pd.Timestamp("2025-02-19")
    scored = pd.DataFrame(
        dict(
            asset=["SPX"] * 11 + ["VIX"] * 11,
            strike=np.r_[np.arange(4700, 4810, 10), np.arange(19, 30)],
            right=["P"] * 11 + ["C"] * 11,
            bid=0.95,
            ask=1.05,
        )
    )
    lots = []
    for date in calendar:
        for x in scored.itertuples():
            later = x.asset == "SPX"
            lots.append(
                [date, x.asset, expiry + pd.Timedelta(days=30 * later), x.strike, x.right, 100]
            )
    return calendar, expiry, scored, pd.DataFrame(lots, columns=[*KEYS, "volume"])


def test_ten_days_observed_and_missing_lots():
    days, e, scored, volumes = series()
    now = days[-2]
    volumes.loc[volumes.date > now, "volume"] = 0
    table = Turnover(volumes, days)
    kept, counts = table.filter(scored, now, e, 10)
    assert len(kept) == 22 and counts["status"] == "ok"
    assert table.filter(scored, days[9], e, 10)[1]["status"] == "insufficient_history"
    # Three missing sessions leave an interpolated quartile of 25, or two lots.
    absent = volumes[(volumes.k == 4700) & volumes.date.isin(days[:3])].index
    volumes = volumes.drop(absent)
    vols = Turnover(volumes, days)
    first = vols.capacity(scored, now, e)
    assert first.prior_lots.iloc[0] == 2 and first.observed_lots.iloc[0] == 10
    volumes.loc[volumes.date.eq(now) & volumes.k.eq(19), "volume"] = 99
    vols = Turnover(volumes, days)
    second = vols.capacity(scored, now, e)
    assert second.prior_lots.equals(first.prior_lots)
    kept, counts = vols.filter(scored, now, e, 10)
    assert len(kept) == 20 and set(scored.strike) - set(kept.strike) == {4700, 19}
    scored.loc[scored.strike.eq(20), "ask"] = 1.051
    kept, counts = vols.filter(scored, now, e, 10)
    assert kept.empty and counts["eligible_vix"] == 9 and counts["status"] == "too_few_strikes"


def test_market_keys_and_eligibility_fail_closed():
    days, e, scored, volumes = series()
    now = days[-2]
    with pytest.raises(ValueError):
        Turnover(pd.concat([volumes, volumes]), days)
    with pytest.raises(ValueError):
        Turnover(volumes.assign(volume=-1), days)
    with pytest.raises(ValueError):
        Turnover(volumes, days[::-1])
    tab = Turnover(volumes, days)
    with pytest.raises(ValueError, match="no volume record"):
        tab.capacity(scored.assign(right="C"), now, e)
    with pytest.raises(ValueError, match="25"):
        tab.filter(scored, now, e, 26)
    with pytest.raises(ArithmeticError):
        tab.filter(scored.assign(volume=17), now, e, 2)


def test_panel_volume_eligibility_after_all_five_folds(panel):
    filtered, meta = price_errors(panel, first=ASOF, last=ASOF, liquid_lots=10)
    assert len(meta) == 5 and meta.status.eq("ok").all()
    assert filtered.set_index("asset")["count"].to_dict() == {"SPX": 26, "VIX": 10}
    x = panel.loc[panel.date.eq(ASOF)]
    rejected, meta = price_errors(x, liquid_lots=1)
    assert rejected.empty and meta.status.eq("insufficient_history").all()


def test_liquid_evidence_uses_paired_days():
    report = check(
        Path(__file__).resolve().parents[2] / "data",
        samples=["single_clip10_2025", "blocks_clip10_2025"],
    )
    g = pd.DataFrame(report["pricing_scores"]).set_index(["sample", "asset", "control"])
    for asset, count, gain in [("SPX", 3359, 17.59), ("VIX", 3108, 15.59)]:
        row = g.loc["single_clip10_2025", asset, "linear_iv"]
        assert row.contracts == count and row.gain == pytest.approx(gain, abs=0.01)
        assert row.n == 155 and row.clear
        assert g.loc["single_clip10_2025", asset, "rounded_iv"].clear
        assert not g.loc["blocks_clip10_2025", asset, "linear_iv"].clear
