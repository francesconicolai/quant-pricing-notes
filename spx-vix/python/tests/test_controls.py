"""Compare the extended batch to direct independent ledger calls."""

import pandas as pd
import pytest

from spx_vix import synthetic
from spx_vix.backtest import CASES, STUDY_CASES, STUDY_RULES, History, evaluate, starts
from spx_vix.ledger import simulate
from spx_vix.protection import POLICIES, Protection


def test_controls(raw, panel):
    history = History(panel, synthetic.deliveries(raw[1]))
    indices = starts(history, synthetic.ASOF)
    policy = POLICIES["protected"]
    rows, coverage = evaluate(
        history, indices, cases=STUDY_CASES, warmup=10, minimum=8, policy=policy, controls=True
    )
    assert coverage.status.tolist() == ["ok"] * 6
    assert set(rows["mode"]) == set(STUDY_RULES)
    assert len(rows) == 36 and rows.put.nunique() == rows.call.nunique() == 1
    for name in ("requested", "filled", "contingent", "cover", "extra"):
        assert (rows[name] >= 0).all()
    assert (rows.filled >= rows.cover + rows.contingent).all()
    assert rows.loc[rows.case.isin(["late", "simultaneous"]), "extra"].eq(0).all()
    four, _ = evaluate(history, indices, cases=tuple(CASES), warmup=10, minimum=8, policy=policy)
    compare = rows[rows.case.isin(CASES) & rows["mode"].isin(four["mode"])]
    pd.testing.assert_frame_equal(four, compare.reset_index(drop=True))
    days, put, call = history.window(indices[0], 10)
    for case, label, mode, strategy in [
        ("base", "Cost smile", "Matched smile", POLICIES["reactive"]),
        ("base", "Historical", "Full", POLICIES["reactive"]),
        ("extra_tick", "Cost smile", "Matched smile", Protection(weight=0, ticks=2)),
        ("simultaneous", "Historical", "Full", None),
    ]:
        replay = simulate(days, 10, put, call, minimum=8, mode=mode, policy=strategy)
        r = rows[(rows.case == case) & (rows["mode"] == label)].iloc[0]
        assert r.net_at_end == pytest.approx(replay.summary["net_at_end"])
        assert r.filled == replay.summary["filled"]
        assert r.extra == pytest.approx(sum(x.get("slippage", 0.0) for x in replay.orders))


def test_no_mixed_experiments(raw, panel):
    history = History(panel, synthetic.deliveries(raw[1]))
    indices = starts(history, synthetic.ASOF)
    with pytest.raises(ValueError, match="protected"):
        evaluate(history, indices, controls=True)
    with pytest.raises(ValueError, match="parameters"):
        evaluate(history, indices, cases=("extra_tick",))
