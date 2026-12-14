import pytest

from spx_vix import synthetic
from spx_vix.backtest import History, contracts, evaluate, starts


def test_scheduled_books_and_missing_outcomes(raw, panel):
    f = synthetic.deliveries(raw[1])
    history = History(panel, f)
    indices = starts(history, synthetic.ASOF)
    assert len(indices) == 1
    rows, checks = evaluate(history, indices, cases=("base", "late"), minimum=8, warmup=10)
    assert checks.status.eq("ok").all()
    assert len(rows) == 8 and rows.put.nunique() == 1 and rows.call.nunique() == 1
    assert rows.groupby("case").net_at_end.size().eq(4).all()
    corrupt = f[~((f.asset == "VX") & (f.date == history.calendar[indices[0] + 1]))]
    rows, status = evaluate(History(panel, corrupt), indices, minimum=8, warmup=10)
    assert rows.empty and status.status.iat[0] == "unavailable"
    assert "Missing delivery" in status.reason.iat[0]


def test_calendar_and_duplicates(raw, panel):
    f = synthetic.deliveries(raw[1])
    with pytest.raises(ValueError, match="calendars differ"):
        History(panel, f.loc[f.date.ne(synthetic.ASOF)])
    with pytest.raises(ValueError, match="Duplicate"):
        contracts(f.loc[[*f.index, 0]])
    with pytest.raises(ValueError, match="Starts"):
        starts(History(panel, f), synthetic.ASOF, step=2)
