"""Do not delete a crisis book just because a held option loses its usable IV."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from spx_vix import synthetic as syn
from spx_vix.backtest import History
from spx_vix.execution import Limits, lagged, menu
from spx_vix.history import pnl, shocks, tape
from spx_vix.ledger import execute, movement, simulate
from spx_vix.market import quotes
from spx_vix.protection import Protection


def test_inconsistent_put_mark_survives_without_execution(raw, start):
    q, f = raw
    opts = q.copy()
    day = sorted(q.date.unique())[start + 1]
    # Deep ITM put with midpoint below intrinsic. The original cash mark
    # remains known even though a Black implied volatility does not exist.
    match = opts.date.eq(day) & opts.ticker.eq("SPX") & opts.k.eq(5250)
    assert match.sum() == 1
    opts.loc[match, ["Pbid", "Pask", "Pvolume"]] = [10.0, 12.0, 100000]
    tape_days = tape(quotes(opts), f)
    present = tape_days[start + 1]
    key = ("SPX", syn.TERMINAL, 5250.0)
    obs = present.get(key)
    assert obs.mark_only and obs.mid == 11.0 and np.isfinite(obs.iv)
    assert obs.capacity(Limits()) == replace(obs, volume=1e6).capacity(Limits()) == 0
    client = present.client(syn.SPX, syn.VIX)
    held = {key: 5}
    post, fills = execute(present, day, {key: -5}, held, client, (-30, -120), Limits(), True)
    assert post == held and fills[0]["filled"] == 0 and fills[0]["mark_only"]
    assert movement(tape_days[start], present, held, 1) == pytest.approx(
        500 * (11 - tape_days[start].get(key).mid)
    )
    fr, _ = menu(tape_days, start + 1, client, held, Limits(), True)
    assert key not in fr.active and key in [x.key for x in fr.legs]
    paths = shocks(tape_days, start + 1, 8)
    full, smile = pnl(present, paths, [key])
    assert np.isfinite(full).all() and np.isfinite(smile).all()
    # Mark changes alone must never become a forecast of an instant jump to fair value.
    other = replace(present, records={**present.records, key: replace(obs, mid=2.0)})
    np.testing.assert_allclose(pnl(other, paths, [key]), [full, smile])


def test_extreme_client_spread_and_missing_cash(raw, start):
    q, f = raw
    day = sorted(q.date.unique())[start + 1]
    opts = q.copy()
    one = opts.date.eq(day) & opts.ticker.eq("VIX") & opts.k.eq(syn.VIX)
    opts.loc[one, ["Cbid", "Cask"]] = [0.01, 5.01]
    days = tape(quotes(opts), f)
    book = simulate(days, start, syn.SPX, syn.VIX, minimum=8, policy=Protection())
    assert book.summary["mark_only_observations"] > 0
    assert any("VIX" in name for name in book.dates[1]["mark_only"])
    opts.loc[one, ["Cbid", "Cask"]] = 0.0
    with pytest.raises(ValueError, match="Missing usable mark"):
        simulate(tape(quotes(opts), f), start, syn.SPX, syn.VIX, minimum=8, policy=Protection())


@pytest.mark.parametrize("missing", [3, 5, 6])
def test_short_listing_history_conservative_volume(raw, start, missing):
    q, f = raw
    u = q.copy()
    listed = syn.deliveries(f)
    days = sorted(q.date.unique())
    cutoff = days[start - 10 + missing]
    before = u.date.lt(cutoff) & u.ticker.isin(["SPX", "VIX"])
    u.loc[before, "exdate"] += pd.Timedelta(days=28)
    listed.loc[listed.date.lt(cutoff) & listed.asset.eq("VX"), "expiry"] += pd.Timedelta(days=28)
    h = History(quotes(u), listed)
    if missing > 5:
        with pytest.raises(ValueError, match="Fewer than five"):
            h.window(start, warmup=10)
        return
    tape_days, put, call = h.window(start, warmup=10)
    client = tape_days[10].client(put, call)
    v = lagged(tape_days, 10, client)
    assert np.all(v[:missing] == 0.0)
    assert all(a.e == syn.EXPIRY for a in tape_days[missing:])
