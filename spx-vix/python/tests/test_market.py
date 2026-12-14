import numpy as np
import pandas as pd
import pytest

from spx_vix import cboe, synthetic
from spx_vix.engine import fit, hide, request, value
from spx_vix.learning import Models, train
from spx_vix.market import expiry_pair, quotes, session
from spx_vix.transport import audit


def test_pair_and_clock(panel):
    day = panel[panel.date.eq(synthetic.ASOF)]
    e, u = expiry_pair(day)
    assert e == synthetic.EXPIRY and (u - e).days == 30
    req = request(day, e, [4800], [23])
    assert req.w.x.t == req.w.v.t
    assert (req.w.y.t - req.w.x.t) * 365 == pytest.approx(30.0)
    assert req.v.obs.df == pytest.approx(np.exp(-synthetic.RATE * req.v.obs.t))
    assert 4800 not in req.y.obs.k and 23 not in req.v.obs.k
    assert "SPXW" in req.w.x.sources
    with pytest.raises(ValueError, match="one quote session"):
        request(panel)


def test_hidden_prices_and_volume_never_enter_fit(day):
    before = request(day, None, [4800, 4850], [23])
    edit = day.copy()
    target = (edit.ticker.eq("VIX") & edit.k.eq(23)) | (
        edit.ticker.eq("SPX") & edit.k.isin([4800, 4850])
    )
    for cp in "CP":
        edit.loc[target, cp + "bid"] = 10.0
        edit.loc[target, cp + "ask"] = 900.0
        edit.loc[target, cp + "volume"] = 10**8
    after = request(quotes(edit), None, [4800, 4850], [23])
    absent = request(day[~target], None, [4800, 4850], [23])
    for other in (after, absent):
        for a, b in zip([before.v, before.y], [other.v, other.y], strict=True):
            assert a.obs.f == b.obs.f
            pd.testing.assert_frame_equal(a.x, b.x)
        for a, b in zip(before.w.legs, other.w.legs, strict=True):
            np.testing.assert_array_equal(a.bid, b.bid)
    a, b = fit(before), fit(after)
    np.testing.assert_allclose(a.law.p, b.law.p, atol=1e-12)
    assert not b.prices.scored.any()


def test_early_bracket_with_hidden_late_pair(day):
    no_high = day[~day.exdate.eq(synthetic.LATER)]
    a = request(no_high, None, [4800], [23])
    b = request(no_high[~(no_high.ticker.eq("SPX") & no_high.k.eq(4800))], None, [4800], [23])
    np.testing.assert_allclose(a.w.x.mid, b.w.x.mid)
    assert "SPX " in a.w.x.sources


@pytest.mark.parametrize("run", [1, 3])
def test_disjoint_masks(day, run):
    seen = set()
    for fold in range(5):
        req, outer = hide(day, synthetic.EXPIRY, fold, run)
        assert outer >= 0
        for m in (req.v, req.y):
            pairs = {(m.obs.kind, k) for k in m.request.k}
            assert not pairs & seen
            seen.update(pairs)
            assert not np.intersect1d(m.request.k, m.obs.k).size


def test_joint_and_reference(day):
    a = value(day, spx=[4800], vix=[23])
    b = value(day, spx=[4800], vix=[23], fast=False)
    assert a.method == "structured23"
    assert b.method.startswith("fixed")
    for r in [a, b]:
        assert audit(r.law)["log_l1"] < 1e-6
        assert r.law.p.min() >= 0
        p = r.prices
        np.testing.assert_allclose(p.model, p.standalone, atol=1e-6)
        discounts = p.asset.map({"SPX": r.law.w.y.df, "VIX": r.law.w.v.df})
        np.testing.assert_allclose(p.call - p.put, discounts * (p.forward - p.strike), atol=1e-8)
        assert (p.high >= p.low).all()
        assert np.isfinite(p.forward_delta).all()
        assert (p.forward_gamma > 0).all()
    np.testing.assert_allclose(a.prices.model, b.prices.model, atol=1e-6)
    np.testing.assert_allclose(
        a.summary()["hybrid"]["premium"], b.summary()["hybrid"]["premium"], atol=5e-5
    )


def test_unobserved_strike_is_payoff_not_score(day):
    r = value(day, spx=[4813.75], vix=[23.25])
    assert not r.prices.scored.any()
    assert r.prices.withheld_mid.isna().all()
    assert r.prices.model.gt(0).all()


@pytest.mark.parametrize("k", [[-1], [np.nan], [4800, 4800], [1], [99000]])
def test_unsupported_strikes(day, k):
    with pytest.raises(ValueError):
        request(day, spx=k)


@pytest.mark.parametrize(
    "change", ["volume", "cross", "duplicate", "rate", "ticker", "clock", "expiry", "spot"]
)
def test_invalid_market(raw, change):
    q = raw[0].iloc[:10].copy()
    idx = q.index[0]
    if change == "duplicate":
        q = pd.concat([q, q])
    else:
        name, v = {
            "volume": ("Pvolume", -1),
            "cross": ("Pbid", 1.0e7),
            "rate": ("rate", 8.0),
            "ticker": ("ticker", "OTHER"),
            "clock": ("minute", 945),
            "expiry": ("exdate", q.date.iat[0]),
            "spot": ("spot", np.nan),
        }[change]
        q.loc[idx, name] = v
    with pytest.raises(ValueError):
        quotes(q)
    with pytest.raises(ValueError):
        session("2025-02-18 12:18:00")


@pytest.mark.parametrize("block", [False, True])
def test_time_cutoff_and_saved_weights(tmp_path, panel, day, block):
    pytest.importorskip("catboost")
    models = train(panel, "2025-01-10", block, iterations=12)
    assert min(models.examples.values()) >= 20
    dest = tmp_path / "weights"
    models.save(dest)
    loaded = Models.load(dest)
    for m in (request(day, spx=[4800], vix=[23]).v, request(day, spx=[4800], vix=[23]).y):
        np.testing.assert_allclose(loaded.estimate(m), models.estimate(m))
    with pytest.raises(FileExistsError):
        models.save(dest)
    with pytest.raises(ValueError, match="overlap"):
        value(panel[panel.date.eq(models.through)], spx=[4800], vix=[23], models=loaded)
    (dest / "VIX_0.cbm").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Altered"):
        Models.load(dest)


def mock_mark(day):
    marker = day.ticker.str.pad(6, side="right") + day.exdate.dt.strftime("%y%m%d")
    result = pd.DataFrame(
        dict(
            root=day.ticker,
            expiry=day.exdate,
            strike=day.k,
            underlying_symbol="^" + day.ticker.str[:3],
            call_underlying_value=day.spot,
        )
    )
    for cp, right in cboe.SIDES:
        result[right + "_message_time"] = "2025-01-27T20:59:46Z"
        result[right + "_last_disseminated_market_bid"] = day[cp + "bid"]
        result[right + "_last_disseminated_market_ask"] = day[cp + "ask"]
        result[right + "_osi_identifier"] = (
            marker + cp + (day.k * 1000).astype(int).astype(str).str.zfill(8)
        )
        result[right + "_indicative_price"] = 123456789.0
    return result


def test_exchange_conversion_ignores_indicative_and_future_rates(day, tmp_path):
    a, b = tmp_path / "book.csv", tmp_path / "curve.csv"
    table = mock_mark(day)
    table.to_csv(a, index=False)
    pd.DataFrame(
        [["01/24/2025", *([4.0] * 5)], ["01/27/2025", *([10.0] * 5)]],
        columns=["Date", *cboe.TENORS],
    ).to_csv(b, index=False)
    clean, meta = cboe.convert(a, b, synthetic.ASOF)
    assert meta["rate_date"] == "2025-01-24"
    assert meta["turnover_available"] is False
    assert (clean.Cvolume == 0).all() and (clean.Pvolume == 0).all()
    np.testing.assert_allclose(clean.rate, 2 * np.log1p(0.02))
    np.testing.assert_allclose(clean.Cbid, day.Cbid)
    with pytest.raises(ValueError, match="clock"):
        cboe.convert(a, b, synthetic.ASOF, True)
    table.loc[table.index[0], "put_osi_identifier"] = "bad-id"
    table.to_csv(a, index=False)
    with pytest.raises(ValueError, match="identifier"):
        cboe.convert(a, b, synthetic.ASOF)


def test_snapshot_roundtrip_and_stale_rejection(tmp_path, day, monkeypatch):
    from spx_vix import snapshot

    body = mock_mark(day).to_csv(index=False).encode()
    rates = (
        pd.DataFrame([["01/24/2025", *([4.0] * 5)]], columns=["Date", *cboe.TENORS])
        .to_csv(index=False)
        .encode()
    )
    calls = []

    def source(url):
        calls.append(url)
        return body if "cboe" in url else rates

    monkeypatch.setattr(snapshot, "_read", source)
    path = tmp_path / "local" / "run"
    r = snapshot.capture(path, "2025-01-27")
    assert len(calls) == 2 and r == snapshot.check(path)
    assert len(calls) == 2 and r["summary"]["turnover_available"] is False
    with pytest.raises(FileExistsError):
        snapshot.capture(path, "2025-01-27")
    assert len(calls) == 2
    with pytest.raises(ValueError):
        snapshot.capture(path.parent / "wrong", "2025-01-28")
    assert not (path.parent / "wrong").exists()
    (path / "options.csv").write_text("bad")
    with pytest.raises(ArithmeticError, match="changed"):
        snapshot.check(path)


def test_capture_year_boundary():
    from spx_vix.snapshot import _files

    assert "prior.csv" in _files(pd.Timestamp("2025-01-02"), "regular")
    with pytest.raises(ValueError):
        _files(pd.Timestamp("2025-01-04"), "month")
