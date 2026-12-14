"""Try to leak hidden information into a same-close estimator."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from spx_vix import cli, synthetic
from spx_vix.engine import fit, request, value
from spx_vix.evaluation import price_errors
from spx_vix.market import quotes
from spx_vix.peers import train


@pytest.fixture(scope="module")
def cross_section(raw):
    return synthetic.peer_example(*raw)


@pytest.mark.parametrize("width", [1, 3])
def test_no_access_to_either_expiry(cross_section, width):
    q = quotes(cross_section)
    model = train(q, run=width)
    altered = cross_section.copy()
    target = altered.exdate.isin([synthetic.EXPIRY, synthetic.TERMINAL])
    altered.loc[target, ["Cbid", "Pbid", "Cask", "Pask"]] *= 1.6
    altered.loc[target, ["Cvolume", "Pvolume"]] = 0
    other = train(quotes(altered), run=width)
    assert model.details() == other.details()
    assert len(model.models["SPX"].expiries) == len(model.models["VIX"].expiries) == 2
    assert model.models["SPX"].weights.sum() <= 1.0000001
    for m in model.models.values():
        assert m.rows > 24 and not (set(m.expiries) & set(model.pair))
    ask = request(q, spx=[4800], vix=[23])
    for item in (ask.v, ask.y):
        np.testing.assert_allclose(model.estimate(item), other.estimate(item), atol=1e-10)
    with pytest.raises(ValueError, match="different"):
        fit(ask, replace(model, date=model.date + pd.Timedelta(days=1)))
    with pytest.raises(ValueError, match="calibration"):
        v = replace(model.models["VIX"], expiries=(synthetic.EXPIRY,))
        fit(ask, replace(model, models={"VIX": v}))
    with pytest.raises(ValueError, match="Choose either"):
        price_errors(q, models=model, peers=True)


def test_quote_without_the_hidden_rows(cross_section):
    data = cross_section
    q = quotes(data)
    kept = ~(
        (data.exdate == synthetic.EXPIRY) & data.k.eq(23)
        | (data.exdate == synthetic.TERMINAL) & data.k.eq(4800)
    )
    visible = quotes(data[kept])
    a, b = [value(x, spx=[4800], vix=[23], models=train(x)) for x in (q, visible)]
    assert a.prices.scored.all() and b.prices.withheld_mid.isna().all()
    cols = [
        "model",
        "rounded_iv",
        "quadratic_iv",
        "pchip_iv",
        "rounded_cubic",
        "linear_iv",
        "forward",
    ]
    np.testing.assert_allclose(a.prices[cols], b.prices[cols], atol=1e-8)
    assert "other_expiries" in a.solver
    assert (abs(a.prices.model - a.prices.standalone) < 1e-6).all()


def test_peer_coverage(cross_section):
    daily, covered = price_errors(quotes(cross_section), peers=True, run=3)
    assert len(covered) == 5 and len(daily) == 2
    assert covered.spx_examples.min() >= 24 and covered.vix_examples.min() >= 24
    assert covered.spx_examples.nunique() == covered.vix_examples.nunique() == 1
    for label in ("model", "linear_iv", "rounded_iv", "rounded_cubic"):
        assert daily[label + "_inside"].between(0, 1).all()
        assert daily[label + "_outside"].between(0, daily[label]).all()


def test_fail_closed_on_missing_or_mixed_market(day, cross_section):
    with pytest.raises(ValueError, match="two other SPX"):
        train(day)
    with pytest.raises(ValueError):
        train(day, run=2)
    q = quotes(cross_section)
    q.loc[q.index[0], "minute"] = 975
    with pytest.raises(ValueError, match="clock"):
        train(q)
    with pytest.raises(ValueError):
        train(pd.concat([day, day.assign(date=day.date + pd.Timedelta(days=1))]))


def test_command(tmp_path, capsys, cross_section):
    import json

    path = tmp_path / "quotes.csv"
    cross_section.to_csv(path, index=False)
    cli.main(["quote", str(path), "--date", "2025-01-27", "--peers", "--spx", "4800", "--json"])
    report = json.loads(capsys.readouterr().out)["pricing"]
    assert set(report["solver"]["other_expiries"]) == {"SPX"}
    assert len(report["quotes"]) == 1
