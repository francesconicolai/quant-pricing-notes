import json
from dataclasses import replace
from fractions import Fraction

import pandas as pd
import pytest

from spx_vix import cli
from spx_vix.certificate import as_law, joint
from spx_vix.change import FACTORS, explain, interval
from spx_vix.dependence import envelope
from spx_vix.portfolio import Book, Leg, example, stress
from spx_vix.synthetic import ASOF


def later(law):
    w = law.w

    def shift(leg):
        return replace(leg, t=leg.t - 1.0 / 365)

    return replace(
        law,
        w=replace(w, date=w.date + pd.Timedelta(days=1), x=shift(w.x), y=shift(w.y), v=shift(w.v)),
    )


def test_identical_vanillas_move_only_the_dependence_term():
    a = as_law(joint(0))
    b = later(as_law(joint(Fraction(1, 2))))
    book = Book((Leg("VIX_CALL_BELOW", 2, 21, 1.0), Leg("SPX_PUT", -3, 1.06)))
    r = explain(a, b, book)["totals"]
    assert r["probability"] == pytest.approx(0, abs=1.0e-8)
    assert r["vanilla"] == pytest.approx(0, abs=1.0e-8)
    assert r["change"] == pytest.approx(211.38983656, abs=1.0e-5)
    assert r["dependence"] == pytest.approx(r["change"])
    first, last = [envelope(law, book).summary for law in (a, b)]
    limits = interval(first, last, "fixed")
    assert limits["direction"] == "both signs" and limits["reference_feasible"]
    assert limits["high"] == pytest.approx(r["change"], abs=1.0e-5)
    assert limits["low"] == pytest.approx(-r["change"], abs=1.0e-5)


def test_complementary_triggers_cancel_all_joint_exposure():
    a = as_law(joint(Fraction(1, 4)))
    b = later(stress(a, 0.07, 0.2))
    book = Book((Leg("VIX_CALL_BELOW", -7, 21, 1), Leg("VIX_CALL_AT_OR_ABOVE", -7, 21, 1)))
    k = Leg("VIX_CALL", 1, 21)
    r = explain(a, b, book)
    assert r["totals"]["probability"] == pytest.approx(0, abs=1.0e-7)
    assert r["totals"]["dependence"] == pytest.approx(0, abs=1.0e-7)
    assert r["totals"]["vanilla"] == pytest.approx(-7 * (k.unit_pv(b) - k.unit_pv(a)))
    for x in r["legs"]:
        assert x["probability"] != 0
        assert sum(x[k] for k in FACTORS) == pytest.approx(x["change"])


def test_dates_coverage_and_sign_classification():
    a = as_law(joint(0))
    book = Book((Leg("SPX_CALL", 2, 1.0),))
    with pytest.raises(ValueError, match="increasing dates"):
        explain(a, a, book)
    with pytest.raises(ValueError, match="common expiry"):
        explain(a, replace(a, w=replace(a.w, expiry=a.w.expiry + pd.Timedelta(days=1))), book)
    base = dict(currency="USD", low=1.0, high=2.0, reference=1.5, low_witness=1.0, high_witness=2.0)
    later = dict(
        currency="USD", low=3.0, high=4.0, reference=3.5, low_witness=3.0, high_witness=4.0
    )
    assert interval(base, later, "fixed")["direction"] == "positive"
    assert interval(later, base, "fixed")["direction"] == "negative"
    later.update(reference=8.0, reference_within_bands=False)
    assert not interval(base, later, "listed")["reference_feasible"]
    with pytest.raises(ValueError, match="same constraints"):
        interval(base, dict(later, proxy=True), "proxy")
    with pytest.raises(ArithmeticError, match="outside"):
        interval(base, dict(later, reference_within_bands=True), "listed")
    corner = dict(base, low=2.0, low_witness=2.0, reference=2.0)
    assert interval(corner, base, "fixed")["direction"] == "unresolved"


def test_book_cli_separate_closes(tmp_path, raw, capsys):
    x = raw[0]
    d1 = str(ASOF.date())
    d2 = str((ASOF + pd.Timedelta(days=1)).date())
    a, b, h = [tmp_path / x for x in ("a.csv", "b.csv", "book.csv")]
    x[x.date.eq(ASOF)].to_csv(a, index=False)
    x[x.date.eq(pd.Timestamp(d2))].to_csv(b, index=False)
    example().to_csv(h, index=False)
    cmd = ["book", str(b), str(h), "--earlier-options", str(a), "--date", d2, "--json"]
    with pytest.raises(SystemExit):
        cli.main(cmd)
    capsys.readouterr()
    cli.main(cmd + ["--since", d1, "--bounds"])
    r = json.loads(capsys.readouterr().out)["portfolio"]
    result = r["mark_change"]
    assert result["start"] == d1 and result["end"] == d2
    assert result["totals"]["last"] == pytest.approx(r["pv"])
    assert result["intervals"][0]["reference"] == pytest.approx(result["totals"]["change"])
    assert result["totals"]["change"] == pytest.approx(4066.693129, abs=0.2)
    pd.read_csv(a).assign(minute=975).to_csv(a, index=False)
    with pytest.raises(SystemExit):
        cli.main(cmd + ["--since", d1])
    assert "same New York marking time" in capsys.readouterr().err
