"""A staged decision may depend on executed options, never same-day futures volume."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from spx_vix import cli, synthetic, tickets
from spx_vix.protection import POLICIES


@pytest.fixture
def opening(days, start, tmp_path):
    t = days[: start + 1]
    args = tickets.Instructions(
        str(synthetic.ASOF.date()),
        4800.0,
        23.0,
        -30,
        -120,
        "protected",
        "Full",
        5,
        8,
        25,
        1.0,
        1.0,
        False,
        0.0,
        {},
    )
    order = tickets.propose(t, args)
    folder = tmp_path / "orders"
    digest = order.stage(t, folder)
    rec, _ = tickets.load(folder)
    assert rec["decision"] == digest
    blank = pd.read_csv(folder / "option_requests.csv")
    assert len(blank) > 1
    return t, order, rec, blank


def test_tickets_equal_ledger_with_rationing(opening):
    days, order, rec, blank = opening
    day = days[-1]
    # Force some options to have no volume. Futures have enough for the request.
    zero = set(blank.name.iloc[::2])
    last = replace(
        day,
        records={
            key: replace(x, volume=0 if x.name in zero else 1e8) for key, x in day.records.items()
        },
    )
    altered = [*days[:-1], last]
    policy = POLICIES["protected"]
    t = order.terms
    held, orders = policy.enter(
        altered,
        len(days) - 1,
        order.decision,
        order.held,
        order.client,
        t.qty,
        t.limits,
        t.minimum,
        t.mode,
    )
    report = blank.copy()
    for i, row in report.iterrows():
        r = next(item for item in orders if item["name"] == row["name"])
        report.loc[i, "filled"] = r["filled"]
        if r["filled"]:
            report.loc[i, "price"] = r["mark"] + (r["spread"] + r["impact"]) / (100 * r["filled"])
        report.loc[i, "fee"] = r["fee"]
    answer = tickets.respond(days, rec, report)
    assert answer == tickets.respond(altered, rec, report)
    assert answer["contingent"] and answer["source"] == "reported"
    for x in answer["futures"]:
        pos = sum(v for k, v in held.items() if day.get(k).name == x["name"])
        assert x["proposed"] == pos and abs(x["order"]) <= x["cap"]
    assert (answer["future_cost"] + answer["option_cost"]) == pytest.approx(
        sum(r["spread"] + r["fee"] + r["impact"] for r in orders)
    )
    assert len(answer["scenarios"]) == 3


def test_fill_extremes_and_reported_cash(opening):
    days, order, rec, blank = opening
    r = tickets.respond(days, rec, fraction=1.0)
    assert not r["contingent"] and r["source"] == "hypothetical"
    assert all(x["order"] == x["provisional"] for x in r["futures"])
    assert r["scenarios"][-1]["rms"] == pytest.approx(order.decision.risk["hedged_rms"])
    empty = tickets.respond(days, rec, fraction=0.0)
    assert empty["contingent"] and empty["option_cost"] == 0 and not empty["current"]
    report = blank.assign(filled=blank.requested, fee=1.0)
    lookup = {x.name: x.mid for x in days[-1].records.values()}
    report["price"] = report.name.map(lookup) - 0.01 * np.sign(report.filled)
    actual = tickets.respond(days, rec, report.sample(frac=1, random_state=2))
    assert actual["option_cost"] == pytest.approx(len(blank) - report.filled.abs().sum())
    assert actual["futures"] == r["futures"]


def test_no_substituted_orders_or_history(opening):
    days, order, rec, blank = opening
    valid = blank.assign(filled=0, fee=0, price=0)
    for invalid in (
        blank,
        valid.iloc[:-1],
        pd.concat([valid, valid.iloc[[0]]]),
        valid.assign(date="2010-05-07"),
        valid.assign(requested=2 * valid.requested),
        valid.assign(filled=-valid.requested),
        valid.assign(filled=valid.requested * 2),
        valid.assign(filled=0.2),
        valid.assign(fee=1),
        valid.assign(price=1),
        valid.assign(decision="other"),
        valid.assign(filled=valid.requested, price=np.inf),
    ):
        with pytest.raises(ValueError):
            tickets.respond(days, rec, invalid)
    changed = [replace(days[0], rate=days[0].rate + 0.001), *days[1:]]
    with pytest.raises(ValueError, match="changed"):
        tickets.respond(changed, rec, valid)
    with pytest.raises(ValueError, match="changed"):
        tickets.respond(days, dict(rec, orders={}), valid)
    with pytest.raises(ValueError):
        tickets.respond(days, rec, valid, 0.3)
    with pytest.raises(ValueError):
        tickets.respond(days, rec, fraction=1.01)


def test_inventory_control(opening, tmp_path):
    days, order, rec, blank = opening
    name = blank.name.iat[0]
    positions = tickets.positions(pd.DataFrame({"name": [name], "lots": [3]}))
    revise = tickets.propose(days, replace(order.terms, holdings=positions, paid=420))
    assert list(revise.held.values()) == [3]
    assert revise.receipt(days)["decision"] != rec["decision"]
    with pytest.raises(ValueError):
        tickets.positions(pd.DataFrame({"name": [name, name], "lots": [3, 2]}))
    for bad in (
        {name: 0},
        {name: -1},
        {name: 1000},
        {"other": 2},
        {days[-1].get(order.client[0]).name: 2},
    ):
        with pytest.raises(ValueError):
            tickets.propose(days, replace(order.terms, holdings=bad))
    with pytest.raises(ValueError):
        tickets.propose(days, replace(order.terms, paid=-1))
    with pytest.raises(FileExistsError):
        order.stage(days, tmp_path / "orders")
    path = tmp_path / "orders/decision.json"
    raw = json.loads(path.read_text())
    raw["terms"]["horizon"] = 1
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="receipt"):
        tickets.load(path.parent)


def test_cli_advance(tmp_path, capsys):
    folder = tmp_path / "market"
    plans = tmp_path / "stage"
    cli.main(["example", str(folder)])
    args = [str(folder / "options.csv"), str(folder / "futures.csv")]
    capsys.readouterr()
    cli.main(
        [
            "hedge",
            *args,
            "--policy",
            "impact",
            "--date",
            "2025-01-27",
            "--spx",
            "4800",
            "--vix",
            "23",
            "--minimum",
            "8",
            "--stage",
            str(plans),
            "--json",
        ]
    )
    r = json.loads(capsys.readouterr().out)
    cli.main(["after-fills", *args, str(plans), "--fraction", "0.4", "--json"])
    response = json.loads(capsys.readouterr().out)["response"]
    assert r["receipt"] == response["decision"] and response["contingent"]
    form = pd.read_csv(plans / "option_requests.csv").assign(filled=0, price=0, fee=0)
    form.to_csv(tmp_path / "fills.csv", index=False)
    cli.main(["after-fills", *args, str(plans), "--fills", str(tmp_path / "fills.csv"), "--json"])
    assert json.loads(capsys.readouterr().out)["response"]["source"] == "reported"
