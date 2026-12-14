"""Save and check one dated, locally held exchange close. No background polling."""

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pandas as pd

from .cboe import TENORS, convert
from .market import session

CBOE = "https://cdn.cboe.com/resources/marking_prices/"
FILES = {
    "regular": "eod_marking_prices_list.csv",
    "late": "eod_marking_prices_late_list.csv",
    "month": "eom_marking_prices_list.csv",
}
YIELDS = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv"
)
LIMIT = 128 * 1024 * 1024


def _read(url):
    """Request only explicitly published files from their HTTPS hosts."""
    req = Request(
        url,
        headers={
            "User-Agent": "spx-vix/0.1 (one manual exchange file)",
            "Cache-Control": "no-cache",
        },
    )
    with urlopen(req, timeout=60) as response:
        final = urlsplit(response.geturl())
        if final.scheme != "https" or final.hostname != urlsplit(url).hostname:
            raise ValueError("Unexpected data host")
        data = response.read(LIMIT + 1)
    if not data or len(data) > LIMIT or b"\x00" in data[:4096]:
        raise ValueError("Empty, binary or oversized source file")
    return data


def _rates(year):
    return YIELDS.format(year=year)


def _files(d, kind):
    if kind not in FILES or d.weekday() > 4:
        raise ValueError("Select a regular, late or month-end close on a weekday")
    sources = {"mark.csv": CBOE + FILES[kind], "rates.csv": _rates(d.year)}
    if d.dayofyear <= 7:
        sources["prior.csv"] = _rates(d.year - 1)
    return sources


def _convert(data, d, kind):
    files = [
        pd.read_csv(io.BytesIO(data[k]), usecols=["Date", *TENORS])
        for k in ("prior.csv", "rates.csv")
        if k in data
    ]
    rates = pd.concat(files, ignore_index=True).to_csv(index=False, lineterminator="\n")
    options, meta = convert(io.BytesIO(data["mark.csv"]), io.StringIO(rates), d, kind == "late")
    encoded = options.to_csv(
        index=False, date_format="%Y-%m-%d", float_format="%.16g", lineterminator="\n"
    )
    return encoded.encode("utf8"), meta


def _hash(data):
    return {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}


def capture(folder, date, kind="regular"):
    """Read once on request. Reject stale clocks before creating the destination."""
    d = session(date)
    dest = Path(folder)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Select a new folder for each capture")
    urls = _files(d, kind)
    data = {name: _read(url) for name, url in urls.items()}
    data["options.csv"], meta = _convert(data, d, kind)
    receipt = dict(
        date=str(d.date()),
        kind=kind,
        retrieved_utc=datetime.now(timezone.utc).isoformat(),
        source=urls,
        summary=meta,
        sha256=_hash(data),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        for name, content in data.items():
            (stage / name).write_bytes(content)
        (stage / "receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return receipt


def check(folder):
    """Re-parse local sources and compare to the saved output and hashes."""
    dest = Path(folder)
    receipt = json.loads((dest / "receipt.json").read_text(encoding="utf-8"))
    d = session(receipt["date"])
    kind = receipt["kind"]
    urls = _files(d, kind)
    if receipt["source"] != urls:
        raise ValueError("Unexpected sources in receipt")
    data = {name: (dest / name).read_bytes() for name in [*urls, "options.csv"]}
    if _hash(data) != receipt["sha256"]:
        raise ArithmeticError("A captured file has changed")
    content, meta = _convert(data, d, kind)
    if content != data["options.csv"] or meta != receipt["summary"]:
        raise ArithmeticError("Decoded panel differs. Check library versions and inputs.")
    return receipt
