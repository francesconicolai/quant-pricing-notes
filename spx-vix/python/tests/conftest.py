import pytest

from spx_vix.history import tape
from spx_vix.market import quotes
from spx_vix.synthetic import ASOF, example


@pytest.fixture(scope="session")
def raw():
    return example()


@pytest.fixture(scope="session")
def panel(raw):
    return quotes(raw[0])


@pytest.fixture(scope="session")
def day(panel):
    return panel.loc[panel.date.eq(ASOF)]


@pytest.fixture(scope="session")
def days(panel, raw):
    return tape(panel, raw[1])


@pytest.fixture(scope="session")
def start(days):
    return next(i for i, x in enumerate(days) if x.date == ASOF)
