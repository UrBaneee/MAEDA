from decimal import Decimal

import pytest

from maeda_v2 import numeric_score as ns


@pytest.mark.parametrize("answer,value", [
    ("1234.5", "1234.5"), (" -1,234.50 ", "-1234.50"), ("1e3", "1E+3")])
def test_numbers(answer, value):
    assert ns.parse_number(answer) == Decimal(value)


@pytest.mark.parametrize("answer", ["", "about 5", "$5", "5%", "12,34", "nan", "inf", "5 units"])
def test_not_numbers(answer):
    assert ns.parse_number(answer) is None


def test_rounding_modes():
    assert ns.rounded(Decimal("2.125"), 2, "half_even") == Decimal("2.12")
    assert ns.rounded(Decimal("2.125"), 2, "half_up") == Decimal("2.13")


def check(answer, reference=1000.004, x=0.001, decimals=2, **kw):
    return ns.correct(answer, reference, relative=x, decimals=decimals, mode="half_even", **kw)


def test_relative_tolerance_and_the_rounding_floor():
    assert check("1001.00") and check("999") and not check("1001.01") and not check("998.99")
    assert check("1000.005", x=0) and not check("1000.006", x=0)  # half a unit of the last place
    assert check("0.14", reference=0.136, x=0.001) and not check("0.15", reference=0.136, x=0.001)


def test_counts_are_exact():
    assert check("5", reference=5, x=0.5, decimals=0, count=True)
    assert not check("5.4", reference=5, x=0.5, decimals=0, count=True)
    assert not check("x", reference=5, decimals=0, count=True)
