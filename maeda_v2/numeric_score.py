"""The numeric comparison of `eventbench2.question_spec/1` (handoff appendix CC.2).

R is the reference rounded by the spec's `rounding`; A is the answer as given:
`|A - R| <= max(x * |R|, 0.5 * 10**-decimals)`; a count needs A == R. The value
of x is not chosen here.
"""
from __future__ import annotations

import re
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

_MODES = {"half_even": ROUND_HALF_EVEN, "half_up": ROUND_HALF_UP}
# One number, optionally with thousands separators. Units, currency signs and
# words are not stripped: the question asks for the number.
_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?")


def parse_number(answer: str) -> Decimal | None:
    text = answer.strip()
    return Decimal(text.replace(",", "")) if _NUMBER.fullmatch(text) else None


def rounded(value, decimals: int, mode: str) -> Decimal:
    exact = value if isinstance(value, Decimal) else Decimal(repr(float(value)))
    return exact.quantize(Decimal(1).scaleb(-decimals), rounding=_MODES[mode])


def correct(answer: str, reference, *, relative: float, decimals: int, mode: str,
            count: bool = False) -> bool:
    given = parse_number(answer)
    if given is None:
        return False
    truth = rounded(reference, decimals, mode)
    if count:
        return given == truth
    allowed = max(Decimal(str(relative)) * abs(truth), Decimal(5).scaleb(-decimals - 1))
    return abs(given - truth) <= allowed
