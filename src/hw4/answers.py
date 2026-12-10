"""Answer parsing and canonical formatting.

The competition compares answers as strings in a canonical form:
  * integer without separators: 1220
  * decimal with a dot, no trailing zeros: 3.5
  * fraction a/b in lowest terms: 9/10

This module only *formats* a value that the model produced. It never computes
an answer from the problem statement.

Which form to use for a non-integer value is decided by the problem's form,
which is what train.csv shows: if the statement contains decimal numbers
(written with a comma, e.g. "8,586"), the answer is a decimal; otherwise
(integers / fractions only, e.g. "926 : 1000") it is a fraction.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Optional

DECIMAL_IN_TEXT = re.compile(r"\d,\d")
# number: optional sign, digits possibly grouped by spaces/nbsp, optional decimal part,
# or a fraction a/b
_INT = r"(?:\d{1,3}(?:[   ]\d{3})+(?!\d)|\d+)"
_NUM = r"-?" + _INT + r"(?:[.,]\d+)?(?:\s*/\s*" + _INT + r")?"
NUM_RE = re.compile(_NUM)
ANSWER_MARK_RE = re.compile(r"Відповідь\s*[:：]?\s*\**\s*(" + _NUM + ")", re.IGNORECASE)


def statement_uses_decimals(statement: str) -> bool:
    return bool(DECIMAL_IN_TEXT.search(statement or ""))


def to_fraction(value) -> Optional[Fraction]:
    """Convert a model value (int, float, Fraction, Decimal, str) to an exact Fraction."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Decimal):
        return Fraction(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        # floats come from code like 2.983 * 10 -> 29.830000000000002; round away the noise
        return Fraction(Decimal(repr(round(value, 9))))
    if isinstance(value, str):
        return parse_number(value)
    try:  # numpy scalars, sympy numbers, ...
        return to_fraction(float(value)) if not hasattr(value, "p") else Fraction(int(value.p), int(value.q))
    except Exception:
        return None


def parse_number(text: str) -> Optional[Fraction]:
    """Parse '1 220', '17,7', '9/10', '3.50' into a Fraction."""
    if text is None:
        return None
    s = str(text).strip().replace(" ", " ").replace(" ", " ")
    s = s.replace("−", "-").rstrip(".").strip()
    s = s.strip("*$ ")
    if "/" in s:
        a, _, b = s.partition("/")
        fa, fb = parse_number(a), parse_number(b)
        if fa is None or fb in (None, 0):
            return None
        return fa / fb
    s = s.replace(" ", "").replace(",", ".")
    try:
        d = Decimal(s)
        if d.as_tuple().exponent < -9:  # float noise such as 29.830000000000002
            d = d.quantize(Decimal("1e-9"))
        return Fraction(d)
    except (InvalidOperation, ValueError):
        return None


def _is_finite_decimal(fr: Fraction) -> bool:
    d = fr.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def format_value(fr: Optional[Fraction], statement: str = "") -> str:
    """Canonical string for an exact value, using the problem's form for non-integers."""
    if fr is None:
        return "0"
    if fr.denominator == 1:
        return str(fr.numerator)
    if statement_uses_decimals(statement) and _is_finite_decimal(fr):
        s = format(Decimal(fr.numerator) / Decimal(fr.denominator), "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s
    return f"{fr.numerator}/{fr.denominator}"


def canonical(value, statement: str = "") -> str:
    return format_value(to_fraction(value), statement)


def extract_answer_text(text: str) -> Optional[str]:
    """Pull the final number out of a free-text (chain-of-thought) completion."""
    if not text:
        return None
    marks = ANSWER_MARK_RE.findall(text)
    if marks:
        return marks[-1]
    nums = NUM_RE.findall(text)
    return nums[-1] if nums else None


def same(a: str, b: str) -> bool:
    return str(a).strip() == str(b).strip()
