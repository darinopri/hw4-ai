import os

import pytest

from hw4 import executor, prompts
from hw4.answers import canonical, extract_answer_text, format_value, parse_number


@pytest.mark.parametrize("raw,statement,expected", [
    ("0.5", "Обчисли: 1 : 2", "1/2"),
    ("463/500", "Обчисли: 926 : 1000", "463/500"),
    ("29.830000000000002", "Обчисли: 2,983 × 10", "29.83"),
    ("3.50", "Обчисли: 1,2 + 2,3", "3.5"),
    ("1 220", "", "1220"),
    ("18/6", "", "3"),
    ("17,70", "Обчисли: 10,2 + 7,5", "17.7"),
    ("9.0", "Обчисли: 5,4 + 3,6", "9"),
])
def test_canonical(raw, statement, expected):
    assert canonical(raw, statement) == expected


@pytest.mark.parametrize("text,expected", [
    ("... отже\nВідповідь: 1 220", "1 220"),
    ("Відповідь: **17,7** км", "17,7"),
    ("Відповідь: 9/10.", "9/10"),
])
def test_extract(text, expected):
    assert extract_answer_text(text) == expected


def test_pot_exemplars_execute():
    for q, a in prompts.POT_EXEMPLARS:
        raw, status = executor.run_code(executor.extract_code(a))
        assert status == "ok" and raw is not None


def test_executor_limits():
    assert executor.run_code("while True: pass", timeout=2)[1] == "timeout"
    assert executor.run_code("raise ValueError")[1] == "error"


@pytest.mark.skipif(not os.environ.get("HW4_DATA"), reason="needs train.csv")
def test_train_answers_roundtrip():
    from hw4 import data
    tr = data.load("train")
    for r in tr.itertuples():
        assert format_value(parse_number(r.answer), r.statement) == r.answer


def test_float_fraction_and_forgotten_answer():
    assert executor.run_code("answer = Fraction(6) * 100 / Fraction(0.6)")[0] == "1000"
    assert executor.run_code("used = 231 + 41\nremaining = 742 - used")[0] == "470"
