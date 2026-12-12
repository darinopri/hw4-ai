"""Prompting strategies. Each builder returns a list of chat messages.

Instructions are put into the user turn (Gemma has no separate system role).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

Message = Dict[str, str]
Exemplar = Tuple[str, str]  # (problem statement, assistant reply)

DIRECT_INSTR = (
    "Розв'яжи математичну задачу для 5 класу. Напиши лише відповідь у форматі\n"
    "Відповідь: <число>\n"
    "Без одиниць вимірювання і без пояснень."
)

COT_INSTR = (
    "Розв'яжи математичну задачу для 5 класу. Міркуй крок за кроком, "
    "уважно виконуй обчислення (стовпчиком, якщо числа багатоцифрові). "
    "В кінці напиши окремим рядком:\nВідповідь: <число>\n"
    "Відповідь — лише число без одиниць вимірювання. Звичайний дріб записуй як a/b."
)

POT_INSTR = (
    "Розв'яжи математичну задачу для 5 класу, написавши програму на Python.\n"
    "Правила:\n"
    "- Спершу коротко (1–2 рядки коментарем) поясни, що треба знайти.\n"
    "- Обчислення роби в коді, не в голові. Остаточний результат запиши у змінну answer.\n"
    "- Десяткові дроби задавай як Fraction('2.5'), ділення роби через Fraction, щоб не було похибок.\n"
    "- Округлення до розряду роби за шкільним правилом (5 і більше — вгору), а не функцією round().\n"
    "- Переводячи одиниці, уважно перевір, скільки менших одиниць у більшій.\n"
    "Відповідай лише одним блоком коду ```python ... ```."
)

# Reference facts for `pot2` (prompt v2), added after the error analysis of `pot`/`pot_skill`:
# the model confused 1 t = 10 c with 100 c and used wrong offsets when rounding.
REFERENCE = (
    "\nДовідка:\n"
    "- Маса: 1 т = 10 ц = 1000 кг; 1 ц = 100 кг; 1 кг = 1000 г.\n"
    "- Довжина: 1 км = 1000 м; 1 м = 10 дм = 100 см = 1000 мм; 1 дм = 10 см; 1 см = 10 мм.\n"
    "- Час: 1 доба = 24 год; 1 год = 60 хв; 1 хв = 60 с.\n"
    "- Округлення n до розряду unit (10, 100, 1000, ...): answer = (n + unit // 2) // unit * unit.\n"
    "- Неповна частка: a // b; остача: a % b; НСК(a, b) = a * b // НСД(a, b)."
)
POT2_INSTR = POT_INSTR + REFERENCE

# Hand-written examples for the code strategy. The numbers are made up and are
# not taken from train.csv or test.csv.
POT_EXEMPLARS: List[Exemplar] = [
    ("Округли число 73650 до тисяч.",
     "```python\n# розряд тисяч: unit = 1000 (десятки = 10, сотні = 100, тисячі = 1000)\n"
     "n = 73650\nunit = 1000\nanswer = (n + unit // 2) // unit * unit\n```"),
    ("Обчисли: 4,07 - 1,9",
     "```python\n# віднімання десяткових дробів\nanswer = Fraction('4.07') - Fraction('1.9')\n```"),
    ("Скороти дріб 36/48 повністю. Який знаменник має скорочений дріб?",
     "```python\n# скорочуємо на НСД чисельника і знаменника\n"
     "g = math.gcd(36, 48)\nanswer = 48 // g\n```"),
    ("Запиши неправильний дріб 23/6 мішаним числом. Яка в нього дробова частина?",
     "```python\n# 23 = 3 * 6 + 5: ціла частина 3, дробова частина 5/6 (питають лише дробову)\n"
     "answer = Fraction(23 % 6, 6)\n```"),
    ("Мотузку завдовжки 3 м розрізали на шматки по 25 см. Скільки вийшло шматків?",
     "```python\n# 1 м = 100 см, тому 3 м = 300 см\nlength_cm = 3 * 100\nanswer = length_cm // 25\n```"),
    ("Знайди число, якщо його 30% становлять 21.",
     "```python\n# 30% числа = 21, отже число = 21 * 100 / 30\nanswer = Fraction(21) * 100 / 30\n```"),
]


def _with_examples(instr: str, statement: str, exemplars: Sequence[Exemplar]) -> List[Message]:
    msgs: List[Message] = []
    for i, (q, a) in enumerate(exemplars):
        content = f"{instr}\n\nЗадача: {q}" if i == 0 else f"Задача: {q}"
        msgs += [{"role": "user", "content": content}, {"role": "assistant", "content": a}]
    first = not msgs
    msgs.append({"role": "user", "content": (f"{instr}\n\n" if first else "") + f"Задача: {statement}"})
    return msgs


def direct(statement: str, **_) -> List[Message]:
    return _with_examples(DIRECT_INSTR, statement, [])


def cot(statement: str, **_) -> List[Message]:
    return _with_examples(COT_INSTR, statement, [])


def fewshot_cot(statement: str, exemplars: Optional[Sequence[Tuple[str, str]]] = None, **_) -> List[Message]:
    """CoT with solved problems of the same skill from the training pool.

    exemplars: (statement, answer) pairs; shown as a short reference list.
    """
    ex = exemplars or []
    shots = "\n".join(f"Задача: {q}\nВідповідь: {a}" for q, a in ex)
    instr = COT_INSTR + (f"\n\nПриклади схожих задач з правильними відповідями:\n{shots}" if shots else "")
    return _with_examples(instr, statement, [])


def pot(statement: str, exemplars: Optional[Sequence[Exemplar]] = None, **_) -> List[Message]:
    """Program-of-thought: the model writes Python, we execute it."""
    return _with_examples(POT_INSTR, statement, list(exemplars) if exemplars else POT_EXEMPLARS)


def pot2(statement: str, exemplars: Optional[Sequence[Exemplar]] = None, **_) -> List[Message]:
    """`pot` with the reference facts in the instruction (prompt v2)."""
    return _with_examples(POT2_INSTR, statement, list(exemplars) if exemplars else POT_EXEMPLARS)


def pot_zeroshot(statement: str, **_) -> List[Message]:
    return _with_examples(POT_INSTR, statement, [])


STRATEGIES = {
    "direct": direct,
    "cot": cot,
    "fewshot_cot": fewshot_cot,
    "pot": pot,
    "pot_zeroshot": pot_zeroshot,
    "pot2": pot2,
}
CODE_STRATEGIES = {"pot", "pot_zeroshot", "pot2"}
