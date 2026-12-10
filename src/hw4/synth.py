"""Our own generator of synthetic grade-5 problems with exact answers.

Used only to build *training* data (allowed and encouraged by the rules).
The templates follow the problem types seen in train.csv; numbers are random.
Answers are computed here only to filter teacher solutions; at test time the
model solves every problem itself.

    python -m hw4.synth --n-per-skill 150 --out synth.csv
"""
from __future__ import annotations

import argparse
import math
import random
from fractions import Fraction as F
from typing import Callable, Dict, List, Tuple

import pandas as pd

from .answers import format_value

R = random.Random()


def ri(a, b):
    return R.randint(a, b)


def dec(x: F) -> str:
    """Fraction with finite decimal expansion -> Ukrainian decimal string '2,75'."""
    s = format_value(x, "1,1")
    return s.replace(".", ",")


def plural(n: int, forms: Tuple[str, str, str]) -> str:
    n = abs(n)
    if n % 10 == 1 and n % 100 != 11:
        return forms[0]
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return forms[1]
    return forms[2]


Gen = Callable[[], Tuple[str, F]]
GENS: Dict[str, Gen] = {}


def gen(skill):
    def deco(f):
        GENS[skill] = f
        return f
    return deco


# ---------- natural numbers ----------
@gen("N-ADD-MULTI")
def _():
    k = R.choice([3, 3, 4, 4, 5, 6])
    a, b = ri(10 ** (k - 1), 10 ** k - 1), ri(10 ** (k - 2), 10 ** k - 1)
    return f"Обчисли: {a} + {b}", F(a + b)


@gen("N-SUB-MULTI")
def _():
    k = R.choice([3, 3, 4, 4, 5, 6])
    a = ri(10 ** (k - 1), 10 ** k - 1)
    b = ri(10 ** (k - 2), a)
    return f"Обчисли: {a} - {b}", F(a - b)


@gen("N-MUL-MULTI")
def _():
    a, b = ri(12, 999), R.choice([ri(2, 9), ri(11, 99)])
    return f"Обчисли: {a} × {b}", F(a * b)


@gen("N-DIV-MULTI")
def _():
    d = R.choice([ri(2, 9)] * 3 + [ri(11, 25)])
    q = ri(12, 9999)
    return f"Обчисли: {q * d} : {d}", F(q)


@gen("N-DIVREM")
def _():
    d, n = ri(2, 12), ri(20, 400)
    if R.random() < 0.5:
        return f"Знайди остачу від ділення {n} на {d}.", F(n % d)
    return f"Знайди неповну частку від ділення {n} на {d}.", F(n // d)


@gen("N-DIVTEST")
def _():
    d = R.choice([2, 3, 5, 9, 10])
    nums = [ri(100, 999) for _ in range(8)]
    return f"Скільки з чисел {', '.join(map(str, nums))} діляться на {d}?", F(sum(x % d == 0 for x in nums))


@gen("N-ROUND")
def _():
    place, unit = R.choice([("десятків", 10), ("сотень", 100), ("тисяч", 1000)])
    n = ri(unit * 2, 999999)
    if R.random() < 0.25:  # exactly-half cases
        n = n // unit * unit + unit // 2
    return f"Округли число {n} до {place}.", F((n + unit // 2) // unit * unit)


@gen("N-ORDER")
def _():
    b, c = ri(2, 20), ri(2, 12)
    if R.random() < 0.5:
        a = ri(10, 200)
        return f"Обчисли: {a} + {b} × {c}", F(a + b * c)
    a = ri(b * c, b * c + 200)
    return f"Обчисли: {a} - {b} × {c}", F(a - b * c)


@gen("N-POWER")
def _():
    e = R.choice([2, 2, 3, 3, 4, 5])
    base = {2: ri(2, 20), 3: ri(2, 10), 4: ri(2, 5), 5: ri(2, 4)}[e]
    sup = {2: "²", 3: "³", 4: "⁴", 5: "⁵"}[e]
    v = base ** e
    k = R.random()
    if k < 0.3:
        return f"Обчисли: {base}{sup}", F(v)
    c = ri(1, 30)
    if k < 0.7 or c > v:
        return f"Обчисли: {base}{sup} + {c}", F(v + c)
    return f"Обчисли: {base}{sup} - {c}", F(v - c)


@gen("N-GCD")
def _():
    g = ri(2, 30)
    a, b = ri(1, 9), ri(1, 9)
    while math.gcd(a, b) != 1 or a == b:
        a, b = ri(1, 9), ri(1, 9)
    return f"Знайди найбільший спільний дільник чисел {a * g} і {b * g}.", F(g)


@gen("N-LCM")
def _():
    a, b = ri(2, 70), ri(2, 70)
    while a == b:
        b = ri(2, 70)
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", F(a * b // math.gcd(a, b))


# ---------- decimals ----------
def rdec(lo, hi, places):
    return F(ri(lo * 10 ** places, hi * 10 ** places), 10 ** places)


@gen("D-ADD")
def _():
    a, b = rdec(1, 30, R.choice([1, 1, 2])), rdec(1, 30, R.choice([1, 2]))
    return f"Обчисли: {dec(a)} + {dec(b)}", a + b


@gen("D-SUB")
def _():
    a, b = rdec(2, 40, R.choice([1, 2])), rdec(1, 30, R.choice([1, 2]))
    if b > a:
        a, b = b, a
    if a == b:
        a += F(1, 10)
    return f"Обчисли: {dec(a)} - {dec(b)}", a - b


@gen("D-MUL10")
def _():
    m = R.choice([10, 100, 1000])
    if R.random() < 0.15:  # integer divided by 10^k -> answer is a fraction
        n = ri(11, 999)
        return f"Обчисли: {n} : {m}", F(n, m)
    x = rdec(0, 999, R.choice([1, 2, 3]))
    if x == int(x):
        x += F(1, 10)
    if R.random() < 0.5:
        return f"Обчисли: {dec(x)} × {m}", x * m
    return f"Обчисли: {dec(x)} : {m}", x / m


# ---------- equations ----------
@gen("EQ-ADD-SUB")
def _():
    x, a = ri(1, 600), ri(1, 600)
    form = R.randrange(4)
    if form == 0:
        return f"Розв'яжи рівняння: x + {a} = {x + a}", F(x)
    if form == 1:
        return f"Розв'яжи рівняння: {a} + x = {x + a}", F(x)
    if form == 2:
        return f"Розв'яжи рівняння: x - {a} = {x}", F(x + a)
    return f"Розв'яжи рівняння: {x + a} - x = {a}", F(x)


@gen("EQ-MUL")
def _():
    x, a = ri(2, 60), ri(2, 20)
    form = R.randrange(4)
    if form == 0:
        return f"Розв'яжи рівняння: x × {a} = {x * a}", F(x)
    if form == 1:
        return f"Розв'яжи рівняння: {a} × x = {x * a}", F(x)
    if form == 2:
        return f"Розв'яжи рівняння: x : {a} = {x}", F(x * a)
    return f"Розв'яжи рівняння: {x * a} : x = {a}", F(x)


# ---------- fractions ----------
@gen("F-REDUCE")
def _():
    g = ri(2, 25)
    a, b = ri(1, 9), ri(2, 12)
    while math.gcd(a, b) != 1 or a >= b:
        a, b = ri(1, 9), ri(2, 12)
    n, d = a * g, b * g
    form = R.randrange(3)
    if form == 0:
        return f"Скороти дріб {n}/{d} повністю. Який чисельник має скорочений дріб?", F(a)
    if form == 1:
        return f"Скороти дріб {n}/{d} повністю. Який знаменник має скорочений дріб?", F(b)
    return f"На яке найбільше число можна скоротити дріб {n}/{d}?", F(g)


@gen("F-MIXED")
def _():
    d = ri(2, 12)
    n = ri(d + 1, d * 15)
    while n % d == 0:
        n = ri(d + 1, d * 15)
    if R.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {n}/{d}.", F(n // d)
    return f"Запиши неправильний дріб {n}/{d} мішаним числом. Яка в нього дробова частина?", F(n % d, d)


# ---------- geometry ----------
UNITS = ["мм", "см", "дм", "м", "км"]


@gen("G-AREA")
def _():
    s, u = ri(2, 30), R.choice(UNITS)
    if R.random() < 0.6:
        return f"Площа квадрата дорівнює {s * s} {u}². Знайди довжину сторони.", F(s)
    a, b = ri(2, 40), ri(2, 40)
    return f"Площа прямокутника дорівнює {a * b} {u}², а одна з його сторін {a} {u}. Знайди іншу сторону.", F(b)


@gen("G-PERIM")
def _():
    u = R.choice(UNITS)
    if R.random() < 0.6:
        s = ri(2, 99)
        return f"Периметр квадрата дорівнює {4 * s} {u}. Знайди довжину сторони.", F(s)
    a, b = ri(2, 60), ri(2, 60)
    return f"Периметр прямокутника дорівнює {2 * (a + b)} {u}, а його довжина {a} {u}. Знайди ширину.", F(b)


@gen("G-VOL")
def _():
    u = R.choice(["см", "дм", "м"])
    k = R.randrange(3)
    if k == 0:
        h, s = ri(2, 20), ri(4, 80)
        return (f"Об'єм прямокутного паралелепіпеда дорівнює {h * s} {u}³, площа його основи {s} {u}². "
                f"Знайди висоту."), F(h)
    if k == 1:
        e = ri(2, 12)
        return f"Знайди об'єм куба з ребром {e} {u}.", F(e ** 3)
    a, b, c = ri(2, 15), ri(2, 15), ri(2, 15)
    obj = R.choice(["Ящик", "Акваріум", "Басейн"])
    return (f"{obj} має форму прямокутного паралелепіпеда з довжиною {a} {u}, шириною {b} {u} "
            f"і висотою {c} {u}. Знайди його об'єм."), F(a * b * c)


# ---------- word problems ----------
@gen("MOTION")
def _():
    who = R.choice(["Катер", "Автобус", "Велосипедист", "Потяг", "Мотоцикліст"])
    v, t = ri(8, 90), ri(2, 9)
    k = R.randrange(4)
    if k == 0:
        return f"{who} рухається зі сталою швидкістю {v} км/год. Яку відстань подолано за {t} год? Відповідь дай у км.", F(v * t)
    if k == 1:
        return f"{who} рухається зі сталою швидкістю {v} км/год. Весь шлях становить {v * t} км. Скільки годин триває рух?", F(t)
    if k == 2:
        return f"{who} рухається рівномірно й долає {v * t} км за {t} год. Знайди швидкість руху в км/год.", F(v)
    v2 = ri(8, 90)
    return (f"Назустріч одне одному одночасно виїхали два автомобілі. Швидкість першого {v} км/год, "
            f"швидкість другого {v2} км/год. Вони зустрілися через {t} год. "
            f"Яка була початкова відстань між ними, у км?"), F((v + v2) * t)


@gen("P-PCT")
def _():
    p = R.choice([10, 20, 25, 30, 40, 50, 60, 75, 80])
    base = ri(2, 120) * (100 // math.gcd(100, p))
    part = base * p // 100
    k = R.randrange(4)
    if k == 0:
        return f"Знайди {p}% від числа {base}.", F(part)
    if k == 1:
        return f"Знайди число, якщо його {p}% становлять {part}.", F(base)
    if k == 2:
        return f"Ціна товару {base} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?", F(part)
    return f"Туристи пройшли {p}% маршруту, і це {part} км. Яка довжина всього маршруту в кілометрах?", F(base)


@gen("AVG")
def _():
    n = ri(3, 5)
    mean = ri(12, 60)
    xs = [mean + ri(-10, 10) for _ in range(n - 1)]
    xs.append(mean * n - sum(xs))
    if min(xs) <= 0:
        xs = [mean] * n
    R.shuffle(xs)
    if R.random() < 0.5:
        lst = ", ".join(map(str, xs[:-1])) + f" і {xs[-1]}"
        return f"Знайди середнє арифметичне чисел {lst}.", F(mean)
    lst = ", ".join(f"{x} см" for x in xs)
    return (f"Протягом кількох днів вимірювали довжину тіні дерева: {lst}. "
            f"Знайди середню довжину тіні в сантиметрах."), F(mean)


@gen("WORD-1")
def _():
    k = R.randrange(4)
    if k == 0:
        a, n = ri(5, 60), ri(2, 12)
        return (f"В одній коробці {a} {plural(a, ('олівець', 'олівці', 'олівців'))}. "
                f"Скільки олівців у {n} таких коробках?"), F(a * n)
    if k == 1:
        a, b = ri(100, 900), ri(10, 99)
        return f"У бібліотеці було {a} книжок. Видали читачам {b} книжок. Скільки книжок залишилося?", F(a - b)
    if k == 2:
        q, n = ri(5, 60), ri(2, 9)
        return (f"У залі порівну розставили {q * n} {plural(q * n, ('стілець', 'стільці', 'стільців'))} у {n} "
                f"{plural(n, ('ряд', 'ряди', 'рядів'))}. Скільки стільців у кожному ряду?"), F(q)
    a, b = ri(100, 900), ri(10, 500)
    return f"Першого дня зібрали {a} кг яблук, а другого — {b} кг. Скільки кілограмів яблук зібрали за два дні?", F(a + b)


@gen("WORD-2")
def _():
    k = R.randrange(4)
    if k == 0:
        a = ri(300, 999)
        b, c = ri(10, a // 3), ri(10, a // 3)
        return f"У баку було {a} л води. Уранці використали {b} л, а ввечері ще {c} л. Скільки літрів води лишилося?", F(a - b - c)
    if k == 1:
        n1, p1, n2, p2 = ri(2, 20), ri(5, 60), ri(2, 20), ri(2, 20)
        return (f"Купили {n1} зошитів по {p1} грн кожен і {n2} ручок по {p2} грн кожна. "
                f"Скільки гривень заплатили за всю покупку?"), F(n1 * p1 + n2 * p2)
    if k == 2:
        n, a, b = ri(2, 9), ri(5, 40), ri(5, 80)
        return (f"На складі є {n} ящиків. У кожному ящику {a} зошитів, а ще {b} зошитів лежать на полиці. "
                f"Скільки всього зошитів на складі?"), F(n * a + b)
    a, b = ri(200, 800), ri(50, 400)
    c = ri(10, a + b)
    return (f"У магазині було {a} зошитів. Привезли ще {b}, а потім продали {c}. "
            f"Скільки зошитів стало в магазині?"), F(a + b - c)


# ---------- units ----------
def _convert(table, names):
    big, small = R.sample(list(table), 2)
    if table[big] < table[small]:
        big, small = small, big
    while table[big] // table[small] > 100000:  # skip g <-> t style jumps
        big, small = R.sample(list(table), 2)
        if table[big] < table[small]:
            big, small = small, big
    ratio = table[big] // table[small]
    if R.random() < 0.5:  # big -> small
        x = ri(2, 90)
        return f"Переведи {x} {names[big][0]} у {names[small][1]}.", F(x * ratio)
    x = ri(2, 90) * ratio
    return f"Переведи {x} {names[small][0]} у {names[big][1]}.", F(x // ratio)


@gen("U-LEN")
def _():
    t = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 10 ** 6}
    nm = {"мм": ("мм", "міліметри"), "см": ("см", "сантиметри"), "дм": ("дм", "дециметри"),
          "м": ("м", "метри"), "км": ("км", "кілометри")}
    if R.random() < 0.3:
        a, b = ri(1, 20), ri(1, 99)
        return f"Запиши в сантиметрах: {a} м {b} см.", F(a * 100 + b)
    return _convert({k: v for k, v in t.items() if k != "км" or R.random() < 0.5}, nm)


@gen("U-MASS")
def _():
    t = {"г": 1, "кг": 1000, "ц": 100000, "т": 1000000}
    nm = {"г": ("г", "грами"), "кг": ("кг", "кілограми"), "ц": ("ц", "центнери"), "т": ("т", "тонни")}
    if R.random() < 0.3:
        a, b = ri(1, 20), ri(1, 99)
        return f"Запиши в кілограмах: {a} ц {b} кг.", F(a * 100 + b)
    return _convert(t, nm)


@gen("U-TIME")
def _():
    t = {"с": 1, "хв": 60, "год": 3600, "доба": 86400}
    nm = {"с": ("с", "секунди"), "хв": ("хв", "хвилини"), "год": ("год", "години"), "доба": ("діб", "доби")}
    k = R.random()
    if k < 0.3:
        a, b = ri(1, 23), ri(1, 59)
        return f"Запиши в хвилинах: {a} год {b} хв.", F(a * 60 + b)
    if k < 0.45:
        a, b = ri(1, 30), ri(1, 59)
        return f"Запиши в секундах: {a} хв {b} с.", F(a * 60 + b)
    return _convert({k2: v for k2, v in t.items() if k2 != "доба"}, nm)


def generate(n_per_skill: int = 150, seed: int = 0, exclude: set = frozenset()) -> pd.DataFrame:
    """Unique problems per skill; statements in `exclude` (val/test) are dropped."""
    R.seed(seed)
    rows: List[dict] = []
    for skill, g in GENS.items():
        seen, tries = set(), 0
        while len(seen) < n_per_skill and tries < n_per_skill * 50:
            tries += 1
            st, val = g()
            if st in seen or st in exclude:
                continue
            seen.add(st)
            rows.append({"id": f"syn{len(rows):06d}", "skill": skill, "statement": st,
                         "answer": format_value(val, st)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-skill", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="synth.csv")
    a = ap.parse_args()
    generate(a.n_per_skill, a.seed).to_csv(a.out, index=False)
