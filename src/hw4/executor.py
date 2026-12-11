"""Run Python code written by the model and read back its result.

Tool use is allowed by the rules: the model writes the computation, we only
execute it. Each snippet runs in a separate Python process with a time and
memory limit.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
MARK = "__HW4_ANSWER__"

PREAMBLE = """from fractions import Fraction as _Fraction
import math


class Fraction(_Fraction):
    # Fraction(0.6) would keep the binary float error (5404319552844595/9007199254740992);
    # the model means the decimal it wrote, so floats go through their shortest text form.
    def __new__(cls, numerator=0, denominator=None, **kw):
        if isinstance(numerator, float) or isinstance(denominator, float):
            num = _Fraction(repr(numerator)) if isinstance(numerator, float) else _Fraction(numerator)
            if denominator is None:
                return num
            den = _Fraction(repr(denominator)) if isinstance(denominator, float) else _Fraction(denominator)
            return num / den
        return super().__new__(cls, numerator, denominator, **kw)
"""
POSTAMBLE = f"""
try:
    _a = answer
except NameError:
    _a = globals().get(__HW4_LAST__) if __HW4_LAST__ else None
if _a is not None:
    if isinstance(_a, float):
        _a = round(_a, 9)
    print({MARK!r}, _a)
"""


def extract_code(text: str) -> Optional[str]:
    if not text:
        return None
    blocks = CODE_BLOCK_RE.findall(text)
    if blocks:
        return "\n".join(blocks)  # several blocks usually build on each other
    if "```" in text:  # unterminated block (generation cut off)
        tail = text.split("```", 1)[1]
        tail = re.sub(r"^(?:python|py)\s*\n", "", tail, flags=re.IGNORECASE)
        return tail
    if "answer" in text and "=" in text:
        return text
    return None


def _limits():  # pragma: no cover - runs in the child
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    except Exception:
        pass


def last_assigned_name(code: str) -> Optional[str]:
    """Name of the last top-level variable the model assigned (used if it forgot `answer`)."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in reversed(tree.body):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    return t.id
    return None


def run_code(code: Optional[str], timeout: float = 5.0) -> Tuple[Optional[str], str]:
    """Returns (raw answer string or None, status)."""
    if not code:
        return None, "no_code"
    src = PREAMBLE + code + "\n" + f"__HW4_LAST__ = {last_assigned_name(code)!r}\n" + POSTAMBLE
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", src],
            capture_output=True, text=True, timeout=timeout,
            preexec_fn=_limits if os.name == "posix" else None,
            cwd="/tmp" if os.path.isdir("/tmp") else None,
        )
    except subprocess.TimeoutExpired:
        return None, "timeout"
    out = p.stdout or ""
    for line in reversed(out.splitlines()):
        if line.startswith(MARK):
            return line[len(MARK):].strip(), "ok"
    if p.returncode != 0:
        return None, "error"
    # no `answer` variable: fall back to the last printed number
    for line in reversed(out.splitlines()):
        m = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", line)
        if m:
            return m[-1], "printed"
    return None, "no_answer"


def run_many(codes: List[Optional[str]], workers: int = 8, timeout: float = 5.0):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda c: run_code(c, timeout), codes))
