"""Building the supervised fine-tuning set from teacher (Qwen3) solutions.

A teacher completion is kept only if executing its code gives the reference
answer. The training prompt is the zero-shot code prompt, so the fine-tuned
model is used with the `pot_zeroshot` strategy.
"""
from __future__ import annotations

import json
import random
import re
from typing import List

import pandas as pd

from . import prompts

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def pick_correct(solved: pd.DataFrame, max_per_problem: int = 1, seed: int = 0) -> pd.DataFrame:
    """solved: output of pipeline.solve(..., keep_all=True) on problems with known answers."""
    rng = random.Random(seed)
    rows = []
    for _, r in solved.iterrows():
        samples = json.loads(r["samples"])
        comps = json.loads(r["completions"])
        good = [THINK_RE.sub("", c).strip() for s, c in zip(samples, comps) if s == r["answer"]]
        good = list(dict.fromkeys(good))  # unique, keep order
        rng.shuffle(good)
        for c in good[:max_per_problem]:
            rows.append({"id": r["id"], "skill": r["skill"], "statement": r["statement"],
                         "answer": r["answer"], "completion": c})
    return pd.DataFrame(rows)


def to_messages(statement: str, completion: str) -> List[dict]:
    msgs = prompts.pot_zeroshot(statement)
    return msgs + [{"role": "assistant", "content": completion}]


def to_jsonl(df: pd.DataFrame, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in df.itertuples():
            f.write(json.dumps({"id": r.id, "skill": r.skill, "source": getattr(r, "source", ""),
                                "messages": to_messages(r.statement, r.completion)}, ensure_ascii=False) + "\n")
