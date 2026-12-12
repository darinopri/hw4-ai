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


def load_exemplars(path: str) -> dict:
    """skill -> list of (statement, verified teacher code) from a sft_*.jsonl file (training pool only)."""
    by_skill: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            user = r["messages"][-2]["content"]
            statement = user.split("Задача: ", 1)[-1]
            by_skill.setdefault(r["skill"], []).append((statement, r["messages"][-1]["content"]))
    return by_skill


def skill_exemplar_fn(by_skill: dict, k: int = 3, seed=None):
    """For pipeline.solve(exemplar_fn=...): k same-skill solved examples, deterministic per problem id."""
    def fn(row):
        cands = [e for e in by_skill.get(row["skill"], []) if e[0] != row["statement"]]
        rng = random.Random(row["id"] if seed is None else f"{seed}:{row['id']}")
        picked = rng.sample(cands, min(k, len(cands)))
        return picked or None  # None -> the generic hand-written examples
    return fn
