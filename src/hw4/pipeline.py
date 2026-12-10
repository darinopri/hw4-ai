"""Solve a dataframe of problems with one strategy, optionally with self-consistency."""
from __future__ import annotations

import json
from collections import Counter
from typing import Callable, List, Optional

import pandas as pd

from . import answers, executor, prompts
from .data import same_skill_examples
from .engine import Engine, GenConfig


def parse_completion(text: str, statement: str, code: bool) -> tuple:
    """Returns (canonical answer or None, status)."""
    if code:
        raw, status = executor.run_code(executor.extract_code(text))
        if raw is None:  # model may also have written "Відповідь: X" in text
            raw = answers.extract_answer_text(text) if "Відповідь" in (text or "") else None
            status = status if raw is None else "text_fallback"
    else:
        raw = answers.extract_answer_text(text)
        status = "ok" if raw is not None else "no_answer"
    if raw is None:
        return None, status
    fr = answers.to_fraction(raw)
    return (answers.format_value(fr, statement) if fr is not None else None), status


def vote(cands: List[Optional[str]]) -> Optional[str]:
    valid = [c for c in cands if c is not None]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    for c in valid:  # ties -> earliest sample
        if counts[c] == best:
            return c


def build_convs(df: pd.DataFrame, strategy: str, pool: Optional[pd.DataFrame] = None, k: int = 5,
                exemplar_fn: Optional[Callable] = None):
    fn = prompts.STRATEGIES[strategy]
    convs = []
    for _, r in df.iterrows():
        kw = {}
        if strategy == "fewshot_cot" and pool is not None:
            kw["exemplars"] = same_skill_examples(pool, r["skill"], k, seed=r["id"])
        if exemplar_fn is not None:
            kw["exemplars"] = exemplar_fn(r)
        convs.append(fn(r["statement"], **kw))
    return convs


def solve(df: pd.DataFrame, engine: Engine, strategy: str, n: int = 1, temperature: float = 0.0,
          max_tokens: Optional[int] = None, pool: Optional[pd.DataFrame] = None,
          exemplar_fn: Optional[Callable] = None, workers: int = 8,
          keep_all: bool = False) -> pd.DataFrame:
    code = strategy in prompts.CODE_STRATEGIES
    convs = build_convs(df, strategy, pool, exemplar_fn=exemplar_fn)
    cfg = GenConfig(max_tokens=max_tokens or (512 if code else 1024),
                    temperature=temperature if n == 1 else max(temperature, 0.7), n=n)
    outs = engine.generate(convs, cfg)

    flat = [(i, t) for i, ts in enumerate(outs) for t in ts]
    stmts = df["statement"].tolist()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        parsed = list(ex.map(lambda it: parse_completion(it[1], stmts[it[0]], code), flat))

    per_row = [[] for _ in range(len(df))]
    for (i, _), p in zip(flat, parsed):
        per_row[i].append(p)

    res = df[["id", "skill", "statement"] + (["answer"] if "answer" in df else [])].copy()
    res["pred"] = [vote([p[0] for p in ps]) or "0" for ps in per_row]
    res["n_valid"] = [sum(p[0] is not None for p in ps) for ps in per_row]
    res["agreement"] = [(sum(p[0] == res["pred"].iat[i] for p in ps) / len(ps)) if ps else 0
                        for i, ps in enumerate(per_row)]
    res["status"] = [ps[0][1] if ps else "none" for ps in per_row]
    res["samples"] = [json.dumps([p[0] for p in ps], ensure_ascii=False) for ps in per_row]
    res["completion"] = [ts[0] for ts in outs]
    if keep_all:
        res["completions"] = [json.dumps(ts, ensure_ascii=False) for ts in outs]
    if "answer" in res:
        res["correct"] = res["pred"] == res["answer"]
    return res
