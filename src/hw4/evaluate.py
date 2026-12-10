"""Accuracy tables and error analysis."""
from __future__ import annotations

import json
from typing import Dict

import pandas as pd


def accuracy(res: pd.DataFrame) -> float:
    return float(res["correct"].mean())


def per_skill(results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """results: {run name: solved val dataframe} -> skills x runs accuracy table (%)."""
    cols = {name: r.groupby("skill")["correct"].mean() * 100 for name, r in results.items()}
    t = pd.DataFrame(cols).round(1)
    t.loc["ALL"] = [round(r["correct"].mean() * 100, 1) for r in results.values()]
    return t


def error_types(res: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Match wrong predictions with the dataset's typical_errors (known misconceptions)."""
    te = train.set_index("id")["typical_errors"].to_dict()
    rows = []
    for _, r in res[~res["correct"]].iterrows():
        kind = "other"
        try:
            for e in json.loads(te.get(r["id"], "[]") or "[]"):
                if str(e.get("value")) == r["pred"]:
                    kind = e.get("id", "typical")
                    break
        except json.JSONDecodeError:
            pass
        if r.get("status") in ("timeout", "error", "no_code", "no_answer"):
            kind = f"no_answer:{r['status']}"
        rows.append({"id": r["id"], "skill": r["skill"], "answer": r["answer"], "pred": r["pred"], "error": kind})
    return pd.DataFrame(rows)


def summary(res: pd.DataFrame, train: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    e = error_types(res, train)
    if e.empty:
        return e
    return e.groupby(["skill", "error"]).size().sort_values(ascending=False).head(top).rename("count").reset_index()
