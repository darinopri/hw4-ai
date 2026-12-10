"""Data loading, the fixed validation split and few-shot example selection."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List, Tuple

import pandas as pd

KAGGLE_DIR = "/kaggle/input/ukrainian-school-math-slm-hw4-ucu-ai-2026"
REPO_ROOT = Path(__file__).resolve().parents[2]
VAL_IDS_PATH = REPO_ROOT / "data" / "val_ids.txt"


def data_dir() -> str:
    for d in (os.environ.get("HW4_DATA"), KAGGLE_DIR, str(REPO_ROOT / "data" / "raw"), "."):
        if d and os.path.exists(os.path.join(d, "train.csv")):
            return d
    # Kaggle mounts inputs under different layouts (/kaggle/input/<slug>, /kaggle/input/competitions/<slug>, ...)
    import glob
    for f in sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True)):
        d = os.path.dirname(f)
        if os.path.exists(os.path.join(d, "sample_submission.csv")):
            return d
    found = glob.glob("/kaggle/input/*") + glob.glob("/kaggle/input/*/*")
    raise FileNotFoundError(
        "train.csv not found. Add the competition data (Add Input -> Competitions). "
        f"/kaggle/input contains: {found[:20]}")


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(data_dir(), f"{name}.csv"), dtype=str, keep_default_na=False)


def make_val_ids(train: pd.DataFrame, frac: float = 0.2, seed: int = 42) -> List[str]:
    """Stratified by skill so every skill is present in validation."""
    ids = []
    for _, g in train.groupby("skill"):
        ids += g.sample(n=max(2, round(len(g) * frac)), random_state=seed)["id"].tolist()
    return sorted(ids)


def split(train: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (pool, val). The ids in data/val_ids.txt are fixed for all experiments."""
    val_ids = set(VAL_IDS_PATH.read_text().split())
    val = train[train["id"].isin(val_ids)].reset_index(drop=True)
    pool = train[~train["id"].isin(val_ids)].reset_index(drop=True)
    return pool, val


def same_skill_examples(pool: pd.DataFrame, skill: str, k: int, seed: str) -> List[Tuple[str, str]]:
    """k (statement, answer) pairs of the same skill from the pool, deterministic per problem."""
    g = pool[pool["skill"] == skill]
    rows = g.sample(n=min(k, len(g)), random_state=random.Random(seed).randint(0, 10**6)) if len(g) else g
    return list(zip(rows["statement"], rows["answer"]))
