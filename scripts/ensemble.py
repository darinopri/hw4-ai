"""Majority vote over several solved runs (each answer still comes from Gemma-3-4B or MamayLM).

Every system is a pair of CSVs written by `pipeline.solve` (validation and test) with the same name
pattern, e.g. results/val_gemma_pot_skill.csv + results/test_gemma_pot_skill.csv.
Votes are weighted by validation accuracy; ties go to the system listed first.

    python scripts/ensemble.py --dir results gemma_pot_skill sft_pot0 mamay_pot_skill mamay_cot
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hw4 import data  # noqa: E402


def load(path: str) -> pd.Series:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df.set_index("id")["pred"].replace("", "0")


def vote(preds: dict, order: list, weights: dict) -> pd.Series:
    ids = preds[order[0]].index
    out = []
    for i in ids:
        score = defaultdict(float)
        for n in order:
            score[preds[n][i]] += weights[n]
        best = max(score.values())
        out.append(next(preds[n][i] for n in order if score[preds[n][i]] == best))
    return pd.Series(out, index=ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+", help="run names in priority order")
    ap.add_argument("--dir", default="results")
    ap.add_argument("--equal", action="store_true", help="one vote per system instead of accuracy weights")
    ap.add_argument("--out", default="submission_ensemble.csv")
    a = ap.parse_args()

    val = {n: load(os.path.join(a.dir, f"val_{n}.csv")) for n in a.systems}
    gold = pd.read_csv(os.path.join(a.dir, f"val_{a.systems[0]}.csv"), dtype=str,
                       keep_default_na=False).set_index("id")["answer"]
    acc = {n: float((val[n].reindex(gold.index) == gold).mean()) for n in a.systems}
    for n in a.systems:
        print(f"{n:22s} val acc {acc[n]:.3f}")
    weights = {n: 1.0 if a.equal else acc[n] for n in a.systems}
    ens_val = vote({n: v.reindex(gold.index) for n, v in val.items()}, a.systems, weights)
    print(f"{'ENSEMBLE':22s} val acc {(ens_val == gold).mean():.3f}")

    tests = {n: os.path.join(a.dir, f"test_{n}.csv") for n in a.systems}
    if all(os.path.exists(p) for p in tests.values()):
        sample = data.load("sample_submission")
        t = {n: load(p).reindex(sample["id"]).fillna("0") for n, p in tests.items()}
        pred = vote(t, a.systems, weights)
        sub = pd.DataFrame({"id": sample["id"], "answer": pred.values})
        assert sub["answer"].str.fullmatch(r"-?\d+(\.\d+)?|-?\d+/\d+").all()
        sub.to_csv(a.out, index=False)
        changed = int((pred != t[a.systems[0]]).sum())
        print(f"wrote {a.out}; {changed} test answers differ from {a.systems[0]}")
    else:
        print("test files missing:", [p for p in tests.values() if not os.path.exists(p)])


if __name__ == "__main__":
    main()
