"""Figures and tables for report.md from results/val_*.csv.

    python scripts/make_report_figures.py
"""
from __future__ import annotations

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, IMG = os.path.join(ROOT, "results"), os.path.join(ROOT, "images")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"Gemma-3-4B-it": "#257de0", "MamayLM-4B": "#f47230"}  # categorical slots 1, 2
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

STRATS = [("direct", "Zero-shot, answer only"), ("cot", "Chain of thought"),
          ("fewshot_cot", "CoT + 5 same-skill answers"), ("pot_zeroshot", "Python code, zero-shot"),
          ("pot_v1", "Python code + 5 examples"), ("pot_skill", "Python + 3 same-skill examples")]
MODELS = {"gemma": "Gemma-3-4B-it", "mamay": "MamayLM-4B"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def load():
    runs = {}
    for f in glob.glob(os.path.join(RES, "val_*.csv")):
        m, s = os.path.basename(f)[4:-4].split("_", 1)
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        d["ok"] = d["pred"] == d["answer"]
        runs[(m, s)] = d
    return runs


def overall_figure(runs):
    rows = [(lab, MODELS[m], runs[(m, s)]["ok"].mean() * 100)
            for s, lab in STRATS for m in MODELS if (m, s) in runs]
    df = pd.DataFrame(rows, columns=["strategy", "model", "acc"])
    labels = [lab for _, lab in STRATS if lab in set(df.strategy)]
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=200)
    h = 0.36
    for j, (model, color) in enumerate(SERIES.items()):
        sub = df[df.model == model].set_index("strategy").reindex(labels)
        ys = [i + (j - 0.5) * (h + 0.04) for i in range(len(labels))]
        ax.barh(ys, sub["acc"], height=h, color=color, label=model)
        for y, v in zip(ys, sub["acc"]):
            if pd.notna(v):
                ax.text(v + 0.4, y, f"{v:.1f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(60, 102)
    ax.set_xlabel("Validation accuracy, % (306 problems)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "accuracy_by_strategy.png"))
    plt.close(fig)
    return df.pivot(index="strategy", columns="model", values="acc").reindex(labels).round(1)


def skill_heatmap(runs):
    cols = [(("gemma", "cot"), "Gemma CoT"), (("mamay", "cot"), "Mamay CoT"),
            (("gemma", "pot_v1"), "Gemma code"), (("mamay", "pot_v1"), "Mamay code"),
            (("gemma", "pot_skill"), "Gemma code\n+ same skill")]
    cols = [(k, n) for k, n in cols if k in runs]
    t = pd.DataFrame({n: runs[k].groupby("skill")["ok"].mean() * 100 for k, n in cols})
    t = t.sort_values(t.columns[-1]).round(0)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(6.4, 8.2), dpi=200)
    ax.imshow(t.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if v >= 70 else INK)
    ax.set_xticks(range(t.shape[1]), t.columns, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(t.shape[0]), t.index, fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, t.shape[1])], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, t.shape[0])], minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "accuracy_by_skill.png"))
    plt.close(fig)
    return t


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    runs = load()
    print(overall_figure(runs).to_markdown())
    print(skill_heatmap(runs).to_markdown())
