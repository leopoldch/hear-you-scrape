"""Figures of the README, made only from jepa/results/.

python jepa/make_figures.py        writes docs/jepa_j12.png, docs/jepa_2x2.png, docs/lodo_per_target.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DOCS = HERE.parent / "docs"

J12_NAMES = {"J12-RAND": "random CNN\n(no training)", "J12-J0": "same trial", "J12-J6": "same texture,\nother person",
             "J12-J6-512": "same, 2x windows\nper step", "J12-SUP": "supervised\n(texture labels)",
             "J16-mean": "mean of 8 windows\nbefore the loss"}


def j12_top1():
    c = pd.read_csv(RES / "j12_cells.csv")
    return c.groupby("method").top1.mean().reindex(list(J12_NAMES))


def fig_j12(ax=None):
    s = j12_top1()
    ax = ax or plt.subplots(figsize=(8, 3.6))[1]
    colors = ["#bbbbbb", "#9db7d5", "#4c78a8", "#9db7d5", "#e0a458", "#2a5783"]
    ax.bar(range(len(s)), s.to_numpy(), color=colors)
    ax.axhline(1 / 3, color="k", ls=":", lw=1)
    ax.text(len(s) - 0.5, 1 / 3 + 0.01, "chance", ha="right", fontsize=8)
    for i, v in enumerate(s):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(s)), [J12_NAMES[m] for m in s.index], fontsize=8)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("top-1, 3 candidates")
    ax.set_title("Devillard: new people AND new textures (10 rotations x 3 seeds)", fontsize=10)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    return ax


def two_by_two():
    """Gain of the frozen Devillard encoder (same texture, other person) over a random CNN, for the four cells."""
    rx = pd.read_csv(RES / "rx_surfaces.csv")

    def gain(test, tasks):
        g = rx[(rx.test == test) & rx.task.isin(tasks)].groupby("task")[["n", "DEVJ6", "RAND"]].sum()
        return float(((g.DEVJ6 - g.RAND) / g.n).mean())

    main8 = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Phone F", "Phone pilot"]
    lodo = pd.read_csv(RES / "lodo_frozen_per_target.csv").pivot(index="target", columns="encoder", values="bacc")
    return pd.DataFrame({"same device": [gain("RX", main8), gain("RX-Family", main8)],
                         "different devices": [gain("RX", ["twins LMT69->LMT108", "twins LMT108->LMT69"]),
                                               float((lodo["TR-DEVJ6"] - lodo["TR-RAND"]).mean())]},
                        index=["surface identity", "material family"])


def fig_2x2(ax=None):
    t = two_by_two()
    ax = ax or plt.subplots(figsize=(6.4, 4.2))[1]
    ax.imshow(t.to_numpy(), cmap="RdBu", vmin=-0.15, vmax=0.15)
    names = [["same surface\n(RX, 8 datasets)", "LMT69 <-> LMT108\ntwins"],
             ["same family\n(RX-Family)", "family on an unseen\ndataset (LODO)"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{t.iat[i, j]:+.3f}", ha="center", va="center", fontsize=14, weight="bold",
                    color="white" if abs(t.iat[i, j]) > 0.08 else "black")
            ax.text(j, i + 0.28, names[i][j], ha="center", va="center", fontsize=8,
                    color="white" if abs(t.iat[i, j]) > 0.08 else "black")
    ax.set_xticks([0, 1], t.columns)
    ax.set_yticks([0, 1], [s.replace(" ", "\n") for s in t.index])
    ax.set_title("Frozen Devillard encoder: gain over a random CNN", fontsize=10)
    return ax


TARGETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Freesound", "Phone pilot", "Colleague phone", "Phone F"]


def lodo_table():
    l0 = pd.read_csv(RES / "lodo_summary_L0.csv").query("reading == 'transductive'")[TARGETS].iloc[0]
    l5 = pd.read_csv(RES / "lodo_summary_L5.csv").query("reading == 'transductive'")[TARGETS].iloc[0]
    fr = pd.read_csv(RES / "lodo_frozen_per_target.csv").pivot(index="target", columns="encoder", values="bacc").loc[TARGETS]
    return pd.DataFrame({"CLAP + text, no label (L0)": l0, "best fine-tuned CLAP (L5)": l5,
                         "frozen Devillard JEPA + probe": fr["TR-DEVJ6"], "random CNN + probe": fr["TR-RAND"]})


def fig_lodo(ax=None):
    t = lodo_table()
    ax = ax or plt.subplots(figsize=(10, 3.6))[1]
    w = 0.2
    colors = ["#e0a458", "#b5651d", "#4c78a8", "#bbbbbb"]
    for k, (col, c) in enumerate(zip(t.columns, colors)):
        ax.bar(np.arange(len(t)) + (k - 1.5) * w, t[col], w, label=f"{col}: mean {t[col].mean():.3f}", color=c)
    ax.axhline(0.25, color="k", ls=":", lw=1)
    ax.set_xticks(range(len(t)), t.index, fontsize=8)
    ax.set_ylabel("balanced accuracy, 4 families")
    ax.set_title("Material family on a dataset never seen in training (leave one dataset out)", fontsize=10)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    ax.set_ylim(0, 1.05)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    return ax


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    for name, f in [("jepa_j12.png", fig_j12), ("jepa_2x2.png", fig_2x2), ("lodo_per_target.png", fig_lodo)]:
        ax = f()
        ax.figure.tight_layout()
        ax.figure.savefig(DOCS / name, dpi=150)
        print("wrote", f"docs/{name}")
