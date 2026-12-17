"""Figures of the README, made only from jepa/results/.

python jepa/make_figures.py        writes docs/new_people_new_textures.png, docs/identity_vs_family.png, docs/family_unseen_dataset.png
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

NEW_PEOPLE_NAMES = {"random_cnn": "random CNN\n(no training)", "same_trial": "same trial",
                    "same_texture_other_person": "same texture,\nother person",
                    "same_texture_other_person_2x_budget": "same, 2x windows\nper step", "supervised": "supervised\n(texture labels)",
                    "mean_of_8_windows": "mean of 8 windows\nbefore the loss"}
DATASETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Phone F", "Phone pilot"]
TWINS = ["twins LMT69->LMT108", "twins LMT108->LMT69"]


def new_people_top1():
    c = pd.read_csv(RES / "new_people_new_textures.csv")
    return c.groupby("method").top1.mean().reindex(list(NEW_PEOPLE_NAMES))


def fig_new_people(ax=None):
    s = new_people_top1()
    ax = ax or plt.subplots(figsize=(8, 3.6))[1]
    colors = ["#bbbbbb", "#9db7d5", "#4c78a8", "#9db7d5", "#e0a458", "#2a5783"]
    ax.bar(range(len(s)), s.to_numpy(), color=colors)
    ax.axhline(1 / 3, color="k", ls=":", lw=1)
    ax.text(len(s) - 0.5, 1 / 3 + 0.01, "chance", ha="right", fontsize=8)
    for i, v in enumerate(s):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(s)), [NEW_PEOPLE_NAMES[m] for m in s.index], fontsize=8)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("top-1, 3 candidates")
    ax.set_title("Devillard: new people AND new textures (10 rotations x 3 seeds)", fontsize=10)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    return ax


def identity_vs_family():
    """Gain of the frozen 'same texture, other person' encoder over a random CNN, for the four cells."""
    ret = pd.read_csv(RES / "frozen_retrieval_per_surface.csv")

    def gain(test, tasks):
        g = ret[(ret.test == test) & ret.task.isin(tasks)].groupby("task")[["n", "same_texture_other_person", "random_cnn"]].sum()
        return float(((g.same_texture_other_person - g.random_cnn) / g.n).mean())

    fam = pd.read_csv(RES / "family_unseen_dataset_frozen_encoders.csv").pivot(index="target", columns="encoder", values="bacc")
    return pd.DataFrame({"same device": [gain("same_surface", DATASETS), gain("same_family", DATASETS)],
                         "different devices": [gain("same_surface", TWINS),
                                               float((fam["same_texture_other_person"] - fam["random_cnn"]).mean())]},
                        index=["surface identity", "material family"])


def fig_identity_vs_family(ax=None):
    t = identity_vs_family()
    ax = ax or plt.subplots(figsize=(6.4, 4.2))[1]
    ax.imshow(t.to_numpy(), cmap="RdBu", vmin=-0.15, vmax=0.15)
    names = [["same surface,\n8 datasets", "LMT69 <-> LMT108\ntwins"],
             ["same family,\n7 datasets", "family on a\ndataset never seen"]]
    for i in range(2):
        for j in range(2):
            color = "white" if abs(t.iat[i, j]) > 0.08 else "black"
            ax.text(j, i, f"{t.iat[i, j]:+.3f}", ha="center", va="center", fontsize=14, weight="bold", color=color)
            ax.text(j, i + 0.28, names[i][j], ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks([0, 1], t.columns)
    ax.set_yticks([0, 1], [s.replace(" ", "\n") for s in t.index])
    ax.set_title("Frozen encoder (same texture, other person):\ngain over a random CNN", fontsize=10)
    return ax


TARGETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Freesound", "Phone pilot", "Colleague phone", "Phone F"]


def family_table():
    sent = pd.read_csv(RES / "clap_sentences_summary.csv").query("reading == 'transductive'")[TARGETS].iloc[0]
    tuned = pd.read_csv(RES / "clap_finetuned_summary.csv").query("reading == 'transductive'")[TARGETS].iloc[0]
    fr = pd.read_csv(RES / "family_unseen_dataset_frozen_encoders.csv").pivot(index="target", columns="encoder", values="bacc").loc[TARGETS]
    return pd.DataFrame({"CLAP compared with sentences, no label": sent, "fine-tuned CLAP": tuned,
                         "frozen JEPA encoder + probe": fr["same_texture_other_person"], "random CNN + probe": fr["random_cnn"]})


def fig_family(ax=None):
    t = family_table()
    ax = ax or plt.subplots(figsize=(10, 3.6))[1]
    w = 0.2
    colors = ["#e0a458", "#b5651d", "#4c78a8", "#bbbbbb"]
    for k, (col, c) in enumerate(zip(t.columns, colors)):
        ax.bar(np.arange(len(t)) + (k - 1.5) * w, t[col], w, label=f"{col}: mean {t[col].mean():.3f}", color=c)
    ax.axhline(0.25, color="k", ls=":", lw=1)
    ax.set_xticks(range(len(t)), t.index, fontsize=8)
    ax.set_ylabel("balanced accuracy, 4 families")
    ax.set_title("Material family on a dataset never seen in training (each dataset left out in turn)", fontsize=10)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    ax.set_ylim(0, 1.05)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    return ax


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    for name, f in [("new_people_new_textures.png", fig_new_people), ("identity_vs_family.png", fig_identity_vs_family),
                    ("family_unseen_dataset.png", fig_family)]:
        ax = f()
        ax.figure.tight_layout()
        ax.figure.savefig(DOCS / name, dpi=150)
        print("wrote", f"docs/{name}")
