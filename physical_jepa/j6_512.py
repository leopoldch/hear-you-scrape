"""J6-512 of physical_jepa/plan.md (addendum 17/12 08:00 UTC, commit 9f3eb51): J12-J6 with 512 windows per step.

python physical_jepa/j6_512.py run    10 rotations x 3 seeds (resumable, weights saved), then the summary
Output: results/physical_jepa/j12/runs/J12-J6-512_<rotation>_<seed>.csv, J6_512_summary.csv, ~/hys-models/j6_512/*.pt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import devillard as D  # noqa: E402
import j12  # noqa: E402

OUT = Path("results/physical_jepa/j12")
MODELS = Path.home() / "hys-models/j6_512"


def run():
    MODELS.mkdir(parents=True, exist_ok=True)
    for r, (people, textures) in enumerate(j12.rotations()):
        allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
        train_textures = [t for t in D.TEXTURES if t not in textures]
        for seed in [0, 1, 2]:
            out = OUT / "runs" / f"J12-J6-512_{r}_{seed}.csv"
            if out.exists():
                continue
            Z, net = train(allowed, train_textures, seed)
            torch.save(net.state_dict(), MODELS / f"J12-J6-512_{r}_{seed}.pt")
            res, rank = j12.retrieval(Z, people, textures)
            res.assign(method="J12-J6-512", rotation=r, seed=seed, rank=rank).to_csv(out, index=False)
            print("done", r, seed, flush=True)
    summary()


def train(allowed, train_textures, seed):
    # j12.train with batch=256 pairs (512 windows); returns the encoder too
    captured = {}
    original = j12.embed

    def keep(net):
        captured["net"] = net
        return original(net)
    j12.embed = keep
    try:
        Z = j12.train("J12-J6", allowed, train_textures, seed, batch=256)
    finally:
        j12.embed = original
    return Z, captured["net"]


def summary():
    files = list((OUT / "runs").glob("J12-J6*.csv")) + list(Path("results/physical_jepa/j16/runs").glob("J16-mean_rot*.csv"))
    t = pd.concat(pd.read_csv(p) for p in files)
    cells = t.groupby(["method", "rotation", "query person", "texture"]).correct.mean().unstack(0).reset_index()
    rng = np.random.default_rng(0)
    rows = []
    for a, c in [("J16-mean", "J12-J6-512"), ("J12-J6-512", "J12-J6"), ("J16-mean", "J12-J6")]:
        sub = cells.dropna(subset=[a, c])
        boot = [(p[a] - p[c]).mean() for p in (sub.iloc[rng.integers(0, len(sub), len(sub))] for _ in range(2000))]
        rows.append({"arm": a, "control": c, "top1 arm": sub[a].mean(), "top1 control": sub[c].mean(), "diff": (sub[a] - sub[c]).mean(),
                     "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5), "beats": np.percentile(boot, 2.5) > 0, "cells": len(sub)})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "J6_512_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(t.groupby("method")[["correct", "rank"]].mean().round(3).to_string())


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
