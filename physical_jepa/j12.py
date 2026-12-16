"""J12 of physical_jepa/plan.md (addendum 16/12 12:00, commit 11e17d8): double generalization on Devillard.

python physical_jepa/j12.py smoke     20 steps of each arm on rotation 0
python physical_jepa/j12.py run       10 rotations x 3 seeds x 5 arms (resumable), then the summary
Output: results/physical_jepa/j12/{runs/*.csv, J12_summary.csv, J12_rank.csv}
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import devillard as D  # noqa: E402

CNN, H, device = D.CNN, D.H, D.device
OUT = Path("results/physical_jepa/j12")
ARMS = ["J12-J6", "J12-J0", "J12-SUP", "J12-RAND", "J12-E2"]


class E2(nn.Module):
    """Mission §5.1: multi-resolution 1D CNN tokenizer (kernels 15, 63, 255, stride 64) + Transformer, masked mean pool."""

    def __init__(self, d=128, out=256):
        super().__init__()
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv1d(1, d, k, stride=64, padding=k // 2), nn.GELU()) for k in (15, 63, 255)])
        self.mix = nn.Linear(3 * d, d)
        self.pos = nn.Parameter(torch.zeros(1, 128, d))
        layer = nn.TransformerEncoderLayer(d, 4, 512, 0.1, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, 4)
        self.out = nn.Linear(d, out)

    def forward(self, x):
        x = x.float()[:, None]
        tokens = [b(x) for b in self.branches]
        n = min(t.shape[-1] for t in tokens)
        h = self.mix(torch.cat([t[..., :n] for t in tokens], 1).transpose(1, 2)) + self.pos[:, :n]
        return self.out(self.encoder(h).mean(1))


def rotations():
    rng = np.random.default_rng(0)
    # 10 triplets of textures, each texture held out exactly 3 times
    while True:
        order = np.concatenate([rng.permutation(10) for _ in range(3)])
        triples = order.reshape(10, 3)
        if all(len(set(t)) == 3 for t in triples):
            break
    person_folds = D.folds()
    return [(person_folds[r % 5], [D.TEXTURES[i] for i in triples[r]]) for r in range(10)]


def sampler(arm, allowed, rng):
    base = D.sampler("Dev-J5" if arm in ("J12-J6", "J12-E2") else "Dev-J0m", allowed, rng)
    return base


def train(arm, allowed, train_textures, seed, steps=3000, batch=128):
    torch.manual_seed(seed)
    net = E2().to(device) if arm == "J12-E2" else CNN.SmallCNN().to(device)
    if arm == "J12-RAND":
        return embed(net)
    draw = sampler(arm, allowed, np.random.default_rng(seed + 100))
    proj, sigreg = CNN.projector().to(device), H.SlicedEppsPulley().to(device)
    clf = nn.Linear(256, len(train_textures)).to(device) if arm == "J12-SUP" else None
    params = list(net.parameters()) + list(proj.parameters()) + (list(clf.parameters()) if clf is not None else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    label = {t: i for i, t in enumerate(train_textures)}
    labels = torch.tensor([label.get(t, -1) for t in D.texture], device=device)
    for _ in range(steps):
        a, b = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = net(torch.cat([D.AUDIO[a], D.AUDIO[b]]))
            if clf is not None:
                loss = nn.functional.cross_entropy(clf(feats).float(), labels[torch.tensor(np.concatenate([a, b]), device=device)])
            else:
                z = proj(feats).float()
                za, zb = z[:batch], z[batch:]
                c = (za + zb) / 2
                loss = ((za - c).square().mean(1) + (zb - c).square().mean(1)).mean() / 2 + 0.02 * sigreg(z)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    return embed(net)


def embed(net):
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Z = np.concatenate([net(D.AUDIO[i : i + 512]).float().cpu().numpy() for i in range(0, len(D.AUDIO), 512)])
    assert np.isfinite(Z).all()
    return Z


def retrieval(Z, people, textures):
    m = pd.DataFrame(Z).groupby(D.trial_id).mean()
    meta = pd.DataFrame({"trial": D.trial_id, "subject": D.subject, "texture": D.texture,
                         "k": D.d["trial"]}).drop_duplicates("trial").set_index("trial").loc[m.index]
    x = m.to_numpy() / (np.linalg.norm(m.to_numpy(), axis=1, keepdims=True) + 1e-12)
    pos = {t: i for i, t in enumerate(m.index)}
    rows = []
    for qa, qb in [(people[0], people[1]), (people[1], people[0])]:
        cand = meta[(meta.subject == qb) & meta.texture.isin(textures)]
        for trial, q in meta[(meta.subject == qa) & meta.texture.isin(textures)].iterrows():
            for k in sorted(cand.k.unique()):
                c = cand[cand.k == k]
                if len(c) != len(textures):
                    continue
                s = x[[pos[i] for i in c.index]] @ x[pos[trial]]
                rows.append({"query person": qa, "texture": q.texture, "query trial": trial, "k": int(k),
                             "correct": float(c.texture.to_numpy()[s.argmax()] == q.texture)})
    test = meta.subject.isin(people) & meta.texture.isin(textures)
    s = np.linalg.svd(x[test.to_numpy()] - x[test.to_numpy()].mean(0), compute_uv=False)
    p = s / s.sum()
    return pd.DataFrame(rows), float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def run():
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    for r, (people, textures) in enumerate(rotations()):
        train_textures = [t for t in D.TEXTURES if t not in textures]
        allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
        for seed in [0, 1, 2]:
            for arm in ARMS:
                out = OUT / "runs" / f"{arm}_{r}_{seed}.csv"
                if out.exists():
                    continue
                res, rank = retrieval(train(arm, allowed, train_textures, seed), people, textures)
                res.assign(method=arm, rotation=r, seed=seed, rank=rank).to_csv(out, index=False)
                print("done", arm, r, seed, round(res.correct.mean(), 3), round(rank, 1), flush=True)
    summary()


def summary():
    t = pd.concat(pd.read_csv(p) for p in sorted((OUT / "runs").glob("*.csv")))
    t.groupby("method")["rank"].mean().to_csv(OUT / "J12_rank.csv")
    cells = t.groupby(["method", "rotation", "query person", "texture"]).correct.mean().unstack(0).reset_index()
    rng = np.random.default_rng(0)
    rows = []
    for arm, ctrl in [("J12-J6", "J12-J0"), ("J12-J6", "J12-RAND"), ("J12-J6", "J12-SUP"), ("J12-E2", "J12-J6"), ("J12-SUP", "J12-RAND"),
                      ("J12-E2", "J12-RAND")]:
        if arm not in cells or ctrl not in cells:
            continue
        sub = cells.dropna(subset=[arm, ctrl])
        boot = [(p[arm] - p[ctrl]).mean() for p in (sub.iloc[rng.integers(0, len(sub), len(sub))] for _ in range(2000))]
        rows.append({"arm": arm, "control": ctrl, "top1 arm": sub[arm].mean(), "top1 control": sub[ctrl].mean(),
                     "diff": (sub[arm] - sub[ctrl]).mean(), "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5), "cells": len(sub)})
    s = pd.DataFrame(rows)
    s["beats"] = s.low > 0
    s.to_csv(OUT / "J12_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(t.groupby("method")[["correct", "rank"]].mean().round(3).to_string())


def smoke():
    rot = rotations()
    print("rotations", [(p, t) for p, t in rot])
    people, textures = rot[0]
    train_textures = [t for t in D.TEXTURES if t not in textures]
    allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
    for arm in ARMS:
        res, rank = retrieval(train(arm, allowed, train_textures, 0, steps=20), people, textures)
        print("smoke", arm, len(res), round(res.correct.mean(), 3), round(rank, 1), flush=True)


if __name__ == "__main__":
    {"smoke": smoke, "run": run, "summary": summary}[sys.argv[1]]()
