"""J16 of physical_jepa/plan.md (addendum 16/12, commit 36083ef): hierarchical two-scale JEPA on Devillard.

python physical_jepa/j16.py smoke    sequences, 20 steps of each arm
python physical_jepa/j16.py run      2 arms x 3 seeds x (10 J12 rotations + 5 J6-Dev folds), resumable, then the summary
Output: results/physical_jepa/j16/{runs/*, J16_summary.csv, J16_dev.csv}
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
import j12  # noqa: E402

CNN, H, device = D.CNN, D.H, D.device
OUT = Path("results/physical_jepa/j16")
ARMS = ["J16", "J16-mean"]
L = 8

# windows of each trial in time order (16 per trial)
order = pd.DataFrame({"trial": D.trial_id, "start": D.d["start"], "row": np.arange(len(D.trial_id))}).sort_values(["trial", "start"])
SEQ = {t: g.row.to_numpy() for t, g in order.groupby("trial")}
TRIALS = np.array(sorted(SEQ))
T_SUBJ = np.array([D.subject[SEQ[t][0]] for t in TRIALS])
T_TEX = np.array([D.texture[SEQ[t][0]] for t in TRIALS])


class Hier(nn.Module):
    def __init__(self, temporal):
        super().__init__()
        self.cnn = CNN.SmallCNN()
        self.temporal = None
        if temporal:
            self.pos = nn.Parameter(torch.zeros(1, L, 256))
            self.temporal = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 512, 0.1, batch_first=True, activation="gelu"), 2)

    def forward(self, rows):  # rows: (n, L) window indices
        n = rows.shape[0]
        local = self.cnn(D.AUDIO[torch.as_tensor(rows.reshape(-1), device=device)]).view(n, L, -1)
        if self.temporal is None:
            return local.mean(1)
        return self.temporal(local + self.pos).mean(1)


def sampler(allowed, rng):
    ok = np.array([allowed[SEQ[t]].all() for t in TRIALS])
    idx = np.flatnonzero(ok)
    by_tex = {}
    for i in idx:
        by_tex.setdefault(T_TEX[i], []).append(i)

    def seq(i):
        rows = SEQ[TRIALS[i]]
        s = rng.integers(len(rows) - L + 1)
        return rows[s : s + L]

    def draw(n):
        a, b = [], []
        for _ in range(n):
            i = idx[rng.integers(len(idx))]
            pool = [j for j in by_tex[T_TEX[i]] if T_SUBJ[j] != T_SUBJ[i]]
            j = pool[rng.integers(len(pool))]
            a.append(seq(i))
            b.append(seq(j))
        return np.stack(a), np.stack(b)
    return draw


def train(arm, allowed, seed, steps=3000, batch=32, return_net=False):
    torch.manual_seed(seed)
    draw = sampler(allowed, np.random.default_rng(seed + 100))
    net, proj, sigreg = Hier(arm == "J16").to(device), CNN.projector().to(device), H.SlicedEppsPulley().to(device)
    params = list(net.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    for _ in range(steps):
        a, b = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = proj(net(np.concatenate([a, b]))).float()
            za, zb = z[:batch], z[batch:]
            c = (za + zb) / 2
            loss = ((za - c).square().mean(1) + (zb - c).square().mean(1)).mean() / 2 + 0.02 * sigreg(z)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    net.eval()
    Z = np.zeros((len(D.AUDIO), 256), dtype=np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(0, len(TRIALS), 64):
            ts = TRIALS[k : k + 64]
            halves = [np.stack([SEQ[t][h * L : (h + 1) * L] for t in ts]) for h in (0, 1)]
            v = (net(halves[0]).float() + net(halves[1]).float()).cpu().numpy() / 2
            for t, vec in zip(ts, v):
                Z[SEQ[t]] = vec  # every window of the trial carries the trial vector (trial means are then exact)
    assert np.isfinite(Z).all()
    return (Z, net) if return_net else Z


def run():
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    for seed in [0, 1, 2]:
        for arm in ARMS:
            for r, (people, textures) in enumerate(j12.rotations()):
                out = OUT / "runs" / f"{arm}_rot{r}_{seed}.csv"
                if out.exists():
                    continue
                allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
                res, rank = j12.retrieval(train(arm, allowed, seed), people, textures)
                res.assign(method=arm, rotation=r, seed=seed, rank=rank).to_csv(out, index=False)
                print("done J12 protocol", arm, r, seed, flush=True)
            for f, held in enumerate(D.folds()):
                out = OUT / "runs" / f"{arm}_fold{f}_{seed}.dev"
                if out.exists():
                    continue
                D.evaluate(train(arm, ~np.isin(D.subject, held), seed), held).assign(method=arm, seed=seed, fold=f).to_csv(out, index=False)
                print("done J6-Dev protocol", arm, f, seed, flush=True)
    summary()


def summary():
    t = pd.concat(pd.read_csv(p) for p in sorted((OUT / "runs").glob("*.csv")))
    j = Path("results/physical_jepa/j12/runs")
    ref = pd.concat(pd.read_csv(p) for p in sorted(list(j.glob("J12-SUP_*.csv")) + list(j.glob("J12-J6_*.csv"))))
    t = pd.concat([t, ref])
    cells = t.groupby(["method", "rotation", "query person", "texture"]).correct.mean().unstack(0).reset_index()
    rng = np.random.default_rng(0)
    rows = []
    for a, c in [("J16", "J16-mean"), ("J16", "J12-J6"), ("J16", "J12-SUP"), ("J16-mean", "J12-J6")]:
        sub = cells.dropna(subset=[a, c])
        boot = [(p[a] - p[c]).mean() for p in (sub.iloc[rng.integers(0, len(sub), len(sub))] for _ in range(2000))]
        rows.append({"arm": a, "control": c, "top1 arm": sub[a].mean(), "top1 control": sub[c].mean(), "diff": (sub[a] - sub[c]).mean(),
                     "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5), "beats": np.percentile(boot, 2.5) > 0})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "J16_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(t.groupby("method")[["correct", "rank"]].mean().round(3).to_string())
    dev = list((OUT / "runs").glob("*.dev"))
    if dev:
        d = pd.concat(pd.read_csv(p) for p in dev)
        d["correct"] = d.texture == d.answer
        d.groupby("method").apply(lambda g: g.groupby("texture").correct.mean().mean()).rename("J6-Dev bacc").to_csv(OUT / "J16_dev.csv")
        print(pd.read_csv(OUT / "J16_dev.csv").round(3).to_string(index=False))


def smoke():
    print("trials", len(TRIALS), "windows per trial", sorted({len(v) for v in SEQ.values()}),
          "ordered", all((np.diff(D.d["start"][v]) > 0).all() for v in SEQ.values()))
    people, textures = j12.rotations()[0]
    allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
    a, b = sampler(allowed, np.random.default_rng(0))(500)
    print("same texture", (D.texture[a[:, 0]] == D.texture[b[:, 0]]).mean(), "other person", (D.subject[a[:, 0]] != D.subject[b[:, 0]]).mean(),
          "held rows", int((~allowed[a]).sum() + (~allowed[b]).sum()))
    for arm in ARMS:
        res, rank = j12.retrieval(train(arm, allowed, 0, steps=20), people, textures)
        print("smoke", arm, len(res), round(rank, 1), flush=True)


if __name__ == "__main__":
    {"smoke": smoke, "run": run, "summary": summary}[sys.argv[1]]()
