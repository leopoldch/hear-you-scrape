"""J17a of physical_jepa/plan.md (pre-registration 6b0f83a): distributional JEPA, mu + sigma vs capacity-matched mu.

python physical_jepa/j17.py smoke    20 steps of each arm, probe shapes
python physical_jepa/j17.py run      2 arms x 10 J12 rotations x 3 seeds (resumable; weights and vectors saved), then the summary
Output: results/physical_jepa/j17/{runs/*.csv, runs/*.gesture, J17_summary.csv, J17_gesture.csv}, ~/hys-models/j17/
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import devillard as D  # noqa: E402
import j12  # noqa: E402
import j16  # noqa: E402

CNN, H, device = D.CNN, D.H, D.device
OUT = Path("results/physical_jepa/j17")
MODELS = Path.home() / "hys-models/j17"
ARMS = ["J17a", "J17-mu"]
L = j16.L
cond = pd.DataFrame({"v": D.d["speed"].astype(float), "f": D.d["force"].astype(float), "s": D.subject})
cond[["v", "f"]] = cond.groupby("s")[["v", "f"]].transform(lambda x: (x - x.mean()) / (x.std() + 1e-12))
V, F = cond.v.to_numpy(), cond.f.to_numpy()


class Dist(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.cnn = CNN.SmallCNN()
        self.mlp = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 256))

    def stats(self, rows):
        n = rows.shape[0]
        local = self.cnn(D.AUDIO[torch.as_tensor(rows.reshape(-1), device=device)]).float().view(n, L, -1)
        return local.mean(1), local.std(1, unbiased=False)

    def forward(self, rows):
        mu, sd = self.stats(rows)
        return self.mlp(torch.cat([mu, sd if self.arm == "J17a" else mu], 1))


def train(arm, allowed, seed, steps=3000, batch=32):
    torch.manual_seed(seed)
    draw = j16.sampler(allowed, np.random.default_rng(seed + 100))
    net, proj, sigreg = Dist(arm).to(device), CNN.projector().to(device), H.SlicedEppsPulley().to(device)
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
    return net


def sequences(net, trials):
    """Every sequence of 8 consecutive windows of the given trials: (trial, start, z, mu, sigma, mean v, mean F)."""
    rows, z, mu, sd = [], [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for t in trials:
            seq = j16.SEQ[t]
            starts = np.arange(len(seq) - L + 1)
            r = np.stack([seq[s : s + L] for s in starts])
            z.append(net(r).float().cpu().numpy())
            m, s_ = net.stats(r)
            mu.append(m.cpu().numpy())
            sd.append(s_.cpu().numpy())
            for s, rr in zip(starts, r):
                rows.append({"trial": t, "start": s, "subject": D.subject[rr[0]], "v": V[rr].mean(), "f": F[rr].mean()})
    return pd.DataFrame(rows), np.concatenate(z), np.concatenate(mu), np.concatenate(sd)


def trial_vectors(net):
    Z = np.zeros((len(D.AUDIO), 256), dtype=np.float32)
    T = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(0, len(j16.TRIALS), 64):
            ts = j16.TRIALS[k : k + 64]
            halves = [np.stack([j16.SEQ[t][h * L : (h + 1) * L] for t in ts]) for h in (0, 1)]
            v = (net(halves[0]).float() + net(halves[1]).float()).cpu().numpy() / 2
            for t, vec in zip(ts, v):
                Z[j16.SEQ[t]] = vec
                T[t] = vec
    return Z, T


def gesture_r2(meta, X):
    """Ridge (alpha 1) from X to mean v and mean F, cross-validated by person (held-out people of the rotation)."""
    out = {}
    ok = np.isfinite(meta.v.to_numpy()) & np.isfinite(meta.f.to_numpy())  # speed/force missing in some windows (prep: NaN)
    meta, X = meta[ok].reset_index(drop=True), X[ok]
    people = meta.subject.unique()
    for col in ["v", "f"]:
        pred = np.zeros(len(meta))
        for p in people:
            tr, te = (meta.subject != p).to_numpy(), (meta.subject == p).to_numpy()
            pred[te] = Ridge(alpha=1.0).fit(X[tr], meta[col][tr]).predict(X[te])
        out[col] = r2_score(meta[col], pred)
    return out


def run():
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    zs = {}
    for seed in [0, 1, 2]:
        for r, (people, textures) in enumerate(j12.rotations()):
            for arm in ARMS:
                out = OUT / "runs" / f"{arm}_rot{r}_{seed}.csv"
                if out.exists():
                    continue
                allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
                net = train(arm, allowed, seed)
                torch.save(net.state_dict(), MODELS / f"{arm}_rot{r}_{seed}.pt")
                Z, T = trial_vectors(net)
                np.savez(MODELS / f"{arm}_rot{r}_{seed}_trials.npz", trial=np.array(list(T)), z=np.stack(list(T.values())).astype(np.float16))
                res, rank = j12.retrieval(Z, people, textures)
                res.assign(method=arm, rotation=r, seed=seed, rank=rank).to_csv(out, index=False)
                test = [t for t in j16.TRIALS if D.subject[j16.SEQ[t][0]] in people]
                meta, z, mu, sd = sequences(net, test)
                np.savez(MODELS / f"{arm}_rot{r}_{seed}_testseq.npz", z=z.astype(np.float16), mu=mu.astype(np.float16), sd=sd.astype(np.float16))
                g = {"z": gesture_r2(meta, z)}
                if arm == "J17a":
                    g["sigma"], g["mu"] = gesture_r2(meta, sd), gesture_r2(meta, mu)
                pd.DataFrame([{"arm": arm, "rotation": r, "seed": seed, "features": k, "R2 v": v["v"], "R2 F": v["f"]} for k, v in g.items()]).to_csv(
                    OUT / "runs" / f"{arm}_rot{r}_{seed}.gesture", index=False)
                print("done", arm, r, seed, flush=True)
    summary()


def summary():
    t = pd.concat(pd.read_csv(p) for p in sorted((OUT / "runs").glob("*.csv")))
    ref = pd.concat(pd.read_csv(p) for p in sorted(Path("results/physical_jepa/j16/runs").glob("J16-mean_rot*.csv")))
    t = pd.concat([t, ref])
    cells = t.groupby(["method", "rotation", "query person", "texture"]).correct.mean().unstack(0).reset_index()
    rng = np.random.default_rng(0)
    rows = []
    for a, c in [("J17a", "J17-mu"), ("J17a", "J16-mean"), ("J17-mu", "J16-mean")]:
        sub = cells.dropna(subset=[a, c])
        boot = [(p[a] - p[c]).mean() for p in (sub.iloc[rng.integers(0, len(sub), len(sub))] for _ in range(2000))]
        rows.append({"arm": a, "control": c, "top1 arm": sub[a].mean(), "top1 control": sub[c].mean(), "diff": (sub[a] - sub[c]).mean(),
                     "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5), "beats": np.percentile(boot, 2.5) > 0, "cells": len(sub)})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "J17_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(t.groupby("method")[["correct", "rank"]].mean().round(3).to_string())
    g = pd.concat(pd.read_csv(p) for p in sorted((OUT / "runs").glob("*.gesture")))
    gs = g.groupby(["arm", "features"])[["R2 v", "R2 F"]].mean()
    gs.to_csv(OUT / "J17_gesture.csv")
    print(gs.round(3).to_string())
    za, zm = gs.loc[("J17a", "z")], gs.loc[("J17-mu", "z")]
    flag = bool(s.iloc[0].beats and max(za["R2 v"] - zm["R2 v"], za["R2 F"] - zm["R2 F"]) > 0.05)
    print("criterion J17a > J17-mu:", bool(s.iloc[0].beats), "| gesture flag:", flag)


def smoke():
    people, textures = j12.rotations()[0]
    allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
    for arm in ARMS:
        net = train(arm, allowed, 0, steps=20)
        print(arm, "parameters", sum(p.numel() for p in net.parameters()))
        Z, T = trial_vectors(net)
        res, rank = j12.retrieval(Z, people, textures)
        test = [t for t in j16.TRIALS if D.subject[j16.SEQ[t][0]] in people][::5]
        meta, z, mu, sd = sequences(net, test)
        print("smoke", arm, len(res), round(rank, 1), z.shape, sd.shape, gesture_r2(meta, sd) if arm == "J17a" else gesture_r2(meta, z), flush=True)


if __name__ == "__main__":
    {"smoke": smoke, "run": run, "summary": summary}[sys.argv[1]]()
