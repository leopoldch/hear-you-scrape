"""J13 of physical_jepa/plan.md (addendum 16/12, commit 4c27885): pairs by distance of exploration conditions (Devillard).

python physical_jepa/j13.py smoke    distances, filter, 20 steps of each arm
python physical_jepa/j13.py run      4 arms x 3 seeds x (10 J12 rotations + 5 J6-Dev folds), resumable, then the summary
Output: results/physical_jepa/j13/{runs/*, J13_summary.csv, J13_dev.csv}
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import devillard as D  # noqa: E402
import j12  # noqa: E402

CNN, H, device = D.CNN, D.H, D.device
OUT = Path("results/physical_jepa/j13")
ARMS = ["J13a", "J13b", "J13c", "J13d"]

cond = pd.DataFrame({"v": D.d["speed"].astype(float), "f": D.d["force"].astype(float), "s": D.subject})
cond[["v", "f"]] = cond.groupby("s")[["v", "f"]].transform(lambda x: (x - x.mean()) / (x.std() + 1e-12))
V, F = cond.v.to_numpy(), cond.f.to_numpy()
QUALITY = (np.abs(V) <= 3) & (np.abs(F) <= 3)


def sampler(arm, allowed, rng, steps):
    idx = np.flatnonzero(allowed & QUALITY)
    by_tex = {t: idx[D.texture[idx] == t] for t in np.unique(D.texture[idx])}
    cand = {}  # anchor -> (candidates sorted by distance)
    for t, rows in by_tex.items():
        d = np.abs(V[rows, None] - V[None, rows]) + np.abs(F[rows, None] - F[None, rows]) + (D.subject[rows, None] != D.subject[None, rows])
        same_trial = D.trial_id[rows, None] == D.trial_id[None, rows]
        for k, i in enumerate(rows):
            ok = ~same_trial[k]
            order = np.argsort(d[k][ok], kind="stable")
            cand[i] = rows[ok][order]
    state = {"step": 0}

    def draw(n):
        a = idx[rng.integers(len(idx), size=n)]
        b = np.empty(n, int)
        q = 0.75 * min(state["step"], steps) / steps
        for k, i in enumerate(a):
            c = cand[i]
            m = len(c)
            lo, hi = {"J13a": (0, 0.25), "J13b": (0, 1), "J13c": (0.75, 1), "J13d": (q, q + 0.25)}[arm]
            s, e = int(lo * m), max(int(lo * m) + 1, int(math.ceil(hi * m)))
            b[k] = c[s:e][rng.integers(e - s)]
        state["step"] += 1
        return a, b
    return draw


def train(arm, allowed, seed, steps=3000, batch=128):
    torch.manual_seed(seed)
    draw = sampler(arm, allowed, np.random.default_rng(seed + 100), steps)
    net, proj, sigreg = CNN.SmallCNN().to(device), CNN.projector().to(device), H.SlicedEppsPulley().to(device)
    params = list(net.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    for _ in range(steps):
        a, b = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = proj(net(torch.cat([D.AUDIO[a], D.AUDIO[b]]))).float()
            za, zb = z[:batch], z[batch:]
            c = (za + zb) / 2
            loss = ((za - c).square().mean(1) + (zb - c).square().mean(1)).mean() / 2 + 0.02 * sigreg(z)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    return j12.embed(net)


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
    sup = pd.concat(pd.read_csv(p) for p in sorted(Path("results/physical_jepa/j12/runs").glob("J12-SUP_*.csv")))
    t = pd.concat([t, sup.assign(method="SUP")])
    cells = t.groupby(["method", "rotation", "query person", "texture"]).correct.mean().unstack(0).reset_index()
    rng = np.random.default_rng(0)
    rows = []
    for a, c in [("J13c", "J13a"), ("J13c", "J13b"), ("J13d", "J13b")] + [(x, "SUP") for x in ARMS]:
        sub = cells.dropna(subset=[a, c])
        boot = [(p[a] - p[c]).mean() for p in (sub.iloc[rng.integers(0, len(sub), len(sub))] for _ in range(2000))]
        rows.append({"arm": a, "control": c, "top1 arm": sub[a].mean(), "top1 control": sub[c].mean(), "diff": (sub[a] - sub[c]).mean(),
                     "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5), "beats": np.percentile(boot, 2.5) > 0})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "J13_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(t.groupby("method")[["correct", "rank"]].mean().round(3).to_string())
    dev = list((OUT / "runs").glob("*.dev"))
    if dev:
        d = pd.concat(pd.read_csv(p) for p in dev)
        d["correct"] = d.texture == d.answer
        d.groupby("method").apply(lambda g: g.groupby("texture").correct.mean().mean()).rename("J6-Dev bacc").to_csv(OUT / "J13_dev.csv")
        print(pd.read_csv(OUT / "J13_dev.csv").round(3).to_string(index=False))


def smoke():
    print("windows dropped by the quality filter:", int((~QUALITY).sum()), "of", len(QUALITY))
    people, textures = j12.rotations()[0]
    allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
    for arm in ARMS:
        draw = sampler(arm, allowed, np.random.default_rng(0), 3000)
        a, b = draw(2000)
        d = np.abs(V[a] - V[b]) + np.abs(F[a] - F[b]) + (D.subject[a] != D.subject[b])
        print(arm, "mean distance", round(d.mean(), 3), "other person", round((D.subject[a] != D.subject[b]).mean(), 3),
              "same texture", (D.texture[a] == D.texture[b]).mean(), "same trial", (D.trial_id[a] == D.trial_id[b]).mean(),
              "held rows", int((~allowed[a]).sum() + (~allowed[b]).sum()), flush=True)
        res, rank = j12.retrieval(train(arm, allowed, 0, steps=20), people, textures)
        print("smoke", arm, len(res), round(rank, 1), flush=True)


if __name__ == "__main__":
    {"smoke": smoke, "run": run, "summary": summary}[sys.argv[1]]()
