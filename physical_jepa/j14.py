"""J14 of physical_jepa/plan.md (addendum 16/12, commit 19b9acf): multi-view LeJEPA on Devillard (K people per texture).

python physical_jepa/j14.py smoke    20 steps of each K on rotation 0 and person fold 0
python physical_jepa/j14.py run      K in {2,4,6,8} x 3 seeds x (10 J12 rotations + 5 J6-Dev folds), resumable, then the summary
Output: results/physical_jepa/j14/{runs/*.csv, J14_summary.csv, J14_curve.csv}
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
OUT = Path("results/physical_jepa/j14")
KS = [2, 4, 6, 8]
VIEWS = 256


def sampler(K, allowed, rng):
    """Groups of K windows of the same texture, each from a different (training) person, random trial of that person."""
    idx = np.flatnonzero(allowed)
    cell = pd.Series(idx).groupby([D.texture[idx], D.subject[idx]]).apply(np.array).to_dict()
    people_of = {}
    for t, s in cell:
        people_of.setdefault(t, []).append(s)
    textures = sorted(people_of)

    def draw(groups):
        out = np.empty((groups, K), int)
        for g in range(groups):
            t = textures[rng.integers(len(textures))]
            people = rng.choice(people_of[t], K, replace=False)
            out[g] = [cell[(t, p)][rng.integers(len(cell[(t, p)]))] for p in people]
        return out
    return draw


def train(K, allowed, seed, steps=3000):
    torch.manual_seed(seed)
    draw = sampler(K, allowed, np.random.default_rng(seed + 100))
    net, proj, sigreg = CNN.SmallCNN().to(device), CNN.projector().to(device), H.SlicedEppsPulley().to(device)
    params = list(net.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    groups = VIEWS // K
    for _ in range(steps):
        g = draw(groups)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = proj(net(D.AUDIO[g.reshape(-1)])).float()
            zg = z.view(groups, K, -1)
            loss = (zg - zg.mean(1, keepdim=True)).square().mean(2).mean() + 0.02 * sigreg(z)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    return j12.embed(net)


def run():
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    for seed in [0, 1, 2]:
        for K in KS:
            for r, (people, textures) in enumerate(j12.rotations()):
                out = OUT / "runs" / f"K{K}_rot{r}_{seed}.csv"
                if out.exists():
                    continue
                allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
                res, rank = j12.retrieval(train(K, allowed, seed), people, textures)
                res.assign(K=K, rotation=r, seed=seed, rank=rank).to_csv(out, index=False)
                print("done J12 protocol K", K, r, seed, round(rank, 1), flush=True)
            for f, held in enumerate(D.folds()):
                out = OUT / "runs" / f"K{K}_fold{f}_{seed}.dev"
                if out.exists():
                    continue
                D.evaluate(train(K, ~np.isin(D.subject, held), seed), held).assign(K=K, seed=seed, fold=f).to_csv(out, index=False)
                print("done J6-Dev protocol K", K, f, seed, flush=True)
    summary()


def summary():
    from scipy.stats import spearmanr
    t = pd.concat(pd.read_csv(p) for p in sorted((OUT / "runs").glob("*.csv")))
    sup = pd.concat(pd.read_csv(p) for p in sorted(Path("results/physical_jepa/j12/runs").glob("J12-SUP_*.csv")))
    t = pd.concat([t.assign(arm="K" + t.K.astype(str)), sup.assign(arm="SUP")])
    cells = t.groupby(["arm", "rotation", "query person", "texture"]).correct.mean().unstack(0).reset_index()
    rng = np.random.default_rng(0)

    def boot(fn, df):
        b = [fn(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(2000)]
        return np.percentile(b, 2.5), np.percentile(b, 97.5)
    rows = []
    for arm in [f"K{k}" for k in KS] + ["SUP"]:
        lo, hi = boot(lambda p: p[arm].mean(), cells)
        rows.append({"arm": arm, "top1": cells[arm].mean(), "low": lo, "high": hi,
                     "rank": t[t.arm == arm]["rank"].mean()})
    curve = pd.DataFrame(rows)
    curve.to_csv(OUT / "J14_curve.csv", index=False)
    comp = []
    for a, c in [("K8", "K2")] + [(f"K{k}", "SUP") for k in KS]:
        sub = cells.dropna(subset=[a, c])
        lo, hi = boot(lambda p: (p[a] - p[c]).mean(), sub)
        comp.append({"arm": a, "control": c, "diff": (sub[a] - sub[c]).mean(), "low": lo, "high": hi, "beats": lo > 0})
    long = cells.melt(id_vars=["rotation", "query person", "texture"], value_vars=[f"K{k}" for k in KS], var_name="arm", value_name="top1")
    rho = spearmanr(long.arm.str[1:].astype(int), long.top1)[0]
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "J14_summary.csv", index=False)
    dev = list((OUT / "runs").glob("*.dev"))
    if dev:
        d = pd.concat(pd.read_csv(p) for p in dev)
        d["correct"] = d.texture == d.answer
        d.groupby("K").apply(lambda g: g.groupby("texture").correct.mean().mean()).rename("J6-Dev bacc").to_csv(OUT / "J14_dev.csv")
        print(pd.read_csv(OUT / "J14_dev.csv").round(3).to_string(index=False))
    print(curve.round(3).to_string(index=False))
    print(comp.round(3).to_string(index=False))
    print("Spearman K vs top1 per cell:", round(rho, 3))
    print("collapse (rank < 10):", curve[curve["rank"] < 10].arm.tolist())


def smoke():
    people, textures = j12.rotations()[0]
    allowed = ~np.isin(D.subject, people) & ~np.isin(D.texture, textures)
    for K in KS:
        res, rank = j12.retrieval(train(K, allowed, 0, steps=20), people, textures)
        print("smoke J12 protocol K", K, len(res), round(rank, 1), flush=True)
    held = D.folds()[0]
    print("smoke J6-Dev protocol", len(D.evaluate(train(8, ~np.isin(D.subject, held), 0, steps=20), held)), flush=True)


if __name__ == "__main__":
    {"smoke": smoke, "run": run, "summary": summary}[sys.argv[1]]()
