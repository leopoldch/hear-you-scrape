"""J8 of physical_jepa/plan.md (addendum 15/12 16:50, commit 28eb176): factorized material / setup (/ gesture) JEPA.

TWINS20=1 python physical_jepa/factorized.py amplitudes          gradient norm of each weighted term, 200 steps (no score)
TWINS20=1 python physical_jepa/factorized.py smoke               20 steps of every arm
TWINS20=1 python physical_jepa/factorized.py j8a J8a J8a-C1      LODO, 10 targets x 3 seeds (resumable), probe on z_mat
TWINS20=1 python physical_jepa/factorized.py measures J8a J8a-C1 representation measures of z_mat (no fold)
TWINS20=1 python physical_jepa/factorized.py dev                 J8b/J8c on Devillard (5 person folds x 3 seeds)
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402  (bench windows, graph samplers, probe, measures)

CNN, H, device = T.CNN, T.H, T.device
COEF = {"pred": 1.0, "mat": 0.5, "sigreg": 0.02, "action": 0.1, "decorr": 0.01}  # mission §6.6; amplitude check below


class Factorized(nn.Module):
    def __init__(self, gesture=0):
        super().__init__()
        self.net, self.proj = CNN.SmallCNN(), CNN.projector()
        self.mat, self.setup = nn.Linear(256, 128), nn.Linear(256, 64)
        self.pred = nn.Sequential(nn.Linear(128 + 64 + gesture, 512), nn.GELU(), nn.Linear(512, 128))
        self.action = nn.Linear(64, gesture - 1) if gesture else None  # u without its mask column


def context(model, windows, groups, owner, allowed_rows, rng):
    """Mean z_setup of 8 windows from 8 different surfaces of the group (setup), never the predicted surface.
    groups[i] = setup of item i; owner[i] = its surface; allowed_rows = rows the run may use (sources only)."""
    out = torch.empty(len(groups), 64, device=device)
    for g in np.unique(groups):
        pool_surfaces = np.unique(owner_of_rows[allowed_rows & (group_of_rows == g)])
        pick = rng.choice(pool_surfaces, min(9, len(pool_surfaces)), replace=False)
        rows = np.array([rng.choice(np.flatnonzero(allowed_rows & (owner_of_rows == s))) for s in pick])
        zs = model.setup(model.net(windows[rows]))  # (9, 64), with gradient: the setup branch learns
        for i in np.flatnonzero(groups == g):
            keep = pick != owner[i]
            keep = keep if (~keep).any() else np.arange(len(pick)) < 8
            out[i] = zs[torch.tensor(keep, device=device)].float().mean(0)
    return out


def step_losses(model, sigreg, windows, a, b, rng, allowed, u_a=None, u_b=None):
    feats = model.net(torch.cat([windows[a], windows[b]]))
    n = len(a)
    z = model.proj(feats).float()
    zm, zs = model.mat(feats).float(), model.setup(feats).float()
    ca = context(model, windows, group_of_rows[a], owner_of_rows[a], allowed, rng)
    cb = context(model, windows, group_of_rows[b], owner_of_rows[b], allowed, rng)
    ins_a, ins_b = [zm[:n], cb], [zm[n:], ca]
    if u_b is not None:
        ins_a.append(u_b)
        ins_b.append(u_a)
    pa, pb = model.pred(torch.cat(ins_a, 1)), model.pred(torch.cat(ins_b, 1))  # pa predicts z_B, pb predicts z_A
    losses = {"pred": ((pa - z[n:]).square().mean(1) + (pb - z[:n]).square().mean(1)).mean() / 2,
              "mat": (zm[:n] - zm[n:]).square().mean(1).mean(),
              "sigreg": sigreg(z)}
    if model.action is not None:
        u = torch.cat([u_a, u_b])
        mask = u[:, -1:]
        losses["action"] = (nn.functional.huber_loss(model.action(zs), u[:, :-1], reduction="none") * mask).sum() / (mask.sum() * u[:, :-1].shape[1] + 1e-9)
    return losses, zm, zs


def decorrelation(zm, zs):
    zm, zs = zm - zm.mean(0), zs - zs.mean(0)
    return ((zm.T @ zs) / (len(zm) - 1)).square().sum()


def fit(draw, windows, allowed, seed, terms, gesture_of=None, steps=3000, batch=128, report=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 100)
    model = Factorized(gesture=3 if gesture_of is not None else 0).to(device)
    sigreg = H.SlicedEppsPulley().to(device)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    norms = []
    for step in range(steps):
        a, b, _ = draw(batch)
        u_a = torch.tensor(gesture_of[a], dtype=torch.float32, device=device) if gesture_of is not None else None
        u_b = torch.tensor(gesture_of[b], dtype=torch.float32, device=device) if gesture_of is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses, zm, zs = step_losses(model, sigreg, windows, a, b, rng, allowed, u_a, u_b)
            if "decorr" in terms:
                losses["decorr"] = decorrelation(zm, zs)
        weighted = {k: COEF[k] * losses[k] for k in terms}
        if report and step % 20 == 0:
            enc = [p for p in model.net.parameters()]
            row = {}
            for k, v in weighted.items():
                g = torch.autograd.grad(v, enc, retain_graph=True, allow_unused=True)
                row[k] = float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None)))
                row[k + " value"] = float(v)
            norms.append(row)
        loss = sum(weighted.values())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    if report:
        return pd.DataFrame(norms)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Z = np.concatenate([model.mat(model.net(windows[i : i + 1024])).float().cpu().numpy() for i in range(0, len(windows), 1024)])
        S = np.concatenate([model.setup(model.net(windows[i : i + 1024])).float().cpu().numpy() for i in range(0, len(windows), 1024)])
    assert np.isfinite(Z).all()
    return Z, S


# ------------------------------------------------------------------ bench (J8a)
group_of_rows, owner_of_rows = T.dataset, T.surface
BENCH_TERMS = ["pred", "mat", "sigreg"]


def bench_allowed(target):
    """The windows J7 trains on: every dataset except the target and its partner (train.fold_edges)."""
    return ~np.isin(T.dataset, [target] + list(H.partner(target)))


def j8a(arms):
    folder = T.OUT / "lodo"
    for arm in arms:
        (folder / arm).mkdir(parents=True, exist_ok=True)
        base = "J7b" if arm == "J8a" else "C1"
        for seed in [0, 1, 2]:
            for target in T.TARGETS:
                done = folder / arm / f"{target}_{seed}.csv"
                if done.exists():
                    continue
                draw = T.sampler_for(base, target, np.random.default_rng(seed))
                Z, _ = fit(draw, CNN.WINDOWS, bench_allowed(target), seed, BENCH_TERMS)
                ans = T.probe(H.recording_means(Z), target)
                ans.assign(method=arm, target=target, seed=seed).to_csv(done, index=False)
                print("done", arm, target, seed, flush=True)


def bench_measures(arms):
    folder = T.OUT / "measures"
    for arm in arms:
        base = "J7b" if arm == "J8a" else "C1"
        rows = []
        for s in [0, 1, 2]:
            Z, _ = fit(T.sampler_for(base, "(none)", np.random.default_rng(s)), CNN.WINDOWS, np.ones(len(T.info), bool), s, BENCH_TERMS)
            rows.append(T.measures_of(Z, f"{arm} (z_mat) seed {s}"))
        pd.DataFrame(rows).to_csv(folder / f"{arm}.csv", index=False)
        print(pd.DataFrame(rows).round(3).to_string(), flush=True)


def amplitudes():
    draw = T.sampler_for("J7b", "Cluster", np.random.default_rng(0))
    t = fit(draw, CNN.WINDOWS, bench_allowed("Cluster"), 0, BENCH_TERMS, steps=200, report=True)
    print("bench J8a, gradient norm on the encoder of each weighted term (mean over steps 0-200):")
    print(t.mean().round(4).to_string())
    t.to_csv(T.OUT / "J8a_amplitudes.csv", index=False)


def smoke():
    for arm, base in [("J8a", "J7b"), ("J8a-C1", "C1")]:
        Z, S = fit(T.sampler_for(base, "Cluster", np.random.default_rng(0)), CNN.WINDOWS, bench_allowed("Cluster"), 0, BENCH_TERMS, steps=20)
        print("smoke", arm, Z.shape, S.shape, flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    {"amplitudes": amplitudes, "smoke": smoke}.get(c, lambda: None)()
    if c == "j8a":
        j8a(sys.argv[2:])
    elif c == "measures":
        bench_measures(sys.argv[2:])
