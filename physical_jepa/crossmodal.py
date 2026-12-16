"""J9-Dev of physical_jepa/plan.md (addendum 15/12 13:15, commit d68753b): sound <-> vibration of the same contact.

python physical_jepa/crossmodal.py smoke    20 steps of every arm
python physical_jepa/crossmodal.py j9dev    5 person folds x 3 seeds x 3 arms (resumable), then the summary
Two E1 encoders from scratch (sound: microphone channel 0; vibration: finger accelerometer channel 2), each with its
projector; L_AV = 1/2 [|P_av(z_a) - z_v|^2 + |P_va(z_v) - z_a|^2] / 128 with P = P1 (residual MLP, hidden 512),
+ 0.02 SIGReg on z_a and on z_v. Only the sound encoder is evaluated (sound is the only input at inference), with
the measure of J6-Dev (texture of held-out people, nearest centroid on trial means).
Arms: AV-sync (the same 0.5 s window), AV-surface (same person and texture, another trial), AV-random (control).
Output: results/physical_jepa/devillard/runs/<arm>_<seed>_<fold>.csv, J9dev_summary.csv, J9dev_retrieval.csv
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import devillard as D  # noqa: E402  (Devillard windows, folds, evaluation, encoder and SIGReg modules)

CNN, H, device = D.CNN, D.H, D.device
VIB = torch.tensor(D.d["vibration"][:, 0], device=device)  # channel 2 of the Kistler (first vibration channel)
ARMS = ["AV-sync", "AV-surface", "AV-random"]


class Residual(nn.Module):
    def __init__(self, d=128, hidden=512):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, z):
        return z + self.l2(nn.functional.gelu(self.l1(z)))


def sampler(arm, allowed, rng):
    idx = np.flatnonzero(allowed)
    by_cell = {}
    for i in idx:
        by_cell.setdefault((D.subject[i], D.texture[i]), []).append(i)

    def draw(n):
        a = idx[rng.integers(len(idx), size=n)]
        if arm == "AV-sync":
            return a, a.copy()
        b = np.empty(n, int)
        for k, i in enumerate(a):
            if arm == "AV-random":
                b[k] = idx[rng.integers(len(idx))]
            else:  # same person and texture, another trial
                pool = [j for j in by_cell[(D.subject[i], D.texture[i])] if D.trial_id[j] != D.trial_id[i]]
                b[k] = pool[rng.integers(len(pool))]
        return a, b
    return draw


def train(arm, allowed, seed, steps=3000, batch=128):
    torch.manual_seed(seed)
    draw = sampler(arm, allowed, np.random.default_rng(seed + 100))
    ea, ev = CNN.SmallCNN().to(device), CNN.SmallCNN().to(device)
    pa, pv = CNN.projector().to(device), CNN.projector().to(device)
    av, va = Residual().to(device), Residual().to(device)
    sigreg = H.SlicedEppsPulley().to(device)
    params = [p for m in (ea, ev, pa, pv, av, va) for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    for _ in range(steps):
        a, b = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            za, zv = pa(ea(D.AUDIO[a])).float(), pv(ev(VIB[b])).float()
            loss = ((av(za) - zv).square().mean(1) + (va(zv) - za).square().mean(1)).mean() / 2 \
                + 0.02 * sigreg(za) + 0.02 * sigreg(zv)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    ea.eval()
    ev.eval()
    pa.eval()
    pv.eval()
    av.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Z = np.concatenate([ea(D.AUDIO[i : i + 1024]).float().cpu().numpy() for i in range(0, len(D.AUDIO), 1024)])
        PA = np.concatenate([av(pa(ea(D.AUDIO[i : i + 1024]))).float().cpu().numpy() for i in range(0, len(D.AUDIO), 1024)])
        ZV = np.concatenate([pv(ev(VIB[i : i + 1024])).float().cpu().numpy() for i in range(0, len(VIB), 1024)])
    assert np.isfinite(Z).all()
    return Z, PA, ZV


def retrieval(PA, ZV, held, rng, candidates=64, queries=2000):
    """Held-out people: rank of the synchronous vibration among 64 windows (itself + 63 random), predicted from sound."""
    rows = np.flatnonzero(np.isin(D.subject, held))
    q = rng.choice(rows, min(queries, len(rows)), replace=False)
    pa = PA / (np.linalg.norm(PA, axis=1, keepdims=True) + 1e-12)
    zv = ZV / (np.linalg.norm(ZV, axis=1, keepdims=True) + 1e-12)
    top1 = []
    for i in q:
        others = rng.choice(rows[rows != i], candidates - 1, replace=False)
        s = zv[np.r_[i, others]] @ pa[i]
        top1.append(float(s[0] > s[1:].max()))
    return float(np.mean(top1))


def j9dev():
    (D.OUT / "runs").mkdir(parents=True, exist_ok=True)
    ret = []
    for seed in [0, 1, 2]:
        for f, held in enumerate(D.folds()):
            for arm in ARMS:
                out = D.OUT / "runs" / f"{arm}_{seed}_{f}.csv"
                if out.exists():
                    continue
                Z, PA, ZV = train(arm, ~np.isin(D.subject, held), seed)
                D.evaluate(Z, held).assign(method=arm, seed=seed, fold=f).to_csv(out, index=False)
                ret.append({"arm": arm, "seed": seed, "fold": f,
                            "sync vibration top-1 of 64 (chance 1/64)": retrieval(PA, ZV, held, np.random.default_rng(seed))})
                pd.DataFrame([ret[-1]]).to_csv(D.OUT / "runs" / f"{arm}_{seed}_{f}.retrieval", index=False)
                print("done", arm, seed, f, ret[-1], flush=True)
    r = pd.concat(pd.read_csv(p) for p in sorted((D.OUT / "runs").glob("AV-*.retrieval")))
    r.to_csv(D.OUT / "J9dev_retrieval.csv", index=False)
    summary()


def summary():
    t = pd.concat(pd.read_csv(p) for p in sorted((D.OUT / "runs").glob("*.csv")))
    t["correct"] = t.texture == t.answer
    cells = t.groupby(["method", "texture", "subject"]).correct.mean().unstack(0).reset_index()
    bacc = lambda c, col: c.groupby("texture")[col].mean().mean()  # noqa: E731
    rng = np.random.default_rng(0)
    rows = []
    for arm, ctrl in [("AV-sync", "AV-random"), ("AV-sync", "AV-surface"), ("AV-surface", "AV-random"), ("AV-sync", "Dev-J0m"),
                      ("AV-sync", "Dev-J5")]:
        if arm not in cells or ctrl not in cells:
            continue
        boot = [bacc(p, arm) - bacc(p, ctrl) for p in (cells.iloc[rng.integers(0, len(cells), len(cells))] for _ in range(2000))]
        rows.append({"arm": arm, "control": ctrl, "bacc arm": bacc(cells, arm), "bacc control": bacc(cells, ctrl),
                     "diff": bacc(cells, arm) - bacc(cells, ctrl), "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5)})
    s = pd.DataFrame(rows)
    s["beats"] = s.low > 0
    s.to_csv(D.OUT / "J9dev_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    main = s[(s.arm == "AV-sync") & s.control.isin(["AV-random", "AV-surface"])]
    print("criterion (sync beats random AND same-surface):", bool(len(main) == 2 and main.beats.all()))
    r = D.OUT / "J9dev_retrieval.csv"
    if r.exists():
        print(pd.read_csv(r).groupby("arm").mean(numeric_only=True).round(3).to_string())


def smoke():
    held = D.folds()[0]
    for arm in ARMS:
        Z, PA, ZV = train(arm, ~np.isin(D.subject, held), 0, steps=20)
        print("smoke", arm, Z.shape, PA.shape, ZV.shape, len(D.evaluate(Z, held)),
              retrieval(PA, ZV, held, np.random.default_rng(0), queries=50), flush=True)


if __name__ == "__main__":
    {"smoke": smoke, "j9dev": j9dev, "summary": summary}[sys.argv[1]]()
