"""AJ2 of physical_jepa/plan.md (addendum 16/12, commit 9e66b88): Action-JEPA on raw Cluster.

TWINS20=1 python physical_jepa/aj2.py smoke      split, pairs, 20 steps of each arm, evaluation shapes
TWINS20=1 python physical_jepa/aj2.py run        5 folds x 3 seeds x 2 arms (checks 1-3), then 2 x 3 transfer encoders
                                                 (check 4, strict LODO probe on 9 targets), resumable; then the summary
Output: results/physical_jepa/aj2/{pairs/*.csv, AJ2_checks.csv}, results/physical_jepa/lodo/AJ2*/, ~/hys-models/aj2/*.pt
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402  (bench windows, probe, E1, SIGReg)

CNN, H, device = T.CNN, T.H, T.device
OUT = Path("results/physical_jepa/aj2")
MODELS = Path.home() / "hys-models/aj2"
ARMS = ["AJ2", "AJ2-noact"]

d = np.load(Path.home() / "hys-prep/aj2_cluster.npz", allow_pickle=True)
X = torch.tensor(d["windows"], dtype=torch.float16, device=device)
TEX, DIR, VEL, FOR = d["texture"], d["direction"], d["velocity"], d["force"]
ACQ = d["acquisition"]
COMBO = np.array([f"{a}_{b}_{c}" for a, b, c in zip(DIR, VEL, FOR)])
U = np.stack([(VEL - 40) / np.std([20, 30, 40, 50, 60]), (FOR - 750) / 250.0, np.sin(np.deg2rad(DIR)), np.cos(np.deg2rad(DIR))], 1).astype(np.float32)
U_T = torch.tensor(U, device=device)
ROWS_OF_ACQ = pd.Series(np.arange(len(ACQ))).groupby(ACQ).apply(np.array).to_dict()
ACQ_META = pd.DataFrame({"acq": ACQ, "tex": TEX, "combo": COMBO}).drop_duplicates("acq").set_index("acq")


def split():
    rng = np.random.default_rng(0)
    combos = sorted(set(COMBO))
    while True:
        held = set(rng.choice(combos, 16, replace=False))
        seen = [c.split("_") for c in combos if c not in held]
        if all(len({s[i] for s in seen}) == n for i, n in [(0, 8), (1, 5), (2, 2)]):
            break
    tex = np.array(sorted(set(TEX)))
    rng.shuffle(tex)
    return held, [set(tex[k::5]) for k in range(5)]


HELD, FOLDS = split()


class Predictor(nn.Module):
    def __init__(self, action):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 64)) if action else None
        self.net = nn.Sequential(nn.Linear(128 + (128 if action else 0), 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 128))

    def forward(self, za, ua, ub):
        if self.phi is None:
            return self.net(za)
        return self.net(torch.cat([za, self.phi(ua), self.phi(ub)], 1))


def sampler(textures, combos_ok, rng):
    ok = np.isin(TEX, list(textures)) & np.isin(COMBO, list(combos_ok))
    idx = np.flatnonzero(ok)
    acqs_of_tex = pd.Series(ACQ[idx]).groupby(TEX[idx]).unique().to_dict()

    def draw(n):
        a = idx[rng.integers(len(idx), size=n)]
        b = np.empty(n, int)
        for k, i in enumerate(a):
            pool = acqs_of_tex[TEX[i]]
            q = pool[rng.integers(len(pool))]
            while q == ACQ[i]:
                q = pool[rng.integers(len(pool))]
            r = ROWS_OF_ACQ[q]
            b[k] = r[rng.integers(len(r))]
        return a, b
    return draw


def train(arm, textures, combos_ok, seed, steps=3000, batch=128):
    torch.manual_seed(seed)
    draw = sampler(textures, combos_ok, np.random.default_rng(seed + 100))
    net, proj, sigreg = CNN.SmallCNN().to(device), CNN.projector().to(device), H.SlicedEppsPulley().to(device)
    pred = Predictor(arm == "AJ2").to(device)
    params = list(net.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    for _ in range(steps):
        a, b = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = proj(net(torch.cat([X[a], X[b]]))).float()
            za, zb = z[:batch], z[batch:]
            p = pred(za, U_T[a], U_T[b]).float()
            loss = (p - zb).square().mean(1).mean() + 0.02 * sigreg(z)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    for m in (net, proj, pred):
        m.eval()
    return net, proj, pred


def test_pairs(fold):
    """Fixed test pairs of a fold (seed 0): context = seen combo, target = held combo ('novel') or seen combo ('seen')."""
    rng = np.random.default_rng(0)
    texs = sorted(FOLDS[fold])
    m = ACQ_META[ACQ_META.tex.isin(texs)]
    rows = []
    for t in texs:
        mt = m[m.tex == t]
        ctx = mt[~mt.combo.isin(HELD)].index.to_numpy()
        for kind, targets in [("novel", mt[mt.combo.isin(HELD)].index.to_numpy()),
                              ("seen", rng.choice(mt[~mt.combo.isin(HELD)].index.to_numpy(), 32, replace=False))]:
            for q in targets:
                c = ctx[rng.integers(len(ctx))]
                while c == q:
                    c = ctx[rng.integers(len(ctx))]
                ra, rb = ROWS_OF_ACQ[c], ROWS_OF_ACQ[q]
                rows.append({"tex": t, "kind": kind, "a": ra[rng.integers(len(ra))], "b": rb[rng.integers(len(rb))]})
    p = pd.DataFrame(rows)
    # check 1: u_b of another pair of the same kind with a different combo
    p["b_shuf"] = p.b
    for kind, g in p.groupby("kind"):
        for i in g.index:
            j = g.index[rng.integers(len(g))]
            while COMBO[p.b[j]] == COMBO[p.b[i]]:
                j = g.index[rng.integers(len(g))]
            p.loc[i, "b_shuf"] = p.b[j]
    # check 2: a window of another fold texture with the same combo as the context
    by = pd.Series(np.arange(len(ACQ))[np.isin(TEX, texs)]).groupby([COMBO[np.isin(TEX, texs)], TEX[np.isin(TEX, texs)]]).apply(np.array).to_dict()
    alt = []
    for r in p.itertuples():
        others = [t for t in texs if t != r.tex and (COMBO[r.a], t) in by]
        pool = by[(COMBO[r.a], others[rng.integers(len(others))])]
        alt.append(pool[rng.integers(len(pool))])
    p["a_surf"] = alt
    return p


def embed(net, proj, rows):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat([proj(net(X[torch.as_tensor(rows[i : i + 1024], device=device)])).float() for i in range(0, len(rows), 1024)])


def evaluate(arm, model, fold, train_textures):
    net, proj, pred = model
    p = test_pairs(fold)
    za, zb, zs = embed(net, proj, p.a.to_numpy()), embed(net, proj, p.b.to_numpy()), embed(net, proj, p.a_surf.to_numpy())
    ua, ub, ubs = U_T[p.a.to_numpy()], U_T[p.b.to_numpy()], U_T[p.b_shuf.to_numpy()]
    # additive: z = W phi_lin(u) fitted on training-fold windows (seen combos), least squares
    tr = np.flatnonzero(np.isin(TEX, list(train_textures)) & ~np.isin(COMBO, list(HELD)))
    tr = np.random.default_rng(0).choice(tr, min(20000, len(tr)), replace=False)
    ztr = embed(net, proj, tr)
    lin = lambda r: torch.cat([U_T[r], torch.ones(len(r), 1, device=device)], 1)  # noqa: E731
    W = torch.linalg.lstsq(lin(tr), ztr).solution
    with torch.no_grad():
        preds = {"model": pred(za, ua, ub).float(), "act_shuffled": pred(za, ua, ubs).float(), "surf_shuffled": pred(zs, U_T[p.a_surf.to_numpy()], ub).float(),
                 "identity": za, "additive": za + (lin(p.b.to_numpy()) - lin(p.a.to_numpy())) @ W}
    out = p[["tex", "kind"]].copy()
    for kind in ["novel", "seen"]:
        k = torch.as_tensor((p.kind == kind).to_numpy(), device=device)
        var = (zb[k] - zb[k].mean(0)).square().sum(1).mean()
        for name, z in preds.items():
            out.loc[(p.kind == kind).to_numpy(), "e_" + name] = ((z[k] - zb[k]).square().sum(1) / var).cpu().numpy()
    return out


def run():
    (OUT / "pairs").mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    seen = set(COMBO) - HELD
    for seed in [0, 1, 2]:
        for fold in range(5):
            train_textures = set(TEX) - FOLDS[fold]
            for arm in ARMS:
                out = OUT / "pairs" / f"{arm}_{fold}_{seed}.csv"
                if out.exists():
                    continue
                model = train(arm, train_textures, seen, seed)
                evaluate(arm, model, fold, train_textures).assign(arm=arm, fold=fold, seed=seed).to_csv(out, index=False)
                print("done checks", arm, fold, seed, flush=True)
    for seed in [0, 1, 2]:
        for arm in ARMS:
            folder = T.OUT / "lodo" / arm
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / f"Phone F_{seed}.csv").exists():
                continue
            net, proj, pred = train(arm, set(TEX), set(COMBO), seed)
            torch.save({"net": net.state_dict(), "proj": proj.state_dict(), "pred": pred.state_dict()}, MODELS / f"{arm}_{seed}.pt")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                Z = np.concatenate([net(CNN.WINDOWS[i : i + 1024]).float().cpu().numpy() for i in range(0, len(CNN.WINDOWS), 1024)])
            means = H.recording_means(Z)
            for target in T.TARGETS:
                if target == "Cluster":  # Cluster is the pretraining source
                    (folder / f"Cluster_{seed}.not_computable").write_text("Cluster is the AJ2 pretraining source\n")
                    continue
                T.probe(means, target).assign(method=arm, target=target, seed=seed).to_csv(folder / f"{target}_{seed}.csv", index=False)
            print("done transfer", arm, seed, flush=True)
    summary()


def summary():
    t = pd.concat(pd.read_csv(p) for p in sorted((OUT / "pairs").glob("*.csv")))
    rng = np.random.default_rng(0)
    rows = []
    for kind in ["novel", "seen"]:
        for arm in ARMS:
            g = t[(t.kind == kind) & (t.arm == arm)].groupby("tex").mean(numeric_only=True)
            tests = [("act_shuffled", "model"), ("surf_shuffled", "model"), ("identity", "model"), ("additive", "model")]
            for worse, better in tests:
                diff = g["e_" + worse] - g["e_" + better]
                boot = [diff.iloc[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
                rows.append({"kind": kind, "arm": arm, "comparison": f"{worse} - {better}", "e model": g.e_model.mean(), "e other": g["e_" + worse].mean(),
                             "ratio": g["e_" + worse].mean() / g.e_model.mean(), "diff": diff.mean(), "low": np.percentile(boot, 2.5),
                             "high": np.percentile(boot, 97.5), "textures": len(g)})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "AJ2_checks.csv", index=False)
    print(s.round(3).to_string(index=False))
    n = s[(s.kind == "novel") & (s.arm == "AJ2")].set_index("comparison")
    c1 = n.loc["act_shuffled - model"].ratio >= 1.10 and n.loc["act_shuffled - model"].low > 0
    c2 = n.loc["surf_shuffled - model"].ratio >= 1.10 and n.loc["surf_shuffled - model"].low > 0
    c3 = n.loc["identity - model"].low > 0 and n.loc["additive - model"].low > 0
    print("check 1 (actions used):", c1, "| check 2 (surface used):", c2, "| check 3 (beats identity and additive on new surfaces x new actions):", c3)


def smoke():
    print("windows", X.shape, "textures", len(set(TEX)), "acquisitions", len(ROWS_OF_ACQ), "held combos", sorted(HELD), "fold sizes", [len(f) for f in FOLDS])
    train_textures = set(TEX) - FOLDS[0]
    draw = sampler(train_textures, set(COMBO) - HELD, np.random.default_rng(0))
    a, b = draw(2000)
    print("same texture", (TEX[a] == TEX[b]).mean(), "same acquisition", (ACQ[a] == ACQ[b]).mean(), "held combos drawn",
          int(np.isin(COMBO[a], list(HELD)).sum() + np.isin(COMBO[b], list(HELD)).sum()), "fold textures drawn",
          int(np.isin(TEX[a], list(FOLDS[0])).sum() + np.isin(TEX[b], list(FOLDS[0])).sum()))
    p = test_pairs(0)
    print("test pairs", p.kind.value_counts().to_dict(), "context combo held", int(np.isin(COMBO[p.a], list(HELD)).sum()),
          "novel target combo held", float(np.isin(COMBO[p.b[p.kind == "novel"]], list(HELD)).mean()),
          "surf-shuffled same combo", float((COMBO[p.a_surf] == COMBO[p.a]).mean()), "other texture", float((TEX[p.a_surf] != TEX[p.a]).mean()),
          "act-shuffled other combo", float((COMBO[p.b_shuf] != COMBO[p.b]).mean()))
    for arm in ARMS:
        model = train(arm, train_textures, set(COMBO) - HELD, 0, steps=20)
        e = evaluate(arm, model, 0, train_textures)
        print("smoke", arm, e.shape, e.filter(like="e_").mean().round(3).to_dict(), flush=True)


if __name__ == "__main__":
    {"smoke": smoke, "run": run, "summary": summary}[sys.argv[1]]()
