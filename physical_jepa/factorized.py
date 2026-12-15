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


_CACHE = {}


def _pools(allowed_rows):
    """Per setup: its allowed surfaces (sorted) and, per (setup, surface), its allowed rows (sorted). On the bench a
    surface belongs to one setup, so the draws are the same as the first version. On Devillard the first version drew
    a texture's window from any person (bug, fixed 15/12 18:45: the plan asks for windows of person B only)."""
    key = (id(allowed_rows), id(group_of_rows))
    if key not in _CACHE:
        rows = np.flatnonzero(allowed_rows)
        frame = pd.DataFrame({"row": rows, "group": group_of_rows[rows], "owner": owner_of_rows[rows]})
        by_owner = {(g, o): f.row.to_numpy() for (g, o), f in frame.groupby(["group", "owner"])}
        by_group = {g: np.unique(f.owner.to_numpy()) for g, f in frame.groupby("group")}
        _CACHE.clear()
        _CACHE[key] = (by_group, by_owner)
    return _CACHE[key]


def context(model, windows, groups, owner, allowed_rows, rng):
    """Mean z_setup of 8 windows from 8 different surfaces of the group (setup), never the predicted surface.
    groups[i] = setup of item i; owner[i] = its surface; allowed_rows = rows the run may use (sources only)."""
    by_group, by_owner = _pools(allowed_rows)
    out = torch.empty(len(groups), 64, device=device)
    for g in np.unique(groups):
        pool_surfaces = by_group[g]
        pick = rng.choice(pool_surfaces, min(9, len(pool_surfaces)), replace=False)
        rows = np.array([rng.choice(by_owner[(g, s)]) for s in pick])  # windows of setup g only
        zs = model.setup(model.net(windows[rows])).float()  # (9, 64), with gradient: the setup branch learns
        items = np.flatnonzero(groups == g)
        keep = pick[None, :] != owner[items][:, None]  # (items, 9)
        none_dropped = keep.all(1)
        keep[none_dropped] = np.arange(len(pick))[None, :] < 8
        w = torch.tensor(keep / keep.sum(1, keepdims=True), dtype=torch.float32, device=device)
        out[torch.tensor(items, device=device)] = (w @ zs).float()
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


# ------------------------------------------------------------------ Devillard (J8b, J8c)
DEV_ARMS = {"Dev-J8a": ["pred", "mat", "sigreg"], "Dev-J8b": ["pred", "mat", "sigreg", "action"],
            "Dev-J8c": ["pred", "mat", "sigreg", "action", "decorr"]}


def dev_setup():
    """Switch the module to Devillard: setup = person, the context excludes the texture to predict."""
    global group_of_rows, owner_of_rows
    import devillard as D
    group_of_rows, owner_of_rows = D.subject, D.texture
    f, v = D.d["force"], D.d["speed"]
    ok = np.isfinite(f) & np.isfinite(v) & (f > 0) & (v > 0)
    u = np.zeros((len(f), 3), np.float32)
    u[ok, 0], u[ok, 1], u[ok, 2] = np.log(v[ok] + 1e-3), np.log(f[ok] + 1e-3), 1.0
    return D, u


def dev_draw(D, allowed, seed):
    base = D.sampler("Dev-J5", allowed, np.random.default_rng(seed + 100))
    return lambda n: (*base(n), np.ones(n))


DEV_COEF = {"mat": 5.0, "action": 1.0, "decorr": 0.1}  # amplitude rule of the plan (15/12 18:20), applied once


def dev(arms=None):
    D, u = dev_setup()
    COEF.update(DEV_COEF)
    arms = arms or list(DEV_ARMS)
    (D.OUT / "runs").mkdir(parents=True, exist_ok=True)
    for seed in [0, 1, 2]:
        for f, held in enumerate(D.folds()):
            for arm in arms:
                out = D.OUT / "runs" / f"{arm}_{seed}_{f}.csv"
                if out.exists():
                    continue
                allowed = ~np.isin(D.subject, held)
                Z, _ = fit(dev_draw(D, allowed, seed), D.AUDIO, allowed, seed, DEV_ARMS[arm], gesture_of=u if arm != "Dev-J8a" else None)
                D.evaluate(Z, held).assign(method=arm, seed=seed, fold=f).to_csv(out, index=False)
                print("done", arm, seed, f, flush=True)
    rows = []
    for seed in [0, 1, 2]:
        for arm in arms:
            everything = np.ones(len(D.subject), bool)
            Z, S = fit(dev_draw(D, everything, seed), D.AUDIO, everything, seed, DEV_ARMS[arm], gesture_of=u if arm != "Dev-J8a" else None)
            rows.append({"representation": f"{arm} seed {seed}", "person variance share (z_mat)": D.person_share(Z),
                         "person probe bacc (z_mat)": D.person_probe(Z), "effective rank (z_mat)": D.effective_rank(Z),
                         **gesture_r2(Z, S, u, D)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(D.OUT / "J8dev_measures.csv", index=False)
    dev_summary()


def gesture_r2(Z, S, u, D):
    """How well log speed and log force are read from z_mat and from z_setup (ridge, 5 folds grouped by person)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import r2_score
    ok = u[:, 2] == 1
    out = {}
    for name, X in [("z_mat", Z), ("z_setup", S)]:
        for k, var in [(0, "log speed"), (1, "log force")]:
            pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 6)), X[ok], u[ok, k], groups=D.subject[ok], cv=GroupKFold(5))
            out[f"R2 {var} from {name}"] = r2_score(u[ok, k], pred)
    return out


def dev_summary():
    import devillard as D
    t = pd.concat(pd.read_csv(p) for p in sorted((D.OUT / "runs").glob("*.csv")))
    t["correct"] = t.texture == t.answer
    cells = t.groupby(["method", "texture", "subject"]).correct.mean().unstack(0).reset_index()
    rng = np.random.default_rng(0)
    rows = []
    for arm, ctrl in [("Dev-J8b", "Dev-J8a"), ("Dev-J8c", "Dev-J8b"), ("Dev-J8a", "Dev-J5"), ("Dev-J8b", "Dev-J5"), ("Dev-J8c", "Dev-J5")]:
        if arm not in cells or ctrl not in cells:
            continue
        bacc = lambda c, col: c.groupby("texture")[col].mean().mean()  # noqa: E731
        boot = [bacc(pick, arm) - bacc(pick, ctrl) for pick in (cells.iloc[rng.integers(0, len(cells), len(cells))] for _ in range(2000))]
        rows.append({"arm": arm, "control": ctrl, "bacc arm": bacc(cells, arm), "bacc control": bacc(cells, ctrl),
                     "diff": bacc(cells, arm) - bacc(cells, ctrl), "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5)})
    s = pd.DataFrame(rows)
    s["beats"] = s.low > 0
    s.to_csv(D.OUT / "J8dev_summary.csv", index=False)
    print(s.round(3).to_string(index=False))


def dev_amplitudes():
    D, u = dev_setup()
    held = D.folds()[0]
    allowed = ~np.isin(D.subject, held)
    t = fit(dev_draw(D, allowed, 0), D.AUDIO, allowed, 0, DEV_ARMS["Dev-J8c"], gesture_of=u, steps=200, report=True)
    print("Devillard J8c, gradient norm on the encoder of each weighted term (mean over steps 0-200):")
    print(t.mean().round(4).to_string())
    print("windows with a measured gesture:", int(u[:, 2].sum()), "of", len(u))
    t.to_csv(T.OUT / "J8dev_amplitudes.csv", index=False)
    for arm in DEV_ARMS:
        Z, S = fit(dev_draw(D, allowed, 0), D.AUDIO, allowed, 0, DEV_ARMS[arm], gesture_of=u if arm != "Dev-J8a" else None, steps=20)
        print("smoke", arm, Z.shape, S.shape, len(D.evaluate(Z, held)), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    {"amplitudes": amplitudes, "smoke": smoke, "dev_amplitudes": dev_amplitudes, "dev_summary": dev_summary}.get(c, lambda: None)()
    if c == "dev":
        dev(sys.argv[2:] or None)
    if c == "j8a":
        j8a(sys.argv[2:])
    elif c == "measures":
        bench_measures(sys.argv[2:])
