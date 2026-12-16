"""J11 of physical_jepa/plan.md (addendum 16/12 03:45, commit fe6b792): auxiliary physical property heads.

TWINS20=1 python physical_jepa/properties.py amplitudes       gradient norms of each weighted term, 200 steps (no score)
TWINS20=1 python physical_jepa/properties.py smoke            20 steps of each arm
TWINS20=1 python physical_jepa/properties.py run J11 J11-shuf LODO 10 targets x 3 seeds (resumable) + friction Spearman
TWINS20=1 python physical_jepa/properties.py measures J11 J11-shuf
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402

CNN, H, device = T.CNN, T.H, T.device
COEF = {"friction": 0.1, "density": 0.1}


def property_rows(shuffle=False):
    """Per window: log property z-scored inside its dataset (NaN when not measured)."""
    fr = pd.read_csv("cache/measured_friction.csv")
    fr["surface"] = fr.dataset + " | " + fr.surface.astype(str)
    fr["value"] = np.log(fr.friction)
    inv = pd.read_csv("results/physical_jepa/inventory/material_inventory.csv", low_memory=False)
    de = inv[(inv.dataset == "TUM") & inv.measured_density.notna()][["dataset", "surface_id", "measured_density"]]
    de = de.rename(columns={"surface_id": "surface"}).assign(value=lambda d: np.log(d.measured_density))
    out = {}
    for name, table in [("friction", fr), ("density", de)]:
        table = table[table.surface.isin(set(T.surface))].copy()
        table["z"] = table.groupby("dataset").value.transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))
        if shuffle:
            rng = np.random.default_rng(0)
            table["z"] = table.groupby("dataset").z.transform(lambda v: rng.permutation(v.to_numpy()))
        out[name] = pd.Series(T.surface).map(table.set_index("surface").z).to_numpy(dtype=np.float32)
    return out


def fit(draw, seed, props, steps=3000, batch=128, report=False):
    torch.manual_seed(seed)
    net, proj, sigreg = CNN.SmallCNN().to(device), CNN.projector().to(device), H.SlicedEppsPulley().to(device)
    heads = nn.ModuleDict({k: nn.Linear(256, 1) for k in props}).to(device)
    params = list(net.parameters()) + list(proj.parameters()) + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    target = {k: torch.tensor(v, device=device) for k, v in props.items()}
    norms = []
    for step in range(steps):
        a, b, _ = draw(batch)
        rows = torch.tensor(np.concatenate([a, b]), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = net(torch.cat([CNN.WINDOWS[a], CNN.WINDOWS[b]]))
            z = proj(feats).float()
            za, zb = z[:batch], z[batch:]
            c = (za + zb) / 2
            terms = {"lejepa": ((za - c).square().mean(1) + (zb - c).square().mean(1)).mean() / 2 + 0.02 * sigreg(z)}
            for k, head in heads.items():
                y = target[k][rows]
                m = torch.isfinite(y)
                if m.any():
                    terms[k] = COEF[k] * nn.functional.huber_loss(head(feats).float().squeeze(1)[m], y[m])
        if report and step % 20 == 0:
            enc = list(net.parameters())
            row = {}
            for k, v in terms.items():
                g = torch.autograd.grad(v, enc, retain_graph=True, allow_unused=True)
                row[k] = float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None)))
            norms.append(row)
        loss = sum(terms.values())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    if report:
        return pd.DataFrame(norms)
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Z = np.concatenate([net(CNN.WINDOWS[i : i + 1024]).float().cpu().numpy() for i in range(0, len(CNN.WINDOWS), 1024)])
        F = np.concatenate([heads["friction"](net(CNN.WINDOWS[i : i + 1024])).float().cpu().numpy()[:, 0]
                            for i in range(0, len(CNN.WINDOWS), 1024)])
    assert np.isfinite(Z).all()
    return Z, F


def masked(props, target):
    drop = np.isin(T.dataset, [target] + list(H.partner(target)))
    return {k: np.where(drop, np.nan, v).astype(np.float32) for k, v in props.items()}


def run(arms):
    true = property_rows(False)
    for arm in arms:
        props = property_rows(arm == "J11-shuf")
        folder = T.OUT / "lodo" / arm
        folder.mkdir(parents=True, exist_ok=True)
        for seed in [0, 1, 2]:
            for target in T.TARGETS:
                done = folder / f"{target}_{seed}.csv"
                if done.exists():
                    continue
                Z, F = fit(T.sampler_for("J7b", target, np.random.default_rng(seed)), seed, masked(props, target))
                T.probe(H.recording_means(Z), target).assign(method=arm, target=target, seed=seed).to_csv(done, index=False)
                rows = T.dataset == target
                if np.isfinite(true["friction"][rows]).any():
                    per = pd.DataFrame({"s": T.surface[rows], "p": F[rows], "y": true["friction"][rows]}).groupby("s").mean().dropna()
                    rho = spearmanr(per.p, per.y)[0]
                    pd.DataFrame([{"arm": arm, "target": target, "seed": seed, "surfaces": len(per), "spearman": rho}]).to_csv(
                        folder / f"{target}_{seed}.friction", index=False)
                print("done", arm, target, seed, flush=True)


def measures(arms):
    for arm in arms:
        props = property_rows(arm == "J11-shuf")
        rows = []
        for s in [0, 1, 2]:
            Z, _ = fit(T.sampler_for("J7b", "(none)", np.random.default_rng(s)), s, props)
            rows.append(T.measures_of(Z, f"{arm} seed {s}"))
        pd.DataFrame(rows).to_csv(T.OUT / "measures" / f"{arm}.csv", index=False)
        print(pd.DataFrame(rows).round(3).to_string(), flush=True)


def amplitudes():
    props = masked(property_rows(False), "Cluster")
    t = fit(T.sampler_for("J7b", "Cluster", np.random.default_rng(0)), 0, props, steps=200, report=True)
    print("J11, gradient norm on the encoder of each weighted term (mean over steps 0-200):")
    print(t.mean().round(4).to_string())
    print("windows with friction:", int(np.isfinite(props["friction"]).sum()), "with density:", int(np.isfinite(props["density"]).sum()))
    t.to_csv(T.OUT / "J11_amplitudes.csv", index=False)


def smoke():
    for arm in ["J11", "J11-shuf"]:
        props = masked(property_rows(arm == "J11-shuf"), "SENS3")
        Z, F = fit(T.sampler_for("J7b", "SENS3", np.random.default_rng(0)), 0, props, steps=20)
        print("smoke", arm, Z.shape, F.shape, {k: int(np.isfinite(v).sum()) for k, v in props.items()}, flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "run":
        run(sys.argv[2:])
    elif c == "measures":
        measures(sys.argv[2:])
    else:
        {"amplitudes": amplitudes, "smoke": smoke}[c]()
