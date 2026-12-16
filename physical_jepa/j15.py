"""J15 of physical_jepa/plan.md (addendum 16/12, commit 3d74b2b): reliable physical identities only, all surfaces, one LeJEPA loss.

TWINS20=1 python physical_jepa/j15.py smoke                       groups, pairs, 20 steps of each arm on two folds
TWINS20=1 python physical_jepa/j15.py run J15 J15-C2 J15-bench    LODO 10 targets x 3 seeds (resumable)
TWINS20=1 python physical_jepa/j15.py measures J15 J15-C2 J15-bench
Output: results/physical_jepa/lodo/<arm>/<target>_<seed>.csv (read with physical_jepa/summary.py), measures/<arm>.csv
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402  (bench windows on the GPU, probe, measures)
import devillard as D  # noqa: E402  (Devillard microphone windows)

CNN, H, device = T.CNN, T.H, T.device
GROUPS = ["Cluster", "LMT69", "LMT108", "SENS3", "TUM", "Phone pilot", "Phone F", "Devillard"]

# ------------------------------------------------------------------ all windows: bench, extra (TUM, Cluster), Devillard
extra = np.load(Path.home() / "hys-prep/j15_extra.npz", allow_pickle=True)
n_bench, n_extra = len(CNN.WINDOWS), len(extra["windows"])
ALL = torch.cat([CNN.WINDOWS, torch.tensor(extra["windows"], dtype=torch.float16, device=device), D.AUDIO.half()])
rows = pd.concat([
    pd.DataFrame({"dataset": T.dataset, "surface": T.surface, "recording": T.recording, "source": "bench"}),
    pd.DataFrame({"dataset": extra["dataset"], "surface": extra["surface"], "recording": extra["recording"], "source": "extra"}),
    pd.DataFrame({"dataset": "Devillard", "surface": "Devillard | " + pd.Series(D.texture).astype(str),
                  "recording": "Devillard | " + pd.Series(D.trial_id).astype(str), "source": "devillard",
                  "subject": D.subject}),
], ignore_index=True)
assert len(rows) == len(ALL)
# the unit that must differ inside a positive pair: the recording; the tool for phones; the person for Devillard
rows["unit"] = rows.recording
phones = rows.dataset.isin(["Phone pilot", "Phone F"])
rows.loc[phones, "unit"] = rows.recording[phones].map(T.TOOLS).fillna("unknown")
rows.loc[rows.dataset == "Devillard", "unit"] = rows.subject[rows.dataset == "Devillard"]


def index(keep):
    """group -> surface -> unit -> recording -> rows, for the allowed rows; surfaces with at least two units."""
    out = {}
    sub = rows[keep & rows.dataset.isin(GROUPS) & (rows.unit != "unknown")]
    for (d, s), g in sub.groupby(["dataset", "surface"]):
        units = {u: {r: gg.index.to_numpy() for r, gg in gu.groupby("recording")} for u, gu in g.groupby("unit")}
        if len(units) >= 2:
            out.setdefault(d, {})[s] = units
    return out


def sampler(arm, target, rng):
    drop = {target} | set(H.partner(target))
    keep = ~rows.dataset.isin(drop)
    if arm == "J15-bench":
        keep &= rows.source == "bench"
    idx = index(keep.to_numpy())
    rec_rows = {r: g.index.to_numpy() for r, g in rows[keep].groupby("recording")}
    surf_recs = rows[keep].groupby("surface").recording.unique().to_dict()
    twins = [p for p in H.TWIN_PAIRS if p[0] in surf_recs and p[1] in surf_recs]
    groups = list(idx) + (["twins"] if twins else [])

    def one(recs):
        r = recs[rng.integers(len(recs))]
        return rec_rows[r][rng.integers(len(rec_rows[r]))]

    def draw(n):
        a, b = np.empty(n, int), np.empty(n, int)
        for k in range(n):
            g = groups[rng.integers(len(groups))]
            if g == "twins":
                sa, sb = twins[rng.integers(len(twins))]
                if arm == "J15-C2":
                    sb = sa
                    r = surf_recs[sa][rng.integers(len(surf_recs[sa]))]
                    a[k], b[k] = rng.choice(rec_rows[r], 2, replace=len(rec_rows[r]) < 2)
                else:
                    a[k], b[k] = one(surf_recs[sa]), one(surf_recs[sb])
                continue
            surfaces = list(idx[g])
            units = idx[g][surfaces[rng.integers(len(surfaces))]]
            names = list(units)
            if arm == "J15-C2":  # same surface, both windows from one recording
                u = units[names[rng.integers(len(names))]]
                r = list(u)[rng.integers(len(u))]
                a[k], b[k] = rng.choice(u[r], 2, replace=len(u[r]) < 2)
            else:
                ua, ub = rng.choice(len(names), 2, replace=False)
                a[k] = one(list(units[names[ua]]))
                b[k] = one(list(units[names[ub]]))
        return a, b
    return draw, groups


def train(draw, seed, steps=3000, batch=128):
    torch.manual_seed(seed)
    net, proj, sigreg = CNN.SmallCNN().to(device), CNN.projector().to(device), H.SlicedEppsPulley().to(device)
    params = list(net.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    for _ in range(steps):
        a, b = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = proj(net(torch.cat([ALL[a], ALL[b]]))).float()
            za, zb = z[:batch], z[batch:]
            c = (za + zb) / 2
            loss = ((za - c).square().mean(1) + (zb - c).square().mean(1)).mean() / 2 + 0.02 * sigreg(z)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Z = np.concatenate([net(CNN.WINDOWS[i : i + 1024]).float().cpu().numpy() for i in range(0, n_bench, 1024)])
    assert np.isfinite(Z).all()
    return Z


def run(arms):
    for arm in arms:
        folder = T.OUT / "lodo" / arm
        folder.mkdir(parents=True, exist_ok=True)
        for seed in [0, 1, 2]:
            for target in T.TARGETS:
                done = folder / f"{target}_{seed}.csv"
                if done.exists():
                    continue
                draw, _ = sampler(arm, target, np.random.default_rng(seed))
                T.probe(H.recording_means(train(draw, seed)), target).assign(method=arm, target=target, seed=seed).to_csv(done, index=False)
                print("done", arm, target, seed, flush=True)


def measures(arms):
    for arm in arms:
        out = []
        for s in [0, 1, 2]:
            draw, _ = sampler(arm, "(none)", np.random.default_rng(s))
            out.append(T.measures_of(train(draw, s), f"{arm} seed {s}"))
        pd.DataFrame(out).to_csv(T.OUT / "measures" / f"{arm}.csv", index=False)
        print(pd.DataFrame(out).round(3).to_string(), flush=True)


def smoke():
    print(rows.groupby(["source", "dataset"]).agg(windows=("recording", "size"), recordings=("recording", "nunique"),
                                                   surfaces=("surface", "nunique")).to_string())
    for target in ["Cluster", "LMT69"]:
        for arm in ["J15", "J15-C2", "J15-bench"]:
            draw, groups = sampler(arm, target, np.random.default_rng(0))
            a, b = draw(2000)
            ra, rb = rows.iloc[a], rows.iloc[b]
            same_surface = (ra.surface.to_numpy() == rb.surface.to_numpy()).mean()
            same_rec = (ra.recording.to_numpy() == rb.recording.to_numpy()).mean()
            print(arm, "fold", target, "groups", groups, "| same surface", round(same_surface, 3), "same recording", round(same_rec, 3),
                  "| target rows drawn", int(ra.dataset.isin([target] + H.partner(target)).sum() + rb.dataset.isin([target] + H.partner(target)).sum()),
                  "| extra/devillard rows", int((ra.source != "bench").sum() + (rb.source != "bench").sum()), flush=True)
            Z = train(draw, 0, steps=20)
            print("smoke", arm, target, Z.shape, len(T.probe(H.recording_means(Z), target)), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "run":
        run(sys.argv[2:])
    elif c == "measures":
        measures(sys.argv[2:])
    else:
        smoke()
