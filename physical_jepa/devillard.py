"""J6-Dev of physical_jepa/plan.md (addendum 15/12 13:15, commit d68753b): same texture, other finger, on Devillard.

python physical_jepa/devillard.py smoke     20 steps of every arm, no result
python physical_jepa/devillard.py j6dev     5 person folds x 3 seeds x 4 arms (resumable per run)
Output: results/physical_jepa/devillard/{runs/*.csv, J6dev_summary.csv, J6dev_measures.csv}
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lodo"))
import lejepa_cnn as CNN  # noqa: E402
import lejepa_heads as H  # noqa: E402

device = H.device
OUT = Path("results/physical_jepa/devillard")
d = np.load(Path.home() / "hys-prep/devillard/windows.npz")
AUDIO = torch.tensor(d["audio"][:, 0], device=device)  # channel 0: the microphone pointed at the texture
subject, texture = d["subject"].astype(str), d["texture"].astype(str)
trial_id = np.array([f"{s}|{t}|{c}|{k}" for s, t, c, k in zip(subject, texture, d["condition"].astype(str), d["trial"])])
PEOPLE, TEXTURES = sorted(set(subject)), sorted(set(texture), key=lambda s: int(s[:-1]))
rows_of_trial = pd.Series(np.arange(len(trial_id))).groupby(trial_id).apply(np.array).to_dict()
ARMS = ["Dev-J0m", "Dev-J5", "Dev-C1", "Dev-SUP"]


def folds():
    rng = np.random.default_rng(0)
    p = np.array(PEOPLE)
    rng.shuffle(p)
    return [list(p[2 * k : 2 * k + 2]) for k in range(5)]


def sampler(arm, allowed, rng):
    idx = np.flatnonzero(allowed)
    by = {}
    for i in idx:
        by.setdefault((texture[i], subject[i]), []).append(i)
    people = sorted({subject[i] for i in idx})

    def draw(n):
        a, b = np.empty(n, int), np.empty(n, int)
        for k in range(n):
            i = idx[rng.integers(len(idx))]
            a[k] = i
            if arm in ("Dev-J0m", "Dev-SUP"):
                rows = rows_of_trial[trial_id[i]]
                b[k] = rows[rng.integers(len(rows))]
                while b[k] == i:
                    b[k] = rows[rng.integers(len(rows))]
            else:
                other = [p for p in people if p != subject[i]]
                p = other[rng.integers(len(other))]
                t = texture[i] if arm == "Dev-J5" else TEXTURES[rng.integers(len(TEXTURES))]
                pool = by[(t, p)]
                b[k] = pool[rng.integers(len(pool))]
        return a, b
    return draw


def train(arm, allowed, seed, steps=3000, batch=128, return_net=False):
    torch.manual_seed(seed)
    draw = sampler(arm, allowed, np.random.default_rng(seed + 100))
    net, proj, sigreg = CNN.SmallCNN().to(device), CNN.projector().to(device), H.SlicedEppsPulley().to(device)
    clf = nn.Linear(256, len(TEXTURES)).to(device) if arm == "Dev-SUP" else None
    params = list(net.parameters()) + list(proj.parameters()) + (list(clf.parameters()) if clf is not None else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    labels = torch.tensor([TEXTURES.index(t) for t in texture], device=device)
    for _ in range(steps):
        a, b = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = net(torch.cat([AUDIO[a], AUDIO[b]]))
            if clf is not None:
                loss = nn.functional.cross_entropy(clf(feats).float(), labels[torch.tensor(np.concatenate([a, b]), device=device)])
            else:
                z = proj(feats).float()
                za, zb = z[:batch], z[batch:]
                centre = (za + zb) / 2
                loss = ((za - centre).square().mean(1) + (zb - centre).square().mean(1)).mean() / 2 + 0.02 * sigreg(torch.cat([za, zb]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Z = np.concatenate([net(AUDIO[i : i + 1024]).float().cpu().numpy() for i in range(0, len(AUDIO), 1024)])
    assert np.isfinite(Z).all()
    return (Z, net) if return_net else Z


def trial_means(Z):
    m = pd.DataFrame(Z).groupby(trial_id).mean()
    meta = pd.DataFrame({"trial": trial_id, "subject": subject, "texture": texture}).drop_duplicates("trial").set_index("trial").loc[m.index]
    return m, meta


def evaluate(Z, held):
    m, meta = trial_means(Z)
    x = m.to_numpy()
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    train_rows = ~meta.subject.isin(held).to_numpy()
    centroids = np.stack([x[train_rows & (meta.texture == t).to_numpy()].mean(0) for t in TEXTURES])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    test = meta[~train_rows].assign(answer=np.array(TEXTURES)[(x[~train_rows] @ centroids.T).argmax(1)])
    return test.reset_index()


def person_share(Z):
    m, meta = trial_means(Z)
    x = m.to_numpy() - m.to_numpy().mean(0)
    p = meta.subject.to_numpy()
    return sum((p == k).sum() * np.square(x[p == k].mean(0)).sum() for k in PEOPLE) / np.square(x).sum()


def person_probe(Z):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    m, meta = trial_means(Z)
    x = StandardScaler().fit_transform(m.to_numpy())
    pred = cross_val_predict(LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"), x, meta.subject, groups=meta.texture,
                             cv=GroupKFold(5))
    return balanced_accuracy_score(meta.subject, pred)


def effective_rank(Z):
    m, _ = trial_means(Z)
    s = np.linalg.svd(m.to_numpy() - m.to_numpy().mean(0), compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def j6dev():
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    for seed in [0, 1, 2]:
        for f, held in enumerate(folds()):
            for arm in ARMS:
                out = OUT / "runs" / f"{arm}_{seed}_{f}.csv"
                if out.exists():
                    continue
                Z = train(arm, ~np.isin(subject, held), seed)
                evaluate(Z, held).assign(method=arm, seed=seed, fold=f).to_csv(out, index=False)
                print("done", arm, seed, f, flush=True)
    meas = []
    for seed in [0, 1, 2]:
        for arm in ARMS:
            Z = train(arm, np.ones(len(subject), bool), seed)
            meas.append({"representation": f"{arm} seed {seed}", "person variance share": person_share(Z),
                         "person probe bacc": person_probe(Z), "effective rank": effective_rank(Z)})
            print(meas[-1], flush=True)
    pd.DataFrame(meas).to_csv(OUT / "J6dev_measures.csv", index=False)
    summarize()


def summarize():
    t = pd.concat(pd.read_csv(p) for p in sorted((OUT / "runs").glob("*.csv")))
    t["correct"] = t.texture == t.answer
    # balanced accuracy per (method, seed), then the paired bootstrap on (texture, person) cells averaged over seeds
    cell = t.groupby(["method", "texture", "subject"]).correct.mean().unstack(0)
    bacc = {a: t[t.method == a].groupby(["seed", "texture"]).correct.mean().groupby("seed").mean().mean() for a in ARMS}
    rng = np.random.default_rng(0)
    cells = cell.reset_index()
    rows = []
    for arm in ["Dev-J5"]:
        for ctrl in ["Dev-J0m", "Dev-C1", "Dev-SUP"]:
            boot = []
            for _ in range(2000):
                pick = cells.iloc[rng.integers(0, len(cells), len(cells))]
                boot.append((pick.groupby("texture")[arm].mean().mean() - pick.groupby("texture")[ctrl].mean().mean()))
            diff = cells.groupby("texture")[arm].mean().mean() - cells.groupby("texture")[ctrl].mean().mean()
            rows.append({"arm": arm, "control": ctrl, "bacc arm": bacc[arm], "bacc control": bacc[ctrl], "diff": diff,
                         "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5)})
    s = pd.DataFrame(rows)
    s["beats"] = s.low > 0
    s.to_csv(OUT / "J6dev_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    print("J5 beats J0m and C1:", bool(s[s.control.isin(["Dev-J0m", "Dev-C1"])].beats.all()))


def smoke():
    held = folds()[0]
    for arm in ARMS:
        Z = train(arm, ~np.isin(subject, held), 0, steps=20)
        e = evaluate(Z, held)
        print("smoke", arm, Z.shape, len(e), "trials held out", flush=True)
    print("people", PEOPLE, "folds", folds(), "textures", TEXTURES, "trials", len(rows_of_trial))


if __name__ == "__main__":
    {"smoke": smoke, "j6dev": j6dev, "summary": summarize}[sys.argv[1]]()
