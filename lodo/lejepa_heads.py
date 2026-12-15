"""J0 / J5 of PHYSICAL_LEJEPA_2026-12-15.md: a LeJEPA head on frozen CLAP windows; only the positive pairs change.
Settings fixed before any score (journal of the plan, 15/12 10:05).

python lodo/lejepa_heads.py align     cross-sensor alignment on held-out LMT twins + sensor information
python lodo/lejepa_heads.py lodo      LODO reading with the common probe of L7 -> results/lodo/J0_clap_head, J5_clap_head
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lodo  # noqa: E402  (bench windows info, split_for, labels)

R, CACHE = Path("results/lodo"), Path("cache")
info = lodo.info.reset_index(drop=True)
recording, surface, dataset = info.recording.to_numpy(), info.surface.to_numpy(), info.dataset.to_numpy()
device = "cuda" if torch.cuda.is_available() else "cpu"
X = np.load(CACHE / "lodo_frozen_clap.npy").astype(np.float32)
assert len(X) == len(info)
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
XT = torch.tensor(X, device=device)
TWINS = sorted({s.split(" | ")[1] for s in surface[dataset == "LMT69"]} & {s.split(" | ")[1] for s in surface[dataset == "LMT108"]})


# ---------------------------------------------------- SIGReg, copied from stable_pretraining/methods/lejepa.py
class EppsPulley(nn.Module):
    def __init__(self, t_max=3.0, n_points=17):
        super().__init__()
        t = torch.linspace(0, t_max, n_points)
        dt = t_max / (n_points - 1)
        self.register_buffer("t", t)
        phi = (-0.5 * t**2).exp()
        self.register_buffer("phi", phi)
        weights = torch.full((n_points,), 2 * dt)
        weights[[0, -1]] = dt
        self.register_buffer("weights", weights * phi)

    def forward(self, x):
        N = x.size(0)
        x_t = x.unsqueeze(-1) * self.t
        err = (x_t.cos().mean(0) - self.phi).square() + x_t.sin().mean(0).square()
        return (err @ self.weights) * N


class SlicedEppsPulley(nn.Module):
    def __init__(self, num_slices=1024, t_max=3.0, n_points=17):
        super().__init__()
        self.num_slices = num_slices
        self.ep = EppsPulley(t_max, n_points)
        self.register_buffer("global_step", torch.zeros((), dtype=torch.long))

    def forward(self, x):
        with torch.no_grad():
            g = torch.Generator(device=x.device).manual_seed(int(self.global_step.item()))
            A = torch.randn(x.size(-1), self.num_slices, device=x.device, generator=g)
            A = A / A.norm(p=2, dim=0)
            self.global_step.add_(1)
        return self.ep(x @ A).mean()


def lejepa_loss(all_projected, n_global, sigreg, lamb=0.02):
    centers = all_projected[:n_global].mean(0)
    inv_loss = (centers.unsqueeze(0) - all_projected).square().mean()
    sigreg_loss = sigreg(all_projected.reshape(-1, all_projected.size(-1)))
    return inv_loss + lamb * sigreg_loss


def head():
    return nn.Sequential(nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, 1024),
                         nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, 128))


# ---------------------------------------------------- positive pairs
def pairs_j0(allowed, rng):
    rows = np.flatnonzero(allowed)
    groups = pd.Series(rows).groupby(recording[rows]).apply(np.array)
    groups = [g for g in groups if len(g) >= 2]
    def draw(n):
        pick = rng.integers(0, len(groups), n)
        a = np.empty(n, int); b = np.empty(n, int)
        for k, g in enumerate(pick):
            a[k], b[k] = rng.choice(groups[g], 2, replace=False)
        return a, b
    return draw


def pairs_j5(twins, allowed, rng):
    by = {}
    for t in twins:
        left = np.flatnonzero(allowed & (surface == f"LMT69 | {t}"))
        right = np.flatnonzero(allowed & (surface == f"LMT108 | {t}"))
        if len(left) and len(right):
            by[t] = (left, right)
    names = list(by)
    if not names:
        return None
    def draw(n):
        pick = rng.integers(0, len(names), n)
        a = np.array([rng.choice(by[names[k]][0]) for k in pick])
        b = np.array([rng.choice(by[names[k]][1]) for k in pick])
        return a, b
    return draw


def train(draw, seed, steps=2000, batch=256):
    torch.manual_seed(seed)
    net, sigreg = head().to(device), SlicedEppsPulley().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    net.train()
    for _ in range(steps):
        a, b = draw(batch)
        z = net(torch.cat([XT[a], XT[b]])).view(2, batch, -1)
        loss = lejepa_loss(z, 2, sigreg)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(XT[i : i + 4096]).cpu().numpy() for i in range(0, len(X), 4096)])


def recording_means(Z):
    return pd.DataFrame(Z).groupby(recording).mean()


def variance_share(means):
    d = info.drop_duplicates("recording").set_index("recording").loc[means.index].dataset.to_numpy()
    x = means.to_numpy() - means.to_numpy().mean(0)
    between = sum((d == k).sum() * np.square(x[d == k].mean(0)).sum() for k in np.unique(d))
    return between / np.square(x).sum()


def dataset_probe(means):
    lab = info.drop_duplicates("recording").set_index("recording").loc[means.index]
    pred = np.empty(len(means), dtype=object)
    for tr, te in GroupKFold(5).split(means, groups=lab.surface):
        sc = StandardScaler().fit(means.iloc[tr])
        p = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(means.iloc[tr]), lab.dataset.iloc[tr])
        pred[te] = p.predict(sc.transform(means.iloc[te]))
    return balanced_accuracy_score(lab.dataset, pred)


def twin_percentiles(Z, test_twins):
    m = pd.DataFrame(Z).groupby(surface).mean()
    L = m.loc[[f"LMT69 | {t}" for t in test_twins]].to_numpy()
    Rr = m.loc[[f"LMT108 | {t}" for t in test_twins]].to_numpy()
    L /= np.linalg.norm(L, axis=1, keepdims=True); Rr /= np.linalg.norm(Rr, axis=1, keepdims=True)
    s = L @ Rr.T
    n = len(test_twins)
    out = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        out.append(((s[i, others] < s[i, i]).mean() + (s[others, i] < s[i, i]).mean()) / 2)
    return np.array(out)


def align():
    rng = np.random.default_rng(0)
    fold = np.arange(len(TWINS)) % 5
    rng.shuffle(fold)
    rows = []
    for seed in [0, 1, 2]:
        for f in range(5):
            test = [t for t, k in zip(TWINS, fold) if k == f]
            train_twins = [t for t, k in zip(TWINS, fold) if k != f]
            held = np.isin(surface, [f"LMT69 | {t}" for t in test] + [f"LMT108 | {t}" for t in test])
            r = np.random.default_rng(seed)
            for name, draw in [("J0", pairs_j0(~held, r)), ("J5", pairs_j5(train_twins, ~held, r))]:
                Z = train(draw, seed)
                for t, p in zip(test, twin_percentiles(Z, test)):
                    rows.append({"method": name, "seed": seed, "fold": f, "twin": t, "percentile": p})
            if seed == 0:
                for t, p in zip(test, twin_percentiles(X, test)):
                    rows.append({"method": "CLAP frozen", "seed": 0, "fold": f, "twin": t, "percentile": p})
            print("align", seed, f, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(R / "J0J5_align_twins.csv", index=False)
    per = table.groupby(["method", "twin"]).percentile.mean().unstack(0)
    diff = (per["J5"] - per["J0"]).to_numpy()
    boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
    info_rows = []
    for name, Z in [("CLAP frozen", X)] + [(f"{m} seed {s}", train(d, s)) for s in [0, 1, 2]
                                          for m, d in [("J0", pairs_j0(np.ones(len(X), bool), np.random.default_rng(s))),
                                                       ("J5", pairs_j5(TWINS, np.ones(len(X), bool), np.random.default_rng(s)))]]:
        means = recording_means(Z)
        info_rows.append({"representation": name, "dataset variance share": variance_share(means), "dataset probe bacc": dataset_probe(means)})
        print(info_rows[-1], flush=True)
    sensor = pd.DataFrame(info_rows)
    sensor.to_csv(R / "J0J5_sensor_information.csv", index=False)
    share = {m: sensor[sensor.representation.str.startswith(m)]["dataset variance share"].mean() for m in ["J0", "J5"]}
    summary = pd.DataFrame([{"twins": len(TWINS), "CLAP frozen": per["CLAP frozen"].mean(), "J0": per["J0"].mean(), "J5": per["J5"].mean(),
                             "J5 - J0": diff.mean(), "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5),
                             "share J0": share["J0"], "share J5": share["J5"],
                             "J5 beats J0": bool(np.percentile(boot, 2.5) > 0 and share["J5"] < share["J0"])}])
    summary.to_csv(R / "J0J5_align.csv", index=False)
    print(summary.round(3).T.to_string())


def lodo_reading():
    labels_of = lodo.labels_of
    for name in ["J0", "J5"]:
        folder = R / f"{name}_clap_head"
        folder.mkdir(parents=True, exist_ok=True)
        for seed in [0, 1, 2]:
            for target in lodo.TARGETS:
                done = folder / f"{target}_{seed}.csv"
                if done.exists():
                    continue
                is_training, _, is_target = lodo.split_for(target)
                used = np.isin(dataset, [d for d in lodo.TARGETS if d != target and d not in partner(target)])
                r = np.random.default_rng(seed)
                draw = pairs_j0(used, r) if name == "J0" else pairs_j5(TWINS, used, r)
                if draw is None:
                    print("J5", target, "no pair left: not computable", flush=True)
                    continue
                means = recording_means(train(draw, seed))
                train_recs, test_recs = np.unique(recording[is_training]), np.unique(recording[is_target])
                part = labels_of.loc[test_recs].rename_axis("recording").reset_index()
                present = [f for f in lodo.FAMILIES if f in set(part.family)]
                answers = {}
                for reading in ["inductive", "transductive"]:
                    x = means.copy()
                    if reading == "transductive":
                        for d in np.unique(labels_of.loc[means.index].dataset):
                            rows = (labels_of.loc[means.index].dataset == d).to_numpy()
                            x.iloc[rows] = x.iloc[rows] - x.iloc[rows].mean()
                    sc = StandardScaler().fit(x.loc[train_recs])
                    probe = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(
                        sc.transform(x.loc[train_recs]), labels_of.loc[train_recs].family)
                    chances = pd.DataFrame(probe.predict_proba(sc.transform(x.loc[test_recs])), columns=probe.classes_)
                    answers[reading] = chances[[f for f in present if f in chances]].idxmax(axis=1).to_numpy()
                    answers[reading + "4"] = chances.idxmax(axis=1).to_numpy()
                part.assign(answer=answers["transductive"], answer_inductive=answers["inductive"],
                            answer4=answers["transductive4"], answer4_inductive=answers["inductive4"],
                            method=f"{name}_clap_head", target=target, seed=seed).to_csv(done, index=False)
                print("done", name, target, seed, round(balanced_accuracy_score(part.family, answers["transductive"]), 3),
                      round(balanced_accuracy_score(part.family, answers["inductive"]), 3), flush=True)


def partner(target):
    return {"LMT108": ["LMT69"], "LMT69": ["LMT108"]}.get(target, [])


if __name__ == "__main__":
    {"align": align, "lodo": lodo_reading}[sys.argv[1]]()
