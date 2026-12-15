"""J6, J7 and the supervised reference of physical_jepa/plan.md (locked 15/12, commit ff9f702).

python physical_jepa/train.py smoke                 20 steps of every arm (shapes, finite losses), no result
python physical_jepa/train.py j6                    J0m-P1, J6-P1, J6-P2: twin alignment + representation measures
python physical_jepa/train.py j7 <arm> [<arm> ...]  LODO runs of J7a, J7b, J7bw, J7d, C1, C2, SUP (resumable)
python physical_jepa/train.py measures <arm> ...    representation measures of J7 arms (encoder trained with no fold)
Outputs: results/physical_jepa/{alignment,lodo,measures}/
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lodo"))
import lejepa_cnn as CNN  # noqa: E402  (SmallCNN, projector, WINDOWS on the GPU)
import lejepa_heads as H  # noqa: E402  (SIGReg, twin pairs, metrics, bench info)

lodo = H.lodo
info, recording, surface, dataset = H.info, H.recording, H.surface, H.dataset
device = H.device
OUT = Path("results/physical_jepa")
FAMILIES = lodo.FAMILIES
TARGETS = lodo.TARGETS
WEIGHT = {"A": 1.0, "B": 1.0, "C": 0.6, "D": 0.3}
D_GROUP = ["HaTT", "LMT69", "SENS3", "Devillard"]  # plan addendum 15/12 11:00, confirmed by Léo 17:15 UTC
assert len(H.TWIN_PAIRS) == 20, "run with TWINS20=1 (the 20th twin is confirmed, plan 15/12)"

# ------------------------------------------------------------------ recordings, tools, edges
rows_of_recording = pd.Series(np.arange(len(info))).groupby(recording).apply(np.array).to_dict()
recordings_of_surface = info.drop_duplicates("recording").groupby("surface").recording.apply(list).to_dict()
TOOL = {"doigt": "finger", "pointemetal": "metal tip", "pointeplastique": "plastic tip", "metal": "metal", "plastique": "plastic", "plastic": "plastic"}


def tool_of(rec):
    d = rec.split(" | ")[0]
    if d == "Phone pilot":
        return TOOL.get(rec.split()[-1].rsplit("_", 2)[-2], "unknown")
    if d == "Phone F":
        labels = pd.read_csv("data/own_recordings/teammates/labels.csv").set_index("file").tool.astype(str)
        return TOOL.get(labels.get(rec.split(" | ", 1)[1], "unknown"), "unknown")
    return "unknown"


TOOLS = {r: tool_of(r) for r in np.unique(recording) if r.startswith(("Phone pilot", "Phone F"))}


def fold_edges(target):
    """Usable edges of the graph without the target and its partner, restricted to bench surfaces (plan §1)."""
    e = pd.read_csv(OUT / "graph/edges.csv")
    bench = set(surface)
    drop = {target} | set(H.partner(target))
    e = e[e.a.isin(bench) & e.b.isin(bench) & ~e.dataset_a.isin(drop) & ~e.dataset_b.isin(drop)]
    return e.reset_index(drop=True)


def d_edges():
    """Level D (plan addendum 15/12): same bench family, two datasets of D_GROUP, |delta friction percentile| <= 0.05,
    the percentile taken inside each dataset over every surface of cache/measured_friction.csv."""
    m = pd.read_csv("cache/measured_friction.csv")
    m = m[m.dataset.isin(D_GROUP)].copy()
    m["rank"] = m.groupby("dataset").friction.rank(pct=True)
    m["surface"] = m.dataset + " | " + m.surface.astype(str)
    fam = info.drop_duplicates("surface").set_index("surface").family
    m = m[m.surface.isin(fam.index)]
    m["family"] = fam.loc[m.surface].to_numpy()
    rows = []
    for a in m.itertuples():
        for b in m.itertuples():
            if a.dataset < b.dataset and a.family == b.family and a.family in FAMILIES and abs(a.rank - b.rank) <= 0.05:
                rows.append({"level": "D", "a": a.surface, "b": b.surface, "dataset_a": a.dataset, "dataset_b": b.dataset})
    return pd.DataFrame(rows, columns=["level", "a", "b", "dataset_a", "dataset_b"])


def fold_edges_with_d(target):
    drop = {target} | set(H.partner(target))
    d = d_edges()
    d = d[~d.dataset_a.isin(drop) & ~d.dataset_b.isin(drop)]
    return pd.concat([fold_edges(target), d], ignore_index=True)


# ------------------------------------------------------------------ samplers (each returns draw(n) -> (a, b, w))
def window_of(rec, rng):
    rows = rows_of_recording[rec]
    return rows[rng.integers(len(rows))]


def edge_views(edge, rng, random_partner=None):
    """One recording of each side of an edge, then one window of each. B edges: two tools of one object."""
    if edge.level == "B":
        recs = recordings_of_surface[edge.a]
        by_tool = {}
        for r in recs:
            by_tool.setdefault(TOOLS.get(r, "unknown"), []).append(r)
        tools = [t for t in by_tool if t != "unknown"]
        ta, tb = rng.choice(tools, 2, replace=False)
        ra = by_tool[ta][rng.integers(len(by_tool[ta]))]
        if random_partner is not None:  # C1: another object of the same phone recorded with tool tb
            others = [r for s, rs in recordings_of_surface.items() if s.startswith(edge.dataset_b + " |") and s != edge.a
                      for r in rs if TOOLS.get(r) == tb]
            rb = others[rng.integers(len(others))] if others else by_tool[tb][rng.integers(len(by_tool[tb]))]
        else:
            rb = by_tool[tb][rng.integers(len(by_tool[tb]))]
        return window_of(ra, rng), window_of(rb, rng)
    sa, sb = (edge.a, edge.b) if rng.random() < 0.5 else (edge.b, edge.a)
    if random_partner is not None:  # C1: a random bench surface of the partner's dataset
        pool = random_partner[sb.split(" | ")[0]]
        sb = pool[rng.integers(len(pool))]
    ra = recordings_of_surface[sa][rng.integers(len(recordings_of_surface[sa]))]
    rb = recordings_of_surface[sb][rng.integers(len(recordings_of_surface[sb]))]
    return window_of(ra, rng), window_of(rb, rng)


def device_pair(edge):
    if edge.level == "B":
        return (edge.dataset_a + " tools", edge.dataset_a + " tools")
    return tuple(sorted([edge.dataset_a, edge.dataset_b]))


def graph_sampler(edges, rng, weighted=False, random_partner=False, intra=False):
    if len(edges) == 0:
        return None
    pairs = {}
    for e in edges.itertuples():
        pairs.setdefault(device_pair(e), {}).setdefault(e.level, []).append(e)
    names = list(pairs)
    weights = np.array([WEIGHT[e.level] for e in edges.itertuples()])
    all_edges = list(edges.itertuples())
    partner_pool = None
    if random_partner:
        partner_pool = {d: sorted({s for s in surface[dataset == d]}) for d in np.unique(dataset)}

    def pick():
        if weighted:
            return all_edges[rng.choice(len(all_edges), p=weights / weights.sum())]
        levels = pairs[names[rng.integers(len(names))]]
        level = list(levels)[rng.integers(len(levels))]
        return levels[level][rng.integers(len(levels[level]))]

    def draw(n):
        a, b, w = np.empty(n, int), np.empty(n, int), np.empty(n)
        for k in range(n):
            e = pick()
            if intra:  # C2 / SUP: same surfaces and marginals, two windows inside one recording of one side
                s = e.a if (e.level == "B" or rng.random() < 0.5) else e.b
                recs = [r for r in recordings_of_surface[s] if len(rows_of_recording[r]) >= 2]
                if recs:
                    rows = rows_of_recording[recs[rng.integers(len(recs))]]
                    a[k], b[k] = rng.choice(rows, 2, replace=False)
                else:  # no recording with two windows: two windows of the surface (documented in the journal)
                    rows = np.concatenate([rows_of_recording[r] for r in recordings_of_surface[s]])
                    a[k], b[k] = rng.choice(rows, 2, replace=len(rows) < 2)
            else:
                a[k], b[k] = edge_views(e, rng, partner_pool)
            w[k] = WEIGHT.get(e.level, 1.0)
        return a, b, w
    return draw


def family_sampler(target, rng):
    """J7d: two different source datasets sharing a family, one surface of each (level E)."""
    drop = {target} | set(H.partner(target))
    fam_of = info.drop_duplicates("surface").set_index("surface").family
    by = {}
    for s in np.unique(surface):
        d = s.split(" | ")[0]
        if d not in drop and fam_of[s] in FAMILIES:
            by.setdefault(d, {}).setdefault(fam_of[s], []).append(s)
    combos = [(x, y, f) for x in by for y in by if x < y for f in FAMILIES if f in by[x] and f in by[y]]

    def draw(n):
        a, b = np.empty(n, int), np.empty(n, int)
        for k in range(n):
            x, y, f = combos[rng.integers(len(combos))]
            sa, sb = by[x][f][rng.integers(len(by[x][f]))], by[y][f][rng.integers(len(by[y][f]))]
            a[k] = window_of(recordings_of_surface[sa][rng.integers(len(recordings_of_surface[sa]))], rng)
            b[k] = window_of(recordings_of_surface[sb][rng.integers(len(recordings_of_surface[sb]))], rng)
        return a, b, np.ones(n)
    return draw if combos else None


def twin_sampler(arm, allowed_pairs, allowed_rows, rng):
    base = H.pairs_j0_matched(allowed_pairs, allowed_rows, rng) if arm.startswith("J0m") else H.pairs_j5(allowed_pairs, allowed_rows, rng)
    if base is None:
        return None
    return lambda n: (*base(n), np.ones(n))


# ------------------------------------------------------------------ predictors and training
class Residual(nn.Module):
    def __init__(self, film=False, d=128, hidden=512):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, hidden), nn.Linear(hidden, d)
        self.film = nn.Linear(d, 2 * hidden) if film else None

    def forward(self, z, context=None):
        h = self.l1(z)
        if self.film is not None:
            gamma, beta = self.film(context).chunk(2, dim=-1)
            h = h * (1 + gamma) + beta
        return z + self.l2(nn.functional.gelu(h))


def contexts(proj, net, idx, rng, allowed):
    """P2: per window, the mean projection of 32 windows of OTHER surfaces of its dataset (no gradient), drawn only
    from the rows the run may use (never a held-out surface)."""
    out = torch.empty(len(idx), 128, device=device)
    with torch.no_grad():
        for s in np.unique(surface[idx]):
            mine = np.flatnonzero(surface[idx] == s)
            pool = np.flatnonzero(allowed & (dataset == dataset[idx[mine[0]]]) & (surface != s))
            pick = rng.choice(pool, min(32, len(pool)), replace=False)
            out[mine] = proj(net(CNN.WINDOWS[pick])).float().mean(0)
    return out


def train(draw, seed, predictor="P0", supervised=False, steps=3000, batch=128, allowed=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 100)
    net, proj, sigreg = CNN.SmallCNN().to(device), CNN.projector().to(device), H.SlicedEppsPulley().to(device)
    pred = Residual(film=predictor == "P2").to(device) if predictor in ("P1", "P2") else None
    clf = nn.Linear(256, 4).to(device) if supervised else None
    params = list(net.parameters()) + list(proj.parameters()) + [p for m in (pred, clf) if m is not None for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    fam_index = {f: i for i, f in enumerate(FAMILIES)}
    labels = torch.tensor([fam_index.get(f, -1) for f in info.family], device=device)
    if supervised:
        a, b, _ = draw(4096)
        counts = np.bincount(labels[torch.tensor(np.concatenate([a, b]), device=device)].cpu().numpy().clip(0), minlength=4) + 1
        class_w = torch.tensor(counts.sum() / counts / 4, dtype=torch.float32, device=device)
    for _ in range(steps):
        a, b, w = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = net(torch.cat([CNN.WINDOWS[a], CNN.WINDOWS[b]]))
            if supervised:
                loss = nn.functional.cross_entropy(clf(feats).float(), labels[torch.tensor(np.concatenate([a, b]), device=device)], weight=class_w, ignore_index=-1)
            else:
                z = proj(feats).float()
                za, zb = z[:batch], z[batch:]
                if pred is None:
                    pa, pb = za, zb
                else:
                    ca = contexts(proj, net, a, rng, allowed) if predictor == "P2" else None
                    cb = contexts(proj, net, b, rng, allowed) if predictor == "P2" else None
                    pa, pb = pred(za, cb), pred(zb, ca)  # pa predicts zb, pb predicts za
                wt = torch.tensor(w, dtype=torch.float32, device=device)
                if pred is None:  # P0: the LeJEPA invariance, centre of the two views (J5's loss)
                    centre = (za + zb) / 2
                    per = ((za - centre).square().mean(1) + (zb - centre).square().mean(1)) / 2
                else:
                    per = ((pa - zb).square().mean(1) + (pb - za).square().mean(1)) / 2
                loss = (per * wt).sum() / wt.sum() + 0.02 * sigreg(torch.stack([za, zb]).reshape(-1, za.size(-1)))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Z = np.concatenate([net(CNN.WINDOWS[i : i + 1024]).float().cpu().numpy() for i in range(0, len(CNN.WINDOWS), 1024)])
    assert np.isfinite(Z).all()
    return Z


# ------------------------------------------------------------------ measures
def effective_rank(means):
    s = np.linalg.svd(means.to_numpy() - means.to_numpy().mean(0), compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def family_share(means):
    lab = info.drop_duplicates("recording").set_index("recording").loc[means.index]
    keep = lab.family.isin(FAMILIES).to_numpy()
    x = means.to_numpy()[keep]
    x = x - x.mean(0)
    f = lab.family.to_numpy()[keep]
    return sum((f == k).sum() * np.square(x[f == k].mean(0)).sum() for k in FAMILIES) / np.square(x).sum()


def cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def measures_of(Z, name):
    means = H.recording_means(Z)
    return {"representation": name, "dataset variance share": H.variance_share(means), "family variance share": family_share(means),
            "dataset probe bacc": H.dataset_probe(means), "effective rank": effective_rank(means),
            "twin retrieval (not held out)": float(H.twin_percentiles(Z, H.TWIN_PAIRS).mean()),
            "CKA LMT69-LMT108 twins": cka(*(pd.DataFrame(Z).groupby(surface).mean().loc[[p[i] for p in H.TWIN_PAIRS]].to_numpy() for i in (0, 1)))}


# ------------------------------------------------------------------ J6: twin alignment
def j6():
    out = OUT / "alignment"
    out.mkdir(parents=True, exist_ok=True)
    arms = {"J0m-P1": "P1", "J6-P1": "P1", "J6-P2": "P2"}
    rng = np.random.default_rng(0)
    fold = np.arange(len(H.TWIN_PAIRS)) % 5
    rng.shuffle(fold)
    rows, meas = [], []
    for seed in [0, 1, 2]:
        for f in range(5):
            test = [p for p, k in zip(H.TWIN_PAIRS, fold) if k == f]
            train_pairs = [p for p, k in zip(H.TWIN_PAIRS, fold) if k != f]
            held = np.isin(surface, [a for a, _ in test] + [b for _, b in test])
            for arm, p in arms.items():
                Z = train(twin_sampler(arm, train_pairs, ~held, np.random.default_rng(seed)), seed, predictor=p, allowed=~held)
                rows += [{"method": arm, "seed": seed, "fold": f, "twin": a, "percentile": v} for (a, _), v in zip(test, H.twin_percentiles(Z, test))]
            print("j6", seed, f, flush=True)
        for arm, p in arms.items():
            everything = np.ones(len(info), bool)
            meas.append(measures_of(train(twin_sampler(arm, H.TWIN_PAIRS, everything, np.random.default_rng(seed)), seed, predictor=p,
                                          allowed=everything), f"{arm} seed {seed}"))
            print(meas[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "J6_twins.csv", index=False)
    meas = pd.DataFrame(meas)
    meas.to_csv(out / "J6_measures.csv", index=False)
    per = table.groupby(["method", "twin"]).percentile.mean().unstack(0)
    avg = {a: meas[meas.representation.str.startswith(a + " ")].mean(numeric_only=True) for a in arms}
    summary = []
    for arm in ["J6-P1", "J6-P2"]:
        diff = (per[arm] - per["J0m-P1"]).to_numpy()
        boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
        lo = np.percentile(boot, 2.5)
        summary.append({"arm": arm, "retrieval": per[arm].mean(), "control J0m-P1": per["J0m-P1"].mean(), "diff": diff.mean(), "low": lo,
                        "high": np.percentile(boot, 97.5), "dataset share": avg[arm]["dataset variance share"],
                        "control dataset share": avg["J0m-P1"]["dataset variance share"], "family share": avg[arm]["family variance share"],
                        "control family share": avg["J0m-P1"]["family variance share"],
                        "beats control": bool(lo > 0 and avg[arm]["dataset variance share"] < avg["J0m-P1"]["dataset variance share"]
                                              and avg[arm]["family variance share"] >= avg["J0m-P1"]["family variance share"])})
    pd.DataFrame(summary).to_csv(out / "J6_summary.csv", index=False)
    print(pd.DataFrame(summary).round(3).T.to_string())


# ------------------------------------------------------------------ J7: LODO
def sampler_for(arm, target, rng):
    if arm == "J7d":
        return family_sampler(target, rng)
    e = fold_edges_with_d(target) if arm == "J7c" else fold_edges(target)
    if arm == "J7a":
        e = e[e.level.isin(["A", "B"])]
    return graph_sampler(e, rng, weighted=arm == "J7bw", random_partner=arm == "C1", intra=arm in ("C2", "SUP"))


def probe(means, target):
    labels_of = lodo.labels_of
    is_training, _, is_target = lodo.split_for(target)
    train_recs, test_recs = np.unique(recording[is_training]), np.unique(recording[is_target])
    part = labels_of.loc[test_recs].rename_axis("recording").reset_index()
    present = [f for f in FAMILIES if f in set(part.family)]
    out = {}
    for reading in ["inductive", "transductive"]:
        x = means.copy()
        if reading == "transductive":
            for d in np.unique(labels_of.loc[means.index].dataset):
                rows = (labels_of.loc[means.index].dataset == d).to_numpy()
                x.iloc[rows] = x.iloc[rows] - x.iloc[rows].mean()
        sc = StandardScaler().fit(x.loc[train_recs])
        p = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(x.loc[train_recs]), labels_of.loc[train_recs].family)
        chances = pd.DataFrame(p.predict_proba(sc.transform(x.loc[test_recs])), columns=p.classes_)
        out[reading + "4"] = chances.idxmax(axis=1).to_numpy()
        out[reading] = chances[[f for f in present if f in chances]].idxmax(axis=1).to_numpy()
    return part.assign(answer=out["transductive"], answer_inductive=out["inductive"],
                       answer4=out["transductive4"], answer4_inductive=out["inductive4"])


def j7(arms):
    for arm in arms:
        folder = OUT / "lodo" / arm
        folder.mkdir(parents=True, exist_ok=True)
        for seed in [0, 1, 2]:
            for target in TARGETS:
                done = folder / f"{target}_{seed}.csv"
                skipped = folder / f"{target}_{seed}.not_computable"
                if done.exists() or skipped.exists():
                    continue
                draw = sampler_for(arm, target, np.random.default_rng(seed))
                if draw is None:
                    skipped.write_text("no valid pair in this fold\n")
                    print(arm, target, seed, "not computable", flush=True)
                    continue
                Z = train(draw, seed, supervised=arm == "SUP")
                ans = probe(H.recording_means(Z), target)
                ans.assign(method=arm, target=target, seed=seed).to_csv(done, index=False)
                print("done", arm, target, seed, round(balanced_accuracy_score(ans.family, ans.answer4), 3),
                      round(balanced_accuracy_score(ans.family, ans.answer4_inductive), 3), flush=True)


def measures(arms):
    folder = OUT / "measures"
    folder.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        rows = [measures_of(train(sampler_for(arm, "(none)", np.random.default_rng(s)), s, supervised=arm == "SUP"), f"{arm} seed {s}")
                for s in [0, 1, 2]]
        pd.DataFrame(rows).to_csv(folder / f"{arm}.csv", index=False)
        print(pd.DataFrame(rows).round(3).to_string(), flush=True)


def smoke():
    rng = np.random.default_rng(0)
    for arm in ["J0m-P1", "J6-P1", "J6-P2"]:
        Z = train(twin_sampler(arm, H.TWIN_PAIRS, np.ones(len(info), bool), rng), 0, predictor=arm.split("-")[1], steps=20,
                  allowed=np.ones(len(info), bool))
        print("smoke", arm, Z.shape, flush=True)
    if len(sys.argv) > 2:  # smoke of the arms named on the command line only (e.g. J7c after the addendum)
        for arm in sys.argv[2:]:
            draw = sampler_for(arm, "Cluster", rng)
            a, b, w = draw(8)
            Z = train(draw, 0, steps=20)
            print("smoke", arm, Z.shape, "pairs", list(zip(dataset[a[:3]], dataset[b[:3]])), flush=True)
        d = d_edges()
        print("D edges", len(d), d.groupby(["dataset_a", "dataset_b"]).size().to_dict(), flush=True)
        for t in TARGETS:
            print("fold", t, fold_edges_with_d(t).level.value_counts().to_dict(), flush=True)
        return
    for arm in ["J7a", "J7b", "J7bw", "J7d", "C1", "C2", "SUP"]:
        draw = sampler_for(arm, "SENS3", rng)
        a, b, w = draw(8)
        Z = train(draw, 0, supervised=arm == "SUP", steps=20)
        print("smoke", arm, Z.shape, "pairs", list(zip(dataset[a[:3]], dataset[b[:3]])), flush=True)
    for t in TARGETS:
        e = fold_edges(t)
        print("fold", t, e.level.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "smoke":
        smoke()
    elif command == "j6":
        j6()
    elif command == "j7":
        j7(sys.argv[2:])
    else:
        measures(sys.argv[2:])
