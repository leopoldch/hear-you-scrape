"""RX of physical_jepa/plan.md (commit 410b7ce): J12 3-candidate retrieval on the other bench datasets, frozen encoders, NO training.

TWINS20=1 python physical_jepa/rx.py
Output: results/physical_jepa/rx/{episodes.csv, answers_<arm>_<seed>.csv, RX_per_dataset.csv, RX_comparisons.csv},
        ~/hys-models/rx/<arm>_<seed>_recordings.npz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402
import tr  # noqa: E402
import j17  # noqa: E402

CNN, H, device = T.CNN, T.H, T.device
OUT = Path("results/physical_jepa/rx")
MODELS = Path.home() / "hys-models/rx"
DATASETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Phone F", "Phone pilot"]
PHONES = ["Phone F", "Phone pilot"]
N_EP = 3000

recs = pd.Series(T.recording).drop_duplicates().to_numpy()
rec_rows = pd.Series(np.arange(len(T.recording))).groupby(T.recording).apply(np.array).to_dict()
lab = T.lodo.labels_of.loc[recs]


def episodes():
    rng = np.random.default_rng(0)
    rows = []
    for d in DATASETS:
        by = lab[lab.dataset == d].groupby("surface").apply(lambda g: list(g.index)).to_dict()
        surf = sorted(s for s, r in by.items() if len(r) >= 2)
        for e in range(N_EP):
            three = rng.choice(len(surf), 3, replace=False)
            qs = surf[three[rng.integers(3)]]
            q = by[qs][rng.integers(len(by[qs]))]
            cands = []
            for i in three:
                pool = [r for r in by[surf[i]] if r != q]
                cands.append(pool[rng.integers(len(pool))])
            rows.append({"task": d, "episode": e, "query surface": qs, "query": q, "c0": cands[0], "c1": cands[1], "c2": cands[2],
                         "s0": surf[three[0]], "s1": surf[three[1]], "s2": surf[three[2]]})
    twins = [(a, b) if lab.loc[lab.surface == a].dataset.iloc[0] == "LMT69" else (b, a) for a, b in H.TWIN_PAIRS]
    by = lab.groupby("surface").apply(lambda g: list(g.index)).to_dict()
    for name, qi, ci in [("twins LMT69->LMT108", 0, 1), ("twins LMT108->LMT69", 1, 0)]:
        for e in range(N_EP):
            three = rng.choice(len(twins), 3, replace=False)
            qt = twins[three[rng.integers(3)]]
            q = by[qt[qi]][rng.integers(len(by[qt[qi]]))]
            cands = [by[twins[i][ci]][rng.integers(len(by[twins[i][ci]]))] for i in three]
            rows.append({"task": name, "episode": e, "query surface": qt[qi], "query": q, "c0": cands[0], "c1": cands[1], "c2": cands[2],
                         "s0": twins[three[0]][qi], "s1": twins[three[1]][qi], "s2": twins[three[2]][qi]})
    return pd.DataFrame(rows)


def rec_vectors_from_windows(Z):
    return np.stack([Z[rec_rows[r]].mean(0) for r in recs])


def j17a_vectors(seed):
    net = j17.Dist("J17a").to(device)
    net.load_state_dict(torch.load(Path.home() / f"hys-models/j17/J17a_rot0_{seed}.pt", map_location=device))
    net.eval()
    W = tr.bench_vectors(net.cnn)
    W = torch.as_tensor(W, device=device)
    out = []
    with torch.no_grad():
        for r in recs:
            w = W[torch.as_tensor(rec_rows[r], device=device)]
            out.append(net.mlp(torch.cat([w.mean(0), w.std(0, unbiased=False)])).float().cpu().numpy())
    return np.stack(out)


def encoders():
    tr16 = Path.home() / "hys-models/tr16"
    for seed in [0, 1, 2]:
        yield "RAND", seed, lambda s=seed: rec_vectors_from_windows(np.load(tr16 / f"TR-RAND_{s}_bench.npy").astype(np.float32))
        yield "DEVJ6", seed, lambda s=seed: rec_vectors_from_windows(np.load(tr16 / f"TR-DEVJ6_{s}_bench.npy").astype(np.float32))
        yield "J16M", seed, lambda s=seed: rec_vectors_from_windows(np.load(tr16 / f"TR-J16M_{s}_bench.npy").astype(np.float32))

        def devsup(s=seed):
            net = CNN.SmallCNN().to(device)
            net.load_state_dict(torch.load(Path.home() / f"hys-models/tr/TR-DEVSUP_{s}.pt", map_location=device))
            return rec_vectors_from_windows(tr.bench_vectors(net))
        yield "DEVSUP", seed, devsup
        yield "J17a", seed, lambda s=seed: j17a_vectors(s)
    yield "CLAP", 0, lambda: rec_vectors_from_windows(np.asarray(H.X, dtype=np.float32))


def answer(V, ep):
    pos = {r: i for i, r in enumerate(recs)}
    x = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    q = x[ep["query"].map(pos).to_numpy()]
    s = np.stack([(x[ep[c].map(pos).to_numpy()] * q).sum(1) for c in ["c0", "c1", "c2"]], 1)
    chosen = ep[["s0", "s1", "s2"]].to_numpy()[np.arange(len(ep)), s.argmax(1)]
    return (chosen == ep["query surface"].to_numpy()).astype(float)


def boot(ep, a, b, tasks, rng, n=2000):
    """Mean over tasks of (a - b), resampling query surfaces within each task; a, b: per-episode correctness."""
    per = {}
    for t in tasks:
        m = (ep.task == t).to_numpy()
        df = pd.DataFrame({"s": ep["query surface"][m].to_numpy(), "d": a[m] - b[m]})
        g = df.groupby("s").d.agg(["sum", "count"])
        per[t] = (g["sum"].to_numpy(), g["count"].to_numpy())
    obs = np.mean([s.sum() / c.sum() for s, c in per.values()])
    draws = []
    for _ in range(n):
        v = []
        for s, c in per.values():
            i = rng.integers(0, len(s), len(s))
            v.append(s[i].sum() / c[i].sum())
        draws.append(np.mean(v))
    return obs, np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def main():
    (OUT).mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    ep = episodes()
    ep.to_csv(OUT / "episodes.csv", index=False)
    print(ep.groupby("task").agg(episodes=("episode", "size"), surfaces=("query surface", "nunique")).to_string(), flush=True)
    corr = {}
    for arm, seed, f in encoders():
        V = f()
        np.savez(MODELS / f"{arm}_{seed}_recordings.npz", recording=recs, z=V.astype(np.float16))
        c = answer(V, ep)
        pd.DataFrame({"task": ep.task, "episode": ep.episode, "correct": c}).to_csv(OUT / f"answers_{arm}_{seed}.csv", index=False)
        corr.setdefault(arm, []).append(c)
        print("done", arm, seed, flush=True)
    C = {a: np.mean(v, 0) for a, v in corr.items()}  # seed-averaged correctness per episode
    tasks = list(ep.task.unique())
    per = pd.DataFrame({a: pd.Series(c).groupby(ep.task.to_numpy()).mean() for a, c in C.items()}).loc[tasks]
    per.to_csv(OUT / "RX_per_dataset.csv")
    print(per.round(3).to_string(), flush=True)
    rng = np.random.default_rng(0)
    groups = {"mean 8": DATASETS, "mean 6 non-phones": [d for d in DATASETS if d not in PHONES], "phones": PHONES,
              **{d: [d] for d in DATASETS}, "twins LMT69->LMT108": ["twins LMT69->LMT108"], "twins LMT108->LMT69": ["twins LMT108->LMT69"]}
    pairs = [("DEVJ6", "RAND"), ("J16M", "RAND"), ("DEVSUP", "RAND"), ("J17a", "RAND"), ("CLAP", "RAND"), ("J16M", "DEVJ6")]
    rows = []
    for g, ts in groups.items():
        for a, b in pairs:
            d, lo, hi = boot(ep, C[a], C[b], ts, rng)
            rows.append({"group": g, "arm": a, "control": b, "arm top1": np.mean([C[a][(ep.task == t).to_numpy()].mean() for t in ts]),
                         "control top1": np.mean([C[b][(ep.task == t).to_numpy()].mean() for t in ts]), "diff": d, "low": lo, "high": hi, "beats": lo > 0})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "RX_comparisons.csv", index=False)
    print(s.round(3).to_string(index=False))
    m = s[s.group == "mean 8"].set_index("arm")
    print("criterion (a): DEVJ6 > RAND", bool(m.loc["DEVJ6"].beats), "| J16M > RAND", bool(m.loc[["J16M"]].query("control == 'RAND'").beats.iloc[0]))


if __name__ == "__main__":
    main()
