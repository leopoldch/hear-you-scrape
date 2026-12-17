"""TR16 of physical_jepa/plan.md (addendum 17/12, commit 6311c48): cross-device transfer of J16-mean + window-count analysis.

TWINS20=1 python physical_jepa/tr16.py run    J16-mean on all Devillard (3 seeds, weights + bench embeddings saved),
                                              strict LODO probe (TR-J16M), then K in {1,2,4,8} for TR-J16M, TR-DEVJ6, TR-RAND
Then: python physical_jepa/summary.py TR-DEVJ6 TR-RAND TR-CLAP TR-J16M [and the K arms]
Output: results/physical_jepa/lodo/TR-J16M*/, TR-DEVJ6-K*/, TR-RAND-K*/, results/physical_jepa/tr16_K_targets.csv, ~/hys-models/tr16/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402
import devillard as D  # noqa: E402
import j16  # noqa: E402
import tr  # noqa: E402

CNN, H, device = T.CNN, T.H, T.device
MODELS = Path.home() / "hys-models/tr16"
KS = [1, 2, 4, 8]


def probe_subset(means, target):
    """train.probe restricted to the recordings present in `means` (recordings with at least K windows)."""
    labels_of = T.lodo.labels_of
    is_training, _, is_target = T.lodo.split_for(target)
    train_recs = np.intersect1d(np.unique(T.recording[is_training]), means.index)
    test_recs = np.intersect1d(np.unique(T.recording[is_target]), means.index)
    part = labels_of.loc[test_recs].rename_axis("recording").reset_index()
    present = [f for f in T.FAMILIES if f in set(part.family)]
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


def subsets():
    """Per recording with >= K windows: K window rows drawn once (seed 0), the same for every encoder."""
    rng = np.random.default_rng(0)
    rows = pd.Series(np.arange(len(T.recording))).groupby(T.recording).apply(np.array).to_dict()
    out = {}
    for K in KS:
        out[K] = {r: np.sort(rng.choice(v, K, replace=False)) for r, v in sorted(rows.items()) if len(v) >= K}
    return out, rows


def k_analysis(arm, Z, seed, subs, rows):
    for K in KS:
        keep = subs[K]
        means = pd.DataFrame({r: Z[i].mean(0) for r, i in keep.items()}).T
        folder = T.OUT / "lodo" / f"{arm}-K{K}"
        folder.mkdir(parents=True, exist_ok=True)
        for target in T.TARGETS:
            recs = np.unique(T.recording[T.dataset == target])
            if not all(r in keep for r in recs):
                (folder / f"{target}_{seed}.not_computable").write_text(f"some recordings have fewer than {K} windows\n")
                continue
            out = folder / f"{target}_{seed}.csv"
            if not out.exists():
                probe_subset(means, target).assign(method=f"{arm}-K{K}", target=target, seed=seed).to_csv(out, index=False)
    print("done K analysis", arm, seed, flush=True)


def run():
    MODELS.mkdir(parents=True, exist_ok=True)
    subs, rows = subsets()
    pd.DataFrame([{"K": K, "target": t, "counted": all(r in subs[K] for r in np.unique(T.recording[T.dataset == t]))}
                  for K in KS for t in T.TARGETS]).to_csv(T.OUT / "tr16_K_targets.csv", index=False)
    everyone = np.ones(len(D.subject), bool)
    for seed in [0, 1, 2]:
        emb = MODELS / f"TR-J16M_{seed}_bench.npy"
        if not emb.exists():
            _, net = j16.train("J16-mean", everyone, seed, return_net=True)
            torch.save(net.state_dict(), MODELS / f"TR-J16M_{seed}.pt")
            Z = tr.bench_vectors(net.cnn)
            np.save(emb, Z.astype(np.float16))
        Z = np.load(emb).astype(np.float32)
        tr.probe_all("TR-J16M", Z, seed)
        k_analysis("TR-J16M", Z, seed, subs, rows)
        for arm in ["TR-DEVJ6", "TR-RAND"]:
            e = MODELS / f"{arm}_{seed}_bench.npy"
            if not e.exists():
                net = CNN.SmallCNN().to(device)
                net.load_state_dict(torch.load(Path.home() / f"hys-models/tr/{arm}_{seed}.pt", map_location=device))
                np.save(e, tr.bench_vectors(net).astype(np.float16))
            k_analysis(arm, np.load(e).astype(np.float32), seed, subs, rows)


if __name__ == "__main__":
    run()
