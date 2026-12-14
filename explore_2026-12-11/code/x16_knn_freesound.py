"""X16: k nearest labeled Freesound sounds in the D space (pre-registered in JOURNAL.md)."""
import json
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
from common import CACHE, FAMILIES, HERE, load_everything, ms

windows, info = load_everything()
_, is_validation, is_phone = ms.split(info)
del windows
rec = info.drop_duplicates("recording").set_index("recording")
fs = info[(info.dataset == "Freesound").to_numpy()].recording.unique()
val = info[is_validation & (info.dataset != "Freesound").to_numpy()].recording.unique()
phone = info[is_phone].recording.unique()


def per_rec(v):
    m = pd.DataFrame(v).groupby(info.recording.to_numpy()).mean()
    ds = rec.dataset[m.index].to_numpy()
    x = m.to_numpy()
    for d in np.unique(ds):
        x[ds == d] -= x[ds == d].mean(0)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return pd.DataFrame(x, index=m.index)


def knn(x, k):
    bank = x.loc[fs].to_numpy(); fam = rec.family[fs].to_numpy()
    weight = {f: 1 / (fam == f).sum() for f in FAMILIES}
    def answer(rs):
        sim = x.loc[rs].to_numpy() @ bank.T
        top = np.argsort(-sim, axis=1)[:, :k]
        out = []
        for i, idx in enumerate(top):
            score = {f: 0.0 for f in FAMILIES}
            for j in idx:
                score[fam[j]] += max(sim[i, j], 0) * weight[fam[j]]
            out.append(max(score, key=score.get))
        return rec.loc[rs].assign(answer=out).reset_index()
    return answer


res = []
for seed in range(3):
    x = per_rec(np.load(CACHE / f"clap_descriptions_{seed}.npy").astype(np.float32))
    vals = {}
    for k in [5, 15, 50, 150]:
        a = knn(x, k)(val)
        vals[k] = float(np.mean([balanced_accuracy_score(p.family, p.answer) for _, p in a.groupby("dataset")]))
    k = max(vals, key=vals.get)
    a = knn(x, k)(phone)
    r = {"seed": seed, "val_by_k": vals, "k": k, "phone": balanced_accuracy_score(a.family, a.answer),
         "interval": list(ms.interval(a)), "by_phone": {d: balanced_accuracy_score(p.family, p.answer) for d, p in a.groupby("dataset")}}
    res.append(r); print(json.dumps(r, default=float), flush=True)
out = {"per_seed": res, "phone_mean": float(np.mean([r["phone"] for r in res]))}
out["passed"] = out["phone_mean"] >= 0.67
json.dump(out, open(HERE / "results/x16.json", "w"), indent=1, default=float)
print(out["phone_mean"], out["passed"])
