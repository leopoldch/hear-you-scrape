"""X10: test B protocol (2 labeled recordings per family of each phone) on CLAP vectors (pre-registered in JOURNAL.md)."""
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from common import CACHE, HERE, load_everything, ms

windows, info = load_everything()
_, _, is_phone = ms.split(info)
del windows
rows = np.flatnonzero(is_phone)


def phone_means(name):
    v = np.load(CACHE / f"{name}.npy").astype(np.float32)
    return pd.DataFrame(v[rows]).groupby(info.recording.to_numpy()[rows]).mean()


def two_per_family(vectors, draws=50):  # copied from shared_beats.ipynb
    labels = info.drop_duplicates("recording").set_index("recording").loc[vectors.index]
    rng = np.random.default_rng(0)
    scores = {}
    for dataset in labels.dataset.unique():
        inside = (labels.dataset == dataset).to_numpy()
        x, truth = vectors.to_numpy()[inside], labels.family.to_numpy()[inside]
        objects = labels.surface.to_numpy()[inside]
        by_object = all(len(set(objects[truth == f])) >= 3 for f in np.unique(truth))
        values = []
        for _ in range(draws):
            train = np.concatenate([rng.choice(np.flatnonzero(truth == f), 2, replace=False) for f in np.unique(truth)])
            if by_object:
                test = np.flatnonzero(~np.isin(objects, objects[train]))
            else:
                test = np.setdiff1d(np.arange(len(x)), train)
            probe = LogisticRegression(C=1.0, max_iter=3000).fit(x[train], truth[train])
            values.append(balanced_accuracy_score(truth[test], probe.predict(x[test])))
        scores[dataset] = float(np.mean(values))
    return scores


res = {"frozen CLAP": two_per_family(phone_means("clap_window_vectors"))}
for name, prefix in [("CLAP Freesound words (D)", "clap_descriptions"), ("CLAP fine-tuned (C)", "shared_clap")]:
    per_seed = [two_per_family(phone_means(f"{prefix}_{s}")) for s in range(3)]
    res[name] = pd.DataFrame(per_seed).mean().to_dict()
    res[name + " per seed means"] = [float(np.mean(list(p.values()))) for p in per_seed]
table = pd.DataFrame({k: v for k, v in res.items() if not k.endswith("means")}).T
table["mean"] = table.mean(axis=1)
print(table.round(3).to_string())
out = {"table": table.to_dict(), "seed_means": {k: v for k, v in res.items() if k.endswith("means")},
       "passed": bool(table.loc["CLAP Freesound words (D)", "mean"] >= 0.86)}
json.dump(out, open(HERE / "results/x10.json", "w"), indent=1, default=float)
print(out["passed"])
