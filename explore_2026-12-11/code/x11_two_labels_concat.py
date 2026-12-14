"""X11: test B protocol on [fine-tuned BEATs shared ++ fine-tuned CLAP C], each standardized (pre-registered in JOURNAL.md)."""
import json, sys
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from common import CACHE, HERE, SOURCES, load_everything, ms

device = "cuda"
windows, info = load_everything()
_, _, is_phone = ms.split(info)
rows = np.flatnonzero(is_phone)
phone_windows = windows[rows]
del windows
sys.path.insert(0, str(ms.Path("models/beats").resolve()))
from BEATs import BEATs, BEATsConfig

checkpoint = torch.load("models/beats/BEATs_iter3_plus_AS2M.pt", map_location="cpu", weights_only=True)


def load_beats():
    model = BEATs(BEATsConfig(checkpoint["cfg"]))
    model.load_state_dict(checkpoint["model"])
    # the filter bank of BEATs overflows in half precision: always compute it in full precision
    preprocess = model.preprocess

    def preprocess_in_float32(source, **kwargs):
        with torch.autocast("cuda", enabled=False):
            return preprocess(source.float(), **kwargs)

    model.preprocess = preprocess_in_float32
    return model


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(context, x, strength):
        context.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(context, grad):
        return -context.strength * grad, None


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = load_beats()
        self.family_head = nn.Sequential(nn.Dropout(0.1), nn.Linear(768, 4))
        self.projection = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 128))
        self.source_head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, len(SOURCES)))

    def vector(self, x):
        return self.encoder.extract_features(x.float() * 0.1)[0].mean(dim=1)

    def forward(self, x):
        return self.family_head(self.vector(x))


def beats_means(seed):
    model = Shared().to(device).eval()
    model.load_state_dict(torch.load(f"models/shared_beats/shared_{seed}.pt", map_location="cpu"))
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(rows), 64):
            out.append(model.vector(torch.tensor(phone_windows[i : i + 64].astype(np.float32), device=device)).float().cpu().numpy())
    del model; torch.cuda.empty_cache()
    return pd.DataFrame(np.concatenate(out)).groupby(info.recording.to_numpy()[rows]).mean()


def clap_means(seed):
    v = np.load(CACHE / f"shared_clap_{seed}.npy").astype(np.float32)
    return pd.DataFrame(v[rows]).groupby(info.recording.to_numpy()[rows]).mean()


def standardized(m):
    labels = info.drop_duplicates("recording").set_index("recording").loc[m.index]
    out = m.copy()
    for d in labels.dataset.unique():  # per phone, no label used
        k = (labels.dataset == d).to_numpy()
        out.iloc[k] = (m.iloc[k] - m.iloc[k].mean()) / (m.iloc[k].std() + 1e-6)
    return out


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



per_seed, beats_only = [], []
for seed in range(3):
    b, c = beats_means(seed), clap_means(seed)
    both = pd.concat([standardized(b), standardized(c.loc[b.index])], axis=1)
    both.columns = range(both.shape[1])
    per_seed.append(two_per_family(both))
    beats_only.append(two_per_family(b))
    print(seed, per_seed[-1], beats_only[-1], flush=True)
table = pd.DataFrame({"BEATs shared + CLAP C": pd.DataFrame(per_seed).mean(), "BEATs shared alone (check)": pd.DataFrame(beats_only).mean()}).T
table["mean"] = table.mean(axis=1)
print(table.round(3).to_string())
out = {"table": table.to_dict(), "seed_means": [float(np.mean(list(p.values()))) for p in per_seed],
       "passed": bool(table.loc["BEATs shared + CLAP C", "mean"] >= 0.86)}
json.dump(out, open(HERE / "results/x11.json", "w"), indent=1, default=float)
print(out["passed"])
