"""X4: X1 on per-device centred window vectors. gated-attention MIL head with dropout on frozen CLAP window vectors (see JOURNAL.md, pre-registered).

Choices on held-out surfaces only; phones scored once at the end.
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from torch import nn

from common import FAMILIES, HERE, SOURCES, clap_window_vectors, load_everything, ms

device = "cuda"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

windows, info = load_everything()
is_training, is_validation, is_phone = ms.split(info)  # same split as the chain (seed 0)
vectors = clap_window_vectors(windows).astype(np.float32)
del windows
for d in info.dataset.unique():  # centre each device/source by the mean of all its windows (no label)
    m = (info.dataset == d).to_numpy()
    vectors[m] -= vectors[m].mean(0)
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
print(len(info), "windows", is_training.sum(), "train", is_validation.sum(), "val", is_phone.sum(), "phone", flush=True)

recordings = info.drop_duplicates("recording").set_index("recording")
rows_of = info.groupby("recording").indices  # recording -> window rows
family_number = {f: i for i, f in enumerate(FAMILIES)}


def recs(mask):
    return info[mask].recording.unique()


train_recs, val_recs, phone_recs = recs(is_training), recs(is_validation), recs(is_phone)
cells = {}
for r in train_recs:
    cells.setdefault((recordings.dataset[r], recordings.family[r]), []).append(r)
cell_list = list(cells.values())
print(len(cells), "source x family cells", flush=True)

MAX_W = 32


def bag(r, rng=None):
    rows = rows_of[r]
    if len(rows) > MAX_W:
        rows = (rng.choice(rows, MAX_W, replace=False) if rng is not None else rows[:: int(np.ceil(len(rows) / MAX_W))])
    return vectors[rows]


def batch_of(rs, rng=None):
    bags = [bag(r, rng) for r in rs]
    n = max(len(b) for b in bags)
    x = np.zeros((len(bags), n, vectors.shape[1]), np.float32)
    m = np.zeros((len(bags), n), bool)
    for i, b in enumerate(bags):
        x[i, : len(b)], m[i, : len(b)] = b, True
    return torch.tensor(x, device=device), torch.tensor(m, device=device)


class MIL(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.window = nn.Sequential(nn.Dropout(p / 2), nn.Linear(512, 256), nn.GELU(), nn.Dropout(p))
        self.att_v, self.att_u, self.att_w = nn.Linear(256, 128), nn.Linear(256, 128), nn.Linear(128, 1)
        self.out = nn.Linear(256, 4)

    def forward(self, x, m):
        h = self.window(x)
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
        a = a.masked_fill(~m, -1e9).softmax(dim=1)
        return self.out((a.unsqueeze(-1) * h).sum(dim=1))


def predict(model, rs):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rs), 256):
            out.append(model(*batch_of(rs[i : i + 256])).softmax(dim=1).cpu().numpy())
    return np.concatenate(out)


def score_by_dataset(rs, chances):
    t = recordings.loc[rs].assign(answer=np.array(FAMILIES)[chances.argmax(1)])
    return {d: balanced_accuracy_score(p.family, p.answer) for d, p in t.groupby("dataset")}


def val_score(rs, chances):
    return float(np.mean(list(score_by_dataset(rs, chances).values())))


def train(p, seed, steps=3000, per_cell=4, checks=range(250, 3001, 250)):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MIL(p).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    history, states = [], {}
    for step in range(1, steps + 1):
        model.train()
        rs = [c[i] for c in cell_list for i in rng.integers(0, len(c), per_cell)]
        y = torch.tensor([family_number[recordings.family[r]] for r in rs], device=device)
        loss = nn.functional.cross_entropy(model(*batch_of(rs, rng)), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in checks:
            v = val_score(val_recs, predict(model, val_recs))
            history.append({"p": p, "seed": seed, "step": step, "val": v, "loss": float(loss)})
            states[step] = {k: t.detach().clone() for k, t in model.state_dict().items()}
            print(history[-1], flush=True)
    return model, history, states


# reference: logistic on mean vectors
mean_vec = lambda rs: np.stack([vectors[rows_of[r]].mean(0) for r in rs])  # noqa: E731
probe = LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced").fit(
    mean_vec(train_recs), recordings.family[train_recs])
ref_val = val_score(val_recs, probe.predict_proba(mean_vec(val_recs))[:, [list(probe.classes_).index(f) for f in FAMILIES]])
print("reference val", ref_val, flush=True)

# choose p and step on validation (seed 0), then 3 seeds with that choice
all_hist = []
best = None
for p in [0.1, 0.3, 0.5]:
    _, h, _ = train(p, seed=0)
    all_hist += h
    top = max(h, key=lambda r: r["val"])
    if best is None or top["val"] > best["val"]:
        best = top
print("chosen", best, flush=True)

phone_chances, val_scores = [], []
for seed in [0, 1, 2]:
    model, h, states = train(best["p"], seed=seed, steps=best["step"], checks=[best["step"]])
    model.load_state_dict(states[best["step"]])
    val_scores.append(h[-1]["val"])
    phone_chances.append(predict(model, phone_recs))

# phones: read once
truth = recordings.family[phone_recs].to_numpy()
per_seed = [balanced_accuracy_score(truth, np.array(FAMILIES)[c.argmax(1)]) for c in phone_chances]
together = np.mean(phone_chances, axis=0)
ans = recordings.loc[phone_recs].assign(answer=np.array(FAMILIES)[together.argmax(1)]).reset_index()
low, high = ms.interval(ans)
ref_phone_p = probe.predict_proba(mean_vec(phone_recs))[:, [list(probe.classes_).index(f) for f in FAMILIES]]
ref_ans = recordings.loc[phone_recs].assign(answer=np.array(FAMILIES)[ref_phone_p.argmax(1)]).reset_index()
rlow, rhigh = ms.interval(ref_ans)
ref_phone = balanced_accuracy_score(ref_ans.family, ref_ans.answer)
result = {
    "chosen": best, "val_x1_seeds": val_scores, "val_reference": ref_val,
    "phone_x1_per_seed": per_seed, "phone_x1_mean": float(np.mean(per_seed)),
    "phone_x1_together": balanced_accuracy_score(ans.family, ans.answer), "phone_x1_interval": [low, high],
    "phone_reference": ref_phone, "phone_reference_interval": [rlow, rhigh],
    "phone_x1_by_dataset": score_by_dataset(phone_recs, together),
    "phone_reference_by_dataset": score_by_dataset(phone_recs, ref_phone_p),
    "n_phone_recordings": len(phone_recs),
}
result["passed"] = bool(result["phone_x1_mean"] >= 0.5648 + 0.05 and np.mean(val_scores) >= 0.5443)  # vs X2
json.dump(result, open(OUT / "x4.json", "w"), indent=1, default=float)
pd.DataFrame(all_hist).to_csv(OUT / "x4_history.csv", index=False)
print(json.dumps(result, indent=1, default=float), flush=True)
