"""X3 (ablation of X2, no Freesound in training): per-device centering of frozen CLAP recording vectors before a logistic probe (pre-registered in JOURNAL.md)."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from common import FAMILIES, HERE, clap_window_vectors, load_everything, ms

windows, info = load_everything()
is_training, is_validation, is_phone = ms.split(info)
vectors = clap_window_vectors(windows).astype(np.float32)
del windows
rec = info.drop_duplicates("recording").set_index("recording")
means = pd.DataFrame(vectors).groupby(info.recording.to_numpy()).mean()
rec = rec.loc[means.index]
no_fs = (info.dataset != "Freesound").to_numpy()
train = info[is_training & no_fs].recording.unique(); val = info[is_validation & no_fs].recording.unique(); phone = info[is_phone].recording.unique()


def centered(rs):
    x = means.loc[rs].to_numpy()
    ds = rec.dataset[rs].to_numpy()
    out = np.zeros_like(x)
    for d in np.unique(ds):
        # each device/source centred by the mean of ALL its recordings (no label used)
        allr = rec.index[rec.dataset == d]
        out[ds == d] = x[ds == d] - means.loc[allr].to_numpy().mean(0)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def plain(rs):
    return means.loc[rs].to_numpy()


def per_dataset(rs, pred):
    t = rec.loc[rs].assign(answer=pred)
    return {d: balanced_accuracy_score(p.family, p.answer) for d, p in t.groupby("dataset")}


ref = LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced").fit(plain(train), rec.family[train])
ref_val = float(np.mean(list(per_dataset(val, ref.predict(plain(val))).values())))
choices = {}
for C in [0.01, 0.1, 1, 10]:
    m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(centered(train), rec.family[train])
    choices[C] = float(np.mean(list(per_dataset(val, m.predict(centered(val))).values())))
    print(C, choices[C], flush=True)
C = max(choices, key=choices.get)
model = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(centered(train), rec.family[train])
# phones: read once
ans = rec.loc[phone].assign(answer=model.predict(centered(phone))).reset_index()
ref_ans = rec.loc[phone].assign(answer=ref.predict(plain(phone))).reset_index()
res = {"val_by_C": choices, "C": C, "val_x3": choices[C], "val_reference": ref_val,
       "phone_x3": balanced_accuracy_score(ans.family, ans.answer), "phone_x3_interval": list(ms.interval(ans)),
       "phone_reference": balanced_accuracy_score(ref_ans.family, ref_ans.answer),
       "phone_reference_interval": list(ms.interval(ref_ans)),
       "phone_x3_by_dataset": per_dataset(phone, ans.answer.to_numpy()), "n": len(phone)}
res["passed"] = bool(res["phone_x3"] >= res["phone_reference"] + 0.05 and res["val_x3"] >= ref_val)
json.dump(res, open(HERE / "results/x3.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
