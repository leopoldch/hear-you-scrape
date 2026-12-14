"""X7: X2 on clap_descriptions (D) vectors, per seed. per-device centering of frozen CLAP recording vectors before a logistic probe (pre-registered in JOURNAL.md)."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from common import FAMILIES, HERE, clap_window_vectors, load_everything, ms

windows, info = load_everything()
is_training, is_validation, is_phone = ms.split(info)
all_res = []
for seed in [0, 1, 2]:
    vectors = clap_window_vectors(windows, checkpoint=str(ms.Path("models/clap_descriptions") / f"seed_{seed}.pt"), name=f"clap_descriptions_{seed}").astype(np.float32)
    rec = info.drop_duplicates("recording").set_index("recording")
    means = pd.DataFrame(vectors).groupby(info.recording.to_numpy()).mean()
    rec = rec.loc[means.index]
    train = info[is_training].recording.unique(); val = info[is_validation].recording.unique(); phone = info[is_phone].recording.unique()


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
    res = {"val_by_C": choices, "C": C, "val_x2": choices[C], "val_reference": ref_val,
           "phone_x2": balanced_accuracy_score(ans.family, ans.answer), "phone_x2_interval": list(ms.interval(ans)),
           "phone_reference": balanced_accuracy_score(ref_ans.family, ref_ans.answer),
           "phone_reference_interval": list(ms.interval(ref_ans)),
           "phone_x2_by_dataset": per_dataset(phone, ans.answer.to_numpy()), "n": len(phone)}
    res["passed"] = bool(res["phone_x2"] >= res["phone_reference"] + 0.05 and res["val_x2"] >= ref_val)
    all_res.append(res); print(json.dumps(res, default=float), flush=True)
summary = {"per_seed": all_res, "phone_mean": float(np.mean([r["phone_x2"] for r in all_res]))}
summary["passed"] = bool(summary["phone_mean"] >= 0.67)
json.dump(summary, open(HERE / "results/x7.json", "w"), indent=1, default=float)
print(json.dumps(summary, default=float))
