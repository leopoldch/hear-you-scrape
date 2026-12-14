"""X5: late fusion of centred CLAP text zero-shot and the X2 probe (pre-registered in JOURNAL.md)."""
import json
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from transformers import ClapModel, ClapProcessor
from common import FAMILIES, HERE, clap_window_vectors, load_everything, ms

windows, info = load_everything()
is_training, is_validation, is_phone = ms.split(info)
vectors = clap_window_vectors(windows).astype(np.float32)
del windows
rec = info.drop_duplicates("recording").set_index("recording")
means = pd.DataFrame(vectors).groupby(info.recording.to_numpy()).mean()
rec = rec.loc[means.index]
train = info[is_training].recording.unique(); val = info[is_validation].recording.unique(); phone = info[is_phone].recording.unique()


def centered(rs):
    x = means.loc[rs].to_numpy(); ds = rec.dataset[rs].to_numpy(); out = np.zeros_like(x)
    for d in np.unique(ds):
        out[ds == d] = x[ds == d] - means.loc[rec.index[rec.dataset == d]].to_numpy().mean(0)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").to("cuda").eval()
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
templates = ["the sound of scraping {}", "a stick scratching a {} surface", "rubbing a finger on {}",
             "friction noise of sliding on {}", "scratching {}"]
words = {"wood": ["wood", "a wooden board", "timber"], "metal": ["metal", "steel", "aluminium"],
         "textile": ["fabric", "cloth", "textile"], "polymer": ["plastic", "rubber", "vinyl"]}
text = []
for f in FAMILIES:
    inputs = processor(text=[t.format(w) for t in templates for w in words[f]], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        o = clap.get_text_features(**inputs); o = o.pooler_output if hasattr(o, "pooler_output") else o
        m = nn.functional.normalize(o, dim=-1).mean(0)
    text.append((m / m.norm()).cpu().numpy())
text = np.array(text)


def text_p(rs):
    z = centered(rs) @ text.T / 0.05
    z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)


probe = LogisticRegression(C=1, max_iter=5000, class_weight="balanced").fit(centered(train), rec.family[train])
order = [list(probe.classes_).index(f) for f in FAMILIES]
probe_p = lambda rs: probe.predict_proba(centered(rs))[:, order]  # noqa: E731


def per_dataset(rs, p):
    t = rec.loc[rs].assign(answer=np.array(FAMILIES)[p.argmax(1)])
    return {d: balanced_accuracy_score(q.family, q.answer) for d, q in t.groupby("dataset")}


vals = {w: float(np.mean(list(per_dataset(val, w * text_p(val) + (1 - w) * probe_p(val)).values()))) for w in [0, .25, .5, .75, 1]}
print(vals, flush=True)
w = max(vals, key=vals.get)
p = w * text_p(phone) + (1 - w) * probe_p(phone)
ans = rec.loc[phone].assign(answer=np.array(FAMILIES)[p.argmax(1)]).reset_index()
res = {"val_by_w": vals, "w": w, "val_x5": vals[w], "phone_x5": balanced_accuracy_score(ans.family, ans.answer),
       "phone_x5_interval": list(ms.interval(ans)), "phone_x5_by_dataset": per_dataset(phone, p), "n": len(phone)}
res["passed"] = bool(res["phone_x5"] >= 0.5648 + 0.05 and res["val_x5"] >= 0.5443)
json.dump(res, open(HERE / "results/x5.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
