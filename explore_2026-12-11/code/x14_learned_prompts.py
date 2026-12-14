"""X14: family text vectors = mean CLAP text vector of the labeled Freesound descriptions (pre-registered in JOURNAL.md)."""
import json
import numpy as np, pandas as pd, torch
from sklearn.metrics import balanced_accuracy_score
from transformers import ClapModel, ClapProcessor
from common import CACHE, FAMILIES, HERE, REPO, load_everything, ms

windows, info = load_everything()
_, is_validation, is_phone = ms.split(info)
is_validation = is_validation & (info.dataset != "Freesound").to_numpy()
del windows
clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").to("cuda").eval()
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
s = pd.read_csv(REPO / "data/freesound/sounds_all.csv").fillna("")
s["text"] = (s.name.str.replace(r"\.(wav|mp3|aif+|flac)$", "", regex=True) + ". " + s.tags.str.replace(" ", ", ")
             + ". " + s.description.str.slice(0, 300))


def text_vectors_of(sentences):
    out = []
    for i in range(0, len(sentences), 64):
        inputs = processor(text=sentences[i : i + 64], return_tensors="pt", padding=True, truncation=True, max_length=77).to("cuda")
        with torch.no_grad():
            o = clap.get_text_features(**inputs); o = o.pooler_output if hasattr(o, "pooler_output") else o
            out.append(torch.nn.functional.normalize(o, dim=-1).cpu().numpy())
    return np.concatenate(out)


tv = text_vectors_of(s.text.tolist())
learned = np.stack([tv[(s.family == f).to_numpy()].mean(0) for f in FAMILIES])
learned /= np.linalg.norm(learned, axis=1, keepdims=True)


def read(vectors, mask):
    rows = np.flatnonzero(mask)
    per = pd.DataFrame(vectors[rows]).groupby(info.recording.to_numpy()[rows]).mean()
    labels = info.drop_duplicates("recording").set_index("recording").loc[per.index].rename_axis("recording").reset_index()
    out = []
    for _, part in labels.groupby("dataset"):
        v = per.loc[part.recording].to_numpy(); v = v - v.mean(0); v /= np.linalg.norm(v, axis=1, keepdims=True)
        fam = [f for f in FAMILIES if f in set(part.family)]
        c = v @ learned[[FAMILIES.index(f) for f in fam]].T
        out.append(part.assign(answer=np.array(fam)[(c - c.mean(0)).argmax(1)]))
    return pd.concat(out, ignore_index=True)


res = {}
for name in ["clap_window_vectors"] + [f"clap_descriptions_{k}" for k in range(3)]:
    v = np.load(CACHE / f"{name}.npy").astype(np.float32)
    val = read(v, is_validation)
    ph = read(v, is_phone)
    res[name] = {"val": float(np.mean([balanced_accuracy_score(p.family, p.answer) for _, p in val.groupby("dataset")])),
                 "phone": balanced_accuracy_score(ph.family, ph.answer), "interval": list(ms.interval(ph)),
                 "by_phone": {d: balanced_accuracy_score(p.family, p.answer) for d, p in ph.groupby("dataset")}}
    print(name, json.dumps(res[name], default=float), flush=True)
res["D_mean"] = float(np.mean([res[f"clap_descriptions_{k}"]["phone"] for k in range(3)]))
res["passed"] = res["D_mean"] >= 0.67
json.dump(res, open(HERE / "results/x14.json", "w"), indent=1, default=float)
print(res["D_mean"], res["passed"])
