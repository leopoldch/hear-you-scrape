"""B2 of PISTES_LEO_2026-12-14.md: the strict k = 0 reading with the 4 families always available.

python lodo/read4.py          (from the repository root, CPU only)
The registered reading (lodo.read) chooses among the families present in the target. Only TUM lacks a family
(no textile), so only TUM can change. For every method this writes results/lodo/<method>/TUM_<seed>_answer4.csv
(columns answer4, answer4_inductive when available) and results/lodo/summary_read4.csv (Macro etc. with TUM read
with 4 outputs, the other targets unchanged).
- L0-L6: transductive from the saved target vectors; same text vectors and centring as lodo.read.
- L0 inductive: the training reference of lodo.evaluate rebuilt exactly (same split, same 300-recording draw)
  from the L0 vectors of each dataset (original CLAP, saved when that dataset was the target).
- L7 sondes: the probe of frozen.py refitted for TUM (same C, scaler, centring), argmax over the 4 classes.
- Not redone: inductive for trained methods (their source vectors were not kept), L7_m2d_clap_text.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import summary as S  # noqa: E402
from mixed_sources import load_everything  # noqa: E402

R = Path("results/lodo")
FAMILIES = ["wood", "metal", "textile", "polymer"]
TARGETS = S.TARGETS
PARTNER = {"LMT108": "LMT69", "LMT69": "LMT108"}

windows, info = load_everything()
del windows
domain = info.dataset.to_numpy()
recording = info.recording.to_numpy()
labels_of = info.drop_duplicates("recording").set_index("recording")


TEMPLATES = ["the sound of scraping {}", "a stick scratching a {} surface", "rubbing a finger on {}",
             "friction noise of sliding on {}", "scratching {}"]  # same as lodo.py
WORDS = {"wood": ["wood", "a wooden board", "timber"], "metal": ["metal", "steel", "aluminium"],
         "textile": ["fabric", "cloth", "textile"], "polymer": ["plastic", "rubber", "vinyl"]}


def text_matrix():
    # same sentences as lodo.py, original CLAP text tower (CPU)
    import torch
    from transformers import ClapModel, ClapProcessor
    model = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
    processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    out = []
    for f in FAMILIES:
        s = [t.format(w) for t in TEMPLATES for w in WORDS[f]]
        inputs = processor(text=s, return_tensors="pt", padding=True, truncation=True, max_length=77)
        with torch.no_grad():
            v = model.get_text_features(**inputs)
        v = torch.nn.functional.normalize(getattr(v, "pooler_output", v), dim=-1).mean(0)
        out.append(torch.nn.functional.normalize(v, dim=0).numpy())
    return np.stack(out).astype(np.float64)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def read4(x, center, shift=None):
    c = unit(x - center) @ TXT.T
    c = c - (c.mean(0) if shift is None else shift)
    return np.array(FAMILIES)[c.argmax(1)], c


def sources_for(target):
    return [d for d in TARGETS if d != target and d != PARTNER.get(target)]


def training_mask(target, share=0.15):
    # copy of lodo.split_for with SPLIT_MIN = 1 (the registered split)
    rng = np.random.default_rng(0)
    used = np.isin(domain, sources_for(target))
    surfaces = info[used].drop_duplicates("surface")
    held_out = set()
    for _, group in surfaces.groupby(["dataset", "family"]):
        held_out |= set(rng.choice(group.surface, max(1, round(share * len(group))), replace=False))
    return used & ~info.surface.isin(held_out).to_numpy()


def drawn_recordings(mask, most=300):
    # copy of the draw in lodo.recording_vectors(mask, most_per_source=300)
    rows = np.flatnonzero(mask)
    rng = np.random.default_rng(0)
    keep = []
    for d in np.unique(domain[rows]):
        recs = np.unique(recording[rows][domain[rows] == d])
        if len(recs) > most:
            recs = rng.choice(recs, most, replace=False)
        keep.append(recs)
    return np.concatenate(keep)


TXT = text_matrix()
out_rows = []
methods = [m for m in ["L0", "L1", "L2", "L3", "L4", "L5", "L6", "L5b"] if (R / m).exists()]

# check: with the families present, our reading must reproduce the saved answers
for t in TARGETS:
    v = pd.read_csv(R / "L0" / f"{t}_0_vectors.csv.gz", index_col=0)
    a = pd.read_csv(R / "L0" / f"{t}_0.csv").set_index("recording").loc[v.index]
    idx = [FAMILIES.index(f) for f in FAMILIES if f in set(a.family)]
    c = unit(v.to_numpy(np.float64) - v.to_numpy(np.float64).mean(0)) @ TXT[idx].T
    again = np.array(FAMILIES)[idx][(c - c.mean(0)).argmax(1)]
    agree = (again == a.answer.to_numpy()).mean()
    assert agree > 0.995, (t, agree)

L0_vectors = pd.concat([pd.read_csv(R / "L0" / f"{t}_0_vectors.csv.gz", index_col=0) for t in TARGETS])
L0_vectors = L0_vectors[~L0_vectors.index.duplicated()]

for method in methods:
    for f in sorted((R / method).glob("TUM_[0-9]_vectors.csv.gz")):
        seed = int(f.name.split("_")[1])
        v = pd.read_csv(f, index_col=0)
        a = pd.read_csv(R / method / f"TUM_{seed}.csv").set_index("recording").loc[v.index]
        x = v.to_numpy(np.float64)
        answer4, _ = read4(x, x.mean(0))
        a = a.assign(answer4=answer4)
        if method == "L0":
            ref = L0_vectors.loc[drawn_recordings(training_mask("TUM"))]
            per = [ref[labels_of.loc[ref.index].dataset.to_numpy() == d].to_numpy(np.float64)
                   for d in np.unique(labels_of.loc[ref.index].dataset)]
            center = np.mean([p.mean(0) for p in per], axis=0)
            shift = np.mean([(unit(p - center) @ TXT.T).mean(0) for p in per], axis=0)
            a = a.assign(answer4_inductive=read4(x, center, shift)[0])
            # check against the saved 3-family inductive answer
            idx = [0, 1, 3]
            c = unit(x - center) @ TXT[idx].T - shift[idx]
            agree = (np.array(FAMILIES)[idx][c.argmax(1)] == a.answer_inductive.to_numpy()).mean()
            print("L0 TUM inductive rebuild agreement", round(agree, 3), flush=True)
        a.reset_index().to_csv(R / method / f"TUM_{seed}_answer4.csv", index=False)

# L7 probes, TUM only
for name in ["clap", "beats", "m2d", "m2d_clap", "audio_jepa"]:
    path = Path("cache") / f"lodo_frozen_{name}.npy"
    if not path.exists():
        continue
    means = pd.DataFrame(np.load(path).astype(np.float32)).groupby(recording).mean()
    train = np.unique(recording[training_mask("TUM")])
    test = np.unique(recording[domain == "TUM"])
    part = labels_of.loc[test].rename_axis("recording").reset_index()
    got = {}
    for reading in ["inductive", "transductive"]:
        x = means.copy()
        if reading == "transductive":
            ds = labels_of.loc[means.index].dataset.to_numpy()
            for d in np.unique(ds):
                x.iloc[ds == d] = x.iloc[ds == d] - x.iloc[ds == d].mean()
        scaler = StandardScaler().fit(x.loc[train])
        probe = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(
            scaler.transform(x.loc[train]), labels_of.loc[train].family)
        got[reading] = probe.predict(scaler.transform(x.loc[test]))
    part.assign(answer4=got["transductive"], answer4_inductive=got["inductive"]).to_csv(
        R / f"L7_{name}" / "TUM_0_answer4.csv", index=False)

# summary: TUM replaced by its 4-output reading, everything else as registered
for method in methods + [f"L7_{n}" for n in ["clap", "beats", "m2d", "m2d_clap", "audio_jepa"]]:
    table = S.answers(method)
    if table is None:
        continue
    for column, four, reading in [("answer", "answer4", "transductive"), ("answer_inductive", "answer4_inductive", "inductive")]:
        per = S.score(table, column)
        tum = []
        for f in (R / method).glob("TUM_[0-9]_answer4.csv"):
            a = pd.read_csv(f)
            if four in a:
                tum.append(balanced_accuracy_score(a.family, a[four]))
        if not tum:
            continue
        before = per["TUM"]
        per["TUM"] = float(np.mean(tum))
        m = S.metrics(per)
        out_rows.append({"method": method, "reading": reading, "TUM 3 outputs": before, "TUM 4 outputs": per["TUM"], **m})

out = pd.DataFrame(out_rows)
out.to_csv(R / "summary_read4.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
