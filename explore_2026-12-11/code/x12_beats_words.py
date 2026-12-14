"""X12: BEATs fully fine-tuned to match the CLAP text vectors of the Freesound descriptions (test D with BEATs as the
sound encoder + a linear projection). Generated from clap_descriptions.ipynb. Reads ~/hear-you-scrape, writes ~/hys-explore."""
import os, sys
os.chdir(os.path.expanduser("~/hear-you-scrape")); sys.path.insert(0, os.getcwd())
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.metrics import balanced_accuracy_score
from transformers import ClapModel, ClapProcessor

from mixed_sources import FAMILIES, augment, interval, load_everything, read_audio, split

device = "cuda"
import sys
OUT = Path.home() / "hys-explore"
(OUT / "models").mkdir(parents=True, exist_ok=True)
from sklearn.linear_model import LogisticRegression

described = pd.read_csv("data/freesound/sounds_described.csv").fillna("")
described["text"] = (described.name.str.replace(r"\.(wav|mp3|aif+|flac)$", "", regex=True) + ". "
                     + described.tags.str.replace(" ", ", ") + ". " + described.description.str.slice(0, 300))
print(len(described), "sounds")
for text in described.text.sample(8, random_state=0):
    print("-", text[:160])

if not Path("cache/described_windows.npz").exists():
    windows_list, owners = [], []
    for number, row in enumerate(described.itertuples()):
        pieces = read_audio(row.file, most=8)
        windows_list.append(pieces.astype(np.float16))
        owners += [number] * len(pieces)
    np.savez("cache/described_windows.npz", windows=np.concatenate(windows_list), owner=np.array(owners))
saved = np.load("cache/described_windows.npz")
described_windows, owner = saved["windows"], saved["owner"]
print(len(described_windows), "windows")

windows, info = load_everything()
_, is_validation, is_phone = split(info)
is_validation = is_validation & (info.dataset != "Freesound").to_numpy()

model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(device).eval()
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
original = {k: v.detach().clone() for k, v in model.state_dict().items()}


def text_vectors_of(sentences):
    out = []
    for i in range(0, len(sentences), 64):
        inputs = processor(text=sentences[i : i + 64], return_tensors="pt", padding=True, truncation=True,
                           max_length=77).to(device)
        with torch.no_grad():
            out.append(torch.nn.functional.normalize(model.get_text_features(**inputs).pooler_output, dim=-1))
    return torch.cat(out)


sound_texts = text_vectors_of(described.text.tolist())
templates = ["the sound of scraping {}", "a stick scratching a {} surface", "rubbing a finger on {}",
             "friction noise of sliding on {}", "scratching {}"]
words = {"wood": ["wood", "a wooden board", "timber"], "metal": ["metal", "steel", "aluminium"],
         "textile": ["fabric", "cloth", "textile"], "polymer": ["plastic", "rubber", "vinyl"]}
family_texts = torch.stack([
    torch.nn.functional.normalize(text_vectors_of([t.format(w) for t in templates for w in words[f]]).mean(0), dim=0)
    for f in FAMILIES])

mel_filters = torch.tensor(processor.feature_extractor.mel_filters_slaney, dtype=torch.float32, device=device)
hann = torch.hann_window(1024, device=device)


sys.path.insert(0, str(Path("models/beats").resolve()))
from BEATs import BEATs, BEATsConfig
beats_checkpoint = torch.load("models/beats/BEATs_iter3_plus_AS2M.pt", map_location="cpu", weights_only=True)
beats = BEATs(BEATsConfig(beats_checkpoint["cfg"]))
beats.load_state_dict(beats_checkpoint["model"])
_preprocess = beats.preprocess
def _preprocess32(source, **kwargs):
    with torch.autocast("cuda", enabled=False):  # the BEATs filter bank overflows in fp16
        return _preprocess(source.float(), **kwargs)
beats.preprocess = _preprocess32
beats = beats.to(device)
projection = torch.nn.Linear(768, 512).to(device)
beats_initial = {k: v.detach().clone() for k, v in beats.state_dict().items()}
projection_initial = {k: v.detach().clone() for k, v in projection.state_dict().items()}


def beats_features(x):
    with torch.autocast("cuda", dtype=torch.float16):
        return beats.extract_features(x.float() * 0.1)[0].mean(dim=1).float()


def sound_vectors(x):
    # X12: BEATs + a linear projection into the CLAP text space
    return torch.nn.functional.normalize(projection(beats_features(x)), dim=-1)


def read_with_text(rows_mask):
    rows = np.flatnonzero(rows_mask)
    vectors = []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            vectors.append(sound_vectors(torch.tensor(windows[rows[i : i + 32]].astype(np.float32),
                                                      device=device)).cpu().numpy())
    per_recording = pd.DataFrame(np.concatenate(vectors)).groupby(info.recording.to_numpy()[rows]).mean()
    labels = info.drop_duplicates("recording").set_index("recording").loc[per_recording.index]
    labels = labels.rename_axis("recording").reset_index()
    answers = []
    for _, part in labels.groupby("dataset"):
        v = per_recording.loc[part.recording].to_numpy()
        v = v - v.mean(axis=0)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        families = [f for f in FAMILIES if f in set(part.family)]
        cosine = v @ family_texts.cpu().numpy()[[FAMILIES.index(f) for f in families]].T
        answers.append(part.assign(answer=np.array(families)[(cosine - cosine.mean(axis=0)).argmax(axis=1)]))
    return pd.concat(answers, ignore_index=True)


def validation_score():
    answers = read_with_text(is_validation)
    return np.mean([balanced_accuracy_score(p.family, p.answer) for _, p in answers.groupby("dataset")])

trained_parts = list(beats.parameters())
first = np.searchsorted(owner, np.arange(len(described)))
count = np.bincount(owner, minlength=len(described))
has_windows = np.flatnonzero(count > 0)


def train(seed, steps=3000, batch=16, rate=1e-5, checks=(500, 1000, 2000, 3000)):
    beats.load_state_dict(beats_initial)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in trained_parts + list(projection.parameters()):
        p.requires_grad_(True)
    torch.manual_seed(seed)
    projection.reset_parameters()
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW([{"params": trained_parts, "lr": rate}, {"params": list(projection.parameters()), "lr": 1e-3}], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[rate, 1e-3], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    scale = float(model.logit_scale_a.exp())
    best, history = (-1, None), []
    for step in range(1, steps + 1):
        beats.train(); projection.train()
        sounds = rng.choice(has_windows, batch, replace=False)
        rows = first[sounds] + rng.integers(0, count[sounds])
        x = augment(torch.tensor(described_windows[rows].astype(np.float32), device=device), rng)
        logits = scale * sound_vectors(x) @ sound_texts[sounds].T
        same = torch.arange(batch, device=device)
        loss = (torch.nn.functional.cross_entropy(logits, same) + torch.nn.functional.cross_entropy(logits.T, same)) / 2
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if step in checks:
            beats.eval(); projection.eval()
            score = validation_score()
            history.append({"seed": seed, "step": step, "validation": score})
            print(seed, step, round(score, 3), flush=True)
            if score > best[0]:
                best = (score, ({k: v.detach().clone().cpu() for k, v in beats.state_dict().items()},
                                {k: v.detach().clone().cpu() for k, v in projection.state_dict().items()}))
    beats.load_state_dict(best[1][0]); projection.load_state_dict(best[1][1])
    beats.eval(); projection.eval()
    return history




def phone_beats_means():
    rows = np.flatnonzero(is_phone)
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            out.append(beats_features(torch.tensor(windows[rows[i : i + 32]].astype(np.float32), device=device)).cpu().numpy())
    return pd.DataFrame(np.concatenate(out)).groupby(info.recording.to_numpy()[rows]).mean()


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



import json
results = []
for seed in [0, 1, 2]:
    history = train(seed)
    answers = read_with_text(is_phone)
    low, high = interval(answers)
    few = two_per_family(phone_beats_means())
    results.append({"seed": seed, "phone_text": balanced_accuracy_score(answers.family, answers.answer),
                    "interval": [low, high], "two_labels": few, "two_labels_mean": float(np.mean(list(few.values()))),
                    "history": history})
    print(json.dumps(results[-1], default=float), flush=True)
summary = {"per_seed": results, "phone_text_mean": float(np.mean([r["phone_text"] for r in results])),
           "two_labels_mean": float(np.mean([r["two_labels_mean"] for r in results]))}
summary["passed_zero_label"] = summary["phone_text_mean"] >= 0.67
summary["passed_two_labels"] = summary["two_labels_mean"] >= 0.86
json.dump(summary, open(OUT / "results/x12.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in summary.items() if k != "per_seed"}, default=float))
