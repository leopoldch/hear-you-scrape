"""X9: clap_descriptions (test D) + the family loss of shared_clap (test C), summed with equal weight.
Generated from clap_descriptions.ipynb. Runs in ~/hear-you-scrape (reads only), writes to ~/hys-explore."""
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
OUT = Path.home() / "hys-explore"
(OUT / "models").mkdir(parents=True, exist_ok=True)
from mixed_sources import SOURCES, cells_of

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
is_training, is_validation, is_phone = split(info)
cells = cells_of(info, is_training)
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


def sound_vectors(x):
    with torch.autocast("cuda", enabled=False):
        x = torchaudio.functional.resample(x.float() * 0.1, 16000, 48000).repeat(1, 20)
        power = torch.stft(x, 1024, 480, window=hann, return_complex=True).abs() ** 2
        mel = (10 * torch.log10(torch.clamp(mel_filters.T @ power, min=1e-10))).transpose(1, 2)[:, None]
    longer = torch.zeros(len(x), 1, dtype=torch.bool, device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model.get_audio_features(input_features=mel, is_longer=longer).pooler_output
    return torch.nn.functional.normalize(out.float(), dim=-1)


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

trained_parts = list(model.audio_model.parameters()) + list(model.audio_projection.parameters())
first = np.searchsorted(owner, np.arange(len(described)))
count = np.bincount(owner, minlength=len(described))
has_windows = np.flatnonzero(count > 0)


def train(seed, steps=3000, batch=16, rate=1e-5, checks=(500, 1000, 2000, 3000)):
    model.load_state_dict(original)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in trained_parts:
        p.requires_grad_(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keys = list(cells)
    bias = torch.zeros(len(SOURCES), len(FAMILIES), device=device, requires_grad=True)
    optimizer = torch.optim.AdamW([{"params": trained_parts, "lr": rate}, {"params": [bias], "lr": 1e-2}], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[rate, 1e-2], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    scale = float(model.logit_scale_a.exp())
    best, history = (-1, None), []
    for step in range(1, steps + 1):
        model.train()
        sounds = rng.choice(has_windows, batch, replace=False)
        rows = first[sounds] + rng.integers(0, count[sounds])
        x = augment(torch.tensor(described_windows[rows].astype(np.float32), device=device), rng)
        logits = scale * sound_vectors(x) @ sound_texts[sounds].T
        same = torch.arange(batch, device=device)
        loss = (torch.nn.functional.cross_entropy(logits, same) + torch.nn.functional.cross_entropy(logits.T, same)) / 2
        # X9: + the family loss of shared_clap.ipynb on the labeled mix (same number of windows per source x family)
        picked = [keys[k] for k in rng.integers(0, len(keys), batch)]
        mix_rows = np.array([rng.choice(cells[key]) for key in picked])
        xm = augment(torch.tensor(windows[mix_rows].astype(np.float32), device=device), rng)
        truth = torch.tensor([FAMILIES.index(f) for _, f in picked], device=device)
        source = torch.tensor([SOURCES.index(s) for s, _ in picked], device=device)
        family_logits = scale * sound_vectors(xm) @ family_texts.T + bias[source]
        loss = loss + torch.nn.functional.cross_entropy(family_logits, truth)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if step in checks:
            model.eval()
            score = validation_score()
            history.append({"seed": seed, "step": step, "validation": score})
            print(seed, step, round(score, 3), flush=True)
            if score > best[0]:
                best = (score, {k: v.detach().clone().cpu() for k, v in model.state_dict().items()
                                if k.startswith("audio_")})
    model.load_state_dict(best[1], strict=False)
    model.eval()
    return history


SEEDS = [0, 1, 2]
answers_file, history_file = OUT / "results/x9_answers.csv", OUT / "results/x9_history.csv"
done = pd.read_csv(answers_file) if answers_file.exists() else pd.DataFrame(columns=["seed"])
for seed in SEEDS:
    if (done.seed == seed).any():
        continue
    history = train(seed)
    torch.save({k: v for k, v in model.state_dict().items() if k.startswith("audio_")},
               OUT / f"models/x9_seed_{seed}.pt")
    read_with_text(is_phone).assign(seed=seed).to_csv(answers_file, mode="a", header=not answers_file.exists(),
                                                       index=False)
    pd.DataFrame(history).to_csv(history_file, mode="a", header=not history_file.exists(), index=False)

model.load_state_dict(original)
before = read_with_text(is_phone)
answers = pd.read_csv(answers_file)
per_seed = [balanced_accuracy_score(p.family, p.answer) for _, p in answers.groupby("seed")]
low, high = interval(answers[answers.seed == SEEDS[0]])
before_low, before_high = interval(before)
phones = pd.DataFrame([
    {"model": "X9: Freesound words + family loss", "score": np.mean(per_seed),
     "seeds": " / ".join(f"{s:.2f}" for s in per_seed), "low (seed 0)": low, "high (seed 0)": high},
    {"model": "CLAP before", "score": balanced_accuracy_score(before.family, before.answer),
     "low (seed 0)": before_low, "high (seed 0)": before_high},
]).set_index("model")
phones.to_csv(OUT / "results/x9_phones.csv")
gain = phones.score.iloc[0] - phones.score.iloc[1]
print("pass mark:", "yes" if phones.score.iloc[0] >= 0.5 and gain >= 0.05 else "no", f"(gain {gain:+.2f})")
phones.round(2)
import json
print(phones.round(3).to_string(), flush=True)
json.dump({"per_seed": per_seed, "phone_mean": float(np.mean(per_seed)), "interval_seed0": [low, high],
           "passed": bool(np.mean(per_seed) >= 0.67)}, open(OUT / "results/x9.json", "w"), default=float)
