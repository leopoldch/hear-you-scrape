"""Leave-one-domain-out benchmark of lodo/plan.md: every dataset becomes the unknown one in turn.

Run from the repository root:
    python lodo/lodo.py L0            # CLAP + text, no training
    python lodo/lodo.py L1 [L2 ...]   # fine-tuning methods, 10 targets x 3 seeds
A stopped run starts again where it was: one CSV per (method, target, seed) in results/lodo/.
"""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.metrics import balanced_accuracy_score
from transformers import ClapModel, ClapProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mixed_sources import FAMILIES, augment, load_everything, read_audio  # noqa: E402

device = "cuda"
OUT = Path("results/lodo")
TARGETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Freesound",
           "Phone pilot", "Colleague phone", "Phone F"]
PARTNER = {"LMT108": "LMT69", "LMT69": "LMT108"}  # strict variant: they share textures
SEEDS = [0, 1, 2]
CHECKS = (500, 1000, 2000, 3000)
STEPS = 3000
if os.environ.get("LODO_SMOKE"):  # a quick check that the code runs: not a result
    OUT, TARGETS_RUN, SEEDS, CHECKS, STEPS = Path("results/lodo_smoke"), ["SENS3"], [0], (20, 40), 40
else:
    TARGETS_RUN = TARGETS

# ---------------------------------------------------------------- data
windows, info = load_everything()
info["dataset"] = info.dataset.astype(str)
domain = info.dataset.to_numpy()
recording = info.recording.to_numpy()
labels_of = info.drop_duplicates("recording").set_index("recording")


def sources_for(target):
    return [d for d in TARGETS if d != target and d != PARTNER.get(target)]


SPLIT_MIN = 1  # B1 (PISTES_LEO_2026-12-14.md): methods named "...b" use 2 = hold out only cells with >= 2 surfaces


def split_for(target, share=0.15):
    # training / validation (15 % of the surfaces of each source x family of the training sources)
    # SPLIT_MIN = 1 (registered plan): a cell with a single surface loses it to validation (Phone F, Phone pilot)
    rng = np.random.default_rng(0)
    used = np.isin(domain, sources_for(target))
    surfaces = info[used].drop_duplicates("surface")
    held_out = set()
    for _, group in surfaces.groupby(["dataset", "family"]):
        if len(group) < SPLIT_MIN:
            continue
        held_out |= set(rng.choice(group.surface, max(1, round(share * len(group))), replace=False))
    is_validation = used & info.surface.isin(held_out).to_numpy()
    return used & ~is_validation, is_validation, domain == target


# ---------------------------------------------------------------- CLAP
model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(device).eval()
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
original = {k: v.detach().clone() for k, v in model.state_dict().items()}
templates = ["the sound of scraping {}", "a stick scratching a {} surface", "rubbing a finger on {}",
             "friction noise of sliding on {}", "scratching {}"]
words = {"wood": ["wood", "a wooden board", "timber"], "metal": ["metal", "steel", "aluminium"],
         "textile": ["fabric", "cloth", "textile"], "polymer": ["plastic", "rubber", "vinyl"]}


def text_vectors_of(sentences):
    out = []
    for i in range(0, len(sentences), 64):
        inputs = processor(text=sentences[i : i + 64], return_tensors="pt", padding=True, truncation=True,
                           max_length=77).to(device)
        with torch.no_grad():
            out.append(torch.nn.functional.normalize(model.get_text_features(**inputs).pooler_output, dim=-1))
    return torch.cat(out)


family_texts = torch.stack([
    torch.nn.functional.normalize(text_vectors_of([t.format(w) for t in templates for w in words[f]]).mean(0), dim=0)
    for f in FAMILIES])
mel_filters = torch.tensor(processor.feature_extractor.mel_filters_slaney, dtype=torch.float32, device=device)
hann = torch.hann_window(1024, device=device)


def sound_vectors(x, net=None):
    # same preparation as shared_clap.ipynb: 48 kHz, repeated to fill 10 s, mel spectrogram in dB
    net = net or model
    with torch.autocast("cuda", enabled=False):
        x = torchaudio.functional.resample(x.float() * 0.1, 16000, 48000).repeat(1, 20)
        power = torch.stft(x, 1024, 480, window=hann, return_complex=True).abs() ** 2
        mel = (10 * torch.log10(torch.clamp(mel_filters.T @ power, min=1e-10))).transpose(1, 2)[:, None]
    longer = torch.zeros(len(x), 1, dtype=torch.bool, device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        out = net.get_audio_features(input_features=mel, is_longer=longer).pooler_output
    return torch.nn.functional.normalize(out.float(), dim=-1)


def recording_vectors(mask, most_per_source=None, rng_seed=0):
    # mean vector of the windows of each recording (optionally at most N recordings per source)
    rows = np.flatnonzero(mask)
    if most_per_source:
        rng = np.random.default_rng(rng_seed)
        keep = []
        for d in np.unique(domain[rows]):
            recs = np.unique(recording[rows][domain[rows] == d])
            if len(recs) > most_per_source:
                recs = rng.choice(recs, most_per_source, replace=False)
            keep.append(rows[np.isin(recording[rows], recs) & (domain[rows] == d)])
        rows = np.concatenate(keep)
    vectors = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            x = torch.tensor(windows[rows[i : i + 64]].astype(np.float32), device=device)
            vectors.append(sound_vectors(x).cpu().numpy())
    return pd.DataFrame(np.concatenate(vectors)).groupby(recording[rows]).mean()


def read(vectors, center, cosine_center=None):
    # closest family sentence among the families present; transductive if center / cosine_center come
    # from the same recordings, inductive if they come from the training sources
    part = labels_of.loc[vectors.index].rename_axis("recording").reset_index()
    families = [f for f in FAMILIES if f in set(part.family)]
    v = vectors.to_numpy() - center
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    cosine = v @ family_texts.cpu().numpy()[[FAMILIES.index(f) for f in families]].T
    shift = cosine.mean(axis=0) if cosine_center is None else cosine_center[[FAMILIES.index(f) for f in families]]
    return part.assign(answer=np.array(families)[(cosine - shift).argmax(axis=1)])


def inductive_reference(train_vectors):
    # mean of the per-source means of the training sources, and the mean cosine to each family there
    per_source = [train_vectors[domain_of(train_vectors.index) == d].to_numpy() for d in
                  np.unique(domain_of(train_vectors.index))]
    center = np.mean([p.mean(0) for p in per_source], axis=0)
    cos = []
    for p in per_source:
        v = p - center
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        cos.append((v @ family_texts.cpu().numpy().T).mean(0))
    return center, np.mean(cos, axis=0)


def domain_of(recs):
    return labels_of.loc[recs].dataset.to_numpy()


def validation_score(is_validation):
    vectors = recording_vectors(is_validation)
    scores = []
    for d in np.unique(domain_of(vectors.index)):
        part = vectors[domain_of(vectors.index) == d]
        answers = read(part, part.to_numpy().mean(0))
        scores.append(balanced_accuracy_score(answers.family, answers.answer))
    return float(np.mean(scores))


def evaluate(target, is_training, is_target):
    target_vectors = recording_vectors(is_target)
    trans = read(target_vectors, target_vectors.to_numpy().mean(0))
    center, cos_center = inductive_reference(recording_vectors(is_training, most_per_source=300))
    ind = read(target_vectors, center, cos_center)
    return trans.assign(answer_inductive=ind.answer.to_numpy()), target_vectors


# ---------------------------------------------------------------- training
SOURCE_INDEX = {d: i for i, d in enumerate(TARGETS)}
teacher = None


def get_teacher():
    global teacher
    if teacher is None:
        teacher = copy.deepcopy(model).eval()
        teacher.load_state_dict(original)
        for p in teacher.parameters():
            p.requires_grad_(False)
    return teacher


described = None


def described_data(target):
    # Freesound sounds with their own name, tags and description (clap_descriptions.ipynb); none if Freesound is
    # the target
    global described
    if target == "Freesound":
        return None
    if described is None:
        table = pd.read_csv("data/freesound/sounds_described.csv").fillna("")
        table["text"] = (table.name.str.replace(r"\.(wav|mp3|aif+|flac)$", "", regex=True) + ". "
                         + table.tags.str.replace(" ", ", ") + ". " + table.description.str.slice(0, 300))
        saved = np.load("cache/described_windows.npz")
        owner = saved["owner"]
        described = {"windows": saved["windows"], "texts": text_vectors_of(table.text.tolist()),
                     "first": np.searchsorted(owner, np.arange(len(table))),
                     "count": np.bincount(owner, minlength=len(table))}
        described["has"] = np.flatnonzero(described["count"] > 0)
    return described


def supcon(z, families, sources, temperature=0.1):
    # positives: same family, other source
    z = torch.nn.functional.normalize(z.float(), dim=1)
    similarity = z @ z.T / temperature
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = (families[:, None] == families[None]) & (sources[:, None] != sources[None])
    log_p = similarity.masked_fill(eye, -1e9).log_softmax(dim=1)
    has = positive.any(dim=1)
    if not has.any():
        return similarity.sum() * 0
    return (-(log_p * positive).sum(1) / positive.sum(1).clamp(min=1))[has].mean()


def train(method, target, seed, steps=None, batch=24, rate=2e-5):
    steps = steps or STEPS
    is_training, is_validation, _ = split_for(target)
    cells = {}
    for (d, f), group in info[is_training].groupby(["dataset", "family"]):
        cells[d, f] = group.index.to_numpy()
    keys = list(cells)
    model.load_state_dict(original)
    trained = list(model.audio_model.parameters()) + list(model.audio_projection.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    for p in trained:
        p.requires_grad_(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    bias = torch.zeros(len(TARGETS), len(FAMILIES), device=device, requires_grad=True)
    optimizer = torch.optim.AdamW([{"params": trained, "lr": rate}, {"params": [bias], "lr": 1e-2}], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[rate, 1e-2], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    scale = float(model.logit_scale_a.exp())
    group_weight = torch.ones(len(TARGETS), device=device) / len(sources_for(target))  # GroupDRO weights
    dro = method in ("L2", "L4")
    distill = method in ("L3", "L4", "L5")
    words_part = described_data(target) if method == "L5" else None
    best, history = (-1, None), []
    for step in range(1, steps + 1):
        model.train()
        picked = [keys[k] for k in rng.integers(0, len(keys), batch)]
        rows = np.array([rng.choice(cells[key]) for key in picked])
        x = augment(torch.tensor(windows[rows].astype(np.float32), device=device), rng)
        truth = torch.tensor([FAMILIES.index(f) for _, f in picked], device=device)
        source = torch.tensor([SOURCE_INDEX[d] for d, _ in picked], device=device)
        optimizer.zero_grad()
        z = sound_vectors(x)
        loss = 0
        if method in ("L1", "L2", "L3", "L4"):
            per_window = torch.nn.functional.cross_entropy(scale * z @ family_texts.T + bias[source], truth,
                                                           reduction="none")
            if dro:
                with torch.no_grad():
                    for g in source.unique():
                        group_weight[g] *= torch.exp(0.01 * per_window[source == g].mean())
                    group_weight /= group_weight.sum()
                present = source.unique()
                loss = loss + sum(group_weight[g] * per_window[source == g].mean() for g in present) / group_weight[present].sum()
            else:
                loss = loss + per_window.mean()
        if method == "L5":
            loss = loss + 0.5 * supcon(z, truth, source)
            if words_part is not None:
                sounds = rng.choice(words_part["has"], 16, replace=False)
                wrows = words_part["first"][sounds] + rng.integers(0, words_part["count"][sounds])
                xw = augment(torch.tensor(words_part["windows"][wrows].astype(np.float32), device=device), rng)
                logits = scale * sound_vectors(xw) @ words_part["texts"][sounds].T
                same = torch.arange(16, device=device)
                loss = loss + (torch.nn.functional.cross_entropy(logits, same)
                               + torch.nn.functional.cross_entropy(logits.T, same)) / 2
        if distill:
            with torch.no_grad():
                z_teacher = sound_vectors(x, get_teacher())
            loss = loss + (1 - (z * z_teacher).sum(1)).mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if step in CHECKS:
            model.eval()
            score = validation_score(is_validation)
            history.append({"method": method, "target": target, "seed": seed, "step": step, "validation": score,
                            "loss": loss.item()})
            print(method, target, seed, step, round(score, 3), flush=True)
            if score > best[0]:
                best = (score, {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("audio_")})
    model.load_state_dict(best[1], strict=False)
    model.eval()
    return history




def run_l6():
    # L6: test D unchanged (CLAP trained to match each Freesound sound with its own words, no family label).
    # D's training never sees a target other than Freesound, so it is trained once per seed; the checkpoint is chosen
    # per target on held-out surfaces of that target's training sources (Freesound excluded, as in
    # clap_descriptions.ipynb, because D trains on those sounds). Freesound as the target: D has no data left, the
    # row is L0 (written as such).
    folder = OUT / "L6"
    folder.mkdir(parents=True, exist_ok=True)
    words_part = described_data("not Freesound")
    not_freesound = domain != "Freesound"
    rng0 = np.random.default_rng(0)
    free_recs = rng0.choice(np.unique(recording[domain == "Freesound"]), 300, replace=False)
    reference_mask = not_freesound | np.isin(recording, free_recs)
    for seed in SEEDS:
        if all((folder / f"{t}_{seed}.csv").exists() for t in TARGETS_RUN):
            continue
        model.load_state_dict(original)
        trained = list(model.audio_model.parameters()) + list(model.audio_projection.parameters())
        for p in model.parameters():
            p.requires_grad_(False)
        for p in trained:
            p.requires_grad_(True)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.AdamW(trained, lr=1e-5, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-5, total_steps=STEPS, pct_start=0.1)
        scaler = torch.amp.GradScaler("cuda")
        scale = float(model.logit_scale_a.exp())
        stored = {}
        for step in range(1, STEPS + 1):
            model.train()
            sounds = rng.choice(words_part["has"], 16, replace=False)
            rows = words_part["first"][sounds] + rng.integers(0, words_part["count"][sounds])
            x = augment(torch.tensor(words_part["windows"][rows].astype(np.float32), device=device), rng)
            logits = scale * sound_vectors(x) @ words_part["texts"][sounds].T
            same = torch.arange(16, device=device)
            loss = (torch.nn.functional.cross_entropy(logits, same) + torch.nn.functional.cross_entropy(logits.T, same)) / 2
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            if step in CHECKS:
                model.eval()
                stored[step] = recording_vectors(reference_mask)
                print("L6", seed, step, flush=True)
        for target in TARGETS_RUN:
            done = folder / f"{target}_{seed}.csv"
            if done.exists():
                continue
            if target == "Freesound":
                pd.read_csv(OUT / "L0" / "Freesound_0.csv").assign(method="L6", seed=seed, note="L0: D not applicable").to_csv(done, index=False)
                continue
            is_training, is_validation, is_target = split_for(target)
            val_recs = np.unique(recording[is_validation & not_freesound])
            history = []
            for step, vecs in stored.items():
                part_all = vecs.loc[val_recs]
                scores = []
                for d in np.unique(domain_of(part_all.index)):
                    part = part_all[domain_of(part_all.index) == d]
                    a = read(part, part.to_numpy().mean(0))
                    scores.append(balanced_accuracy_score(a.family, a.answer))
                history.append({"method": "L6", "target": target, "seed": seed, "step": step, "validation": float(np.mean(scores))})
            best = max(history, key=lambda h: h["validation"])["step"]
            vecs = stored[best]
            target_vectors = vecs.loc[np.unique(recording[is_target])]
            trans = read(target_vectors, target_vectors.to_numpy().mean(0))
            train_recs = np.unique(recording[is_training & reference_mask])
            center, cos_center = inductive_reference(vecs.loc[train_recs])
            ind = read(target_vectors, center, cos_center)
            answers = trans.assign(answer_inductive=ind.answer.to_numpy())
            target_vectors.to_csv(folder / f"{target}_{seed}_vectors.csv.gz")
            pd.DataFrame(history).to_csv(folder / f"{target}_{seed}_history.csv", index=False)
            answers.assign(method="L6", target=target, seed=seed).to_csv(done, index=False)
            print("done L6", target, seed, round(balanced_accuracy_score(answers.family, answers.answer), 3),
                  round(balanced_accuracy_score(answers.family, answers.answer_inductive), 3), flush=True)


# ---------------------------------------------------------------- main
def run(method):
    global SPLIT_MIN
    if method == "L6":
        return run_l6()
    base = method
    if method.endswith("b"):  # B1 fix: same method, split that keeps the single-surface cells for training
        SPLIT_MIN, base = 2, method[:-1]
    folder = OUT / method
    folder.mkdir(parents=True, exist_ok=True)
    seeds = [0] if base == "L0" else SEEDS
    for seed in seeds:
        for target in TARGETS_RUN:
            done = folder / f"{target}_{seed}.csv"
            if done.exists():
                continue
            is_training, _, is_target = split_for(target)
            if base == "L0":
                model.load_state_dict(original)
                history = []
            else:
                history = train(base, target, seed)
            answers, vectors = evaluate(target, is_training, is_target)
            vectors.to_csv(folder / f"{target}_{seed}_vectors.csv.gz")
            pd.DataFrame(history).to_csv(folder / f"{target}_{seed}_history.csv", index=False)
            answers.assign(method=method, target=target, seed=seed).to_csv(done, index=False)
            print("done", method, target, seed,
                  round(balanced_accuracy_score(answers.family, answers.answer), 3),
                  round(balanced_accuracy_score(answers.family, answers.answer_inductive), 3), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
