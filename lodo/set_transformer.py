"""Piste 6 of PISTES_LEO_2026-12-14.md: a Set Transformer trained by episodes (reasoning by comparison).

python lodo/set_transformer.py          (from the repository root; CPU is enough)
Settings fixed before any score (journal 14/12 15:55): L0 recording vectors (original CLAP, cached) of one dataset +
4 family text tokens; shared linear 512 -> 64; 2 pre-norm self-attention blocks (64, 4 heads, dropout 0.1); score of
family f for recording i = <out_i, out_text_f>. Episodes: one source dataset at random, 16-64 of its training
recordings drawn balanced by family; cross-entropy; 2000 episodes, AdamW lr 1e-3, wd 0.01; 3 seeds. Checkpoint every
250 episodes, chosen on the held-out surfaces of the sources (registered 15 % split, sets of 64). Target: random sets
of 64 (5 permutations, seed 0), scores averaged. Transductive by nature; families present + 4 outputs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mixed_sources import load_everything  # noqa: E402

R = Path("results/lodo")
FAMILIES = ["wood", "metal", "textile", "polymer"]
TARGETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Freesound", "Phone pilot",
           "Colleague phone", "Phone F"]
PARTNER = {"LMT108": "LMT69", "LMT69": "LMT108"}
TEMPLATES = ["the sound of scraping {}", "a stick scratching a {} surface", "rubbing a finger on {}",
             "friction noise of sliding on {}", "scratching {}"]  # same as lodo.py
WORDS = {"wood": ["wood", "a wooden board", "timber"], "metal": ["metal", "steel", "aluminium"],
         "textile": ["fabric", "cloth", "textile"], "polymer": ["plastic", "rubber", "vinyl"]}
torch.set_num_threads(2)


def text_matrix():
    from transformers import ClapModel, ClapProcessor
    model = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
    processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    out = []
    for f in FAMILIES:
        inputs = processor(text=[t.format(w) for t in TEMPLATES for w in WORDS[f]], return_tensors="pt",
                           padding=True, truncation=True, max_length=77)
        with torch.no_grad():
            v = model.get_text_features(**inputs)
        v = torch.nn.functional.normalize(getattr(v, "pooler_output", v), dim=-1).mean(0)
        out.append(torch.nn.functional.normalize(v, dim=0))
    return torch.stack(out).float()


windows, info = load_everything()
del windows


class read4:  # the few helpers of lodo.py needed here (registered split, SPLIT_MIN = 1)
    domain = info.dataset.to_numpy()
    recording = info.recording.to_numpy()

    @staticmethod
    def sources_for(target):
        return [d for d in TARGETS if d != target and d != PARTNER.get(target)]

    @staticmethod
    def training_mask(target, share=0.15):
        rng = np.random.default_rng(0)
        used = np.isin(read4.domain, read4.sources_for(target))
        surfaces = info[used].drop_duplicates("surface")
        held_out = set()
        for _, group in surfaces.groupby(["dataset", "family"]):
            held_out |= set(rng.choice(group.surface, max(1, round(share * len(group))), replace=False))
        return used & ~info.surface.isin(held_out).to_numpy()


labels_of = info.drop_duplicates("recording").set_index("recording")
TXT = text_matrix()

vectors = pd.concat([pd.read_csv(R / "L0" / f"{t}_0_vectors.csv.gz", index_col=0) for t in TARGETS])
vectors = vectors[~vectors.index.duplicated()]
vectors = vectors.div(np.linalg.norm(vectors.to_numpy(), axis=1), axis=0)
dataset_of = labels_of.loc[vectors.index].dataset.to_numpy()
family_of = labels_of.loc[vectors.index].family.map({f: i for i, f in enumerate(FAMILIES)}).to_numpy()
X = torch.tensor(vectors.to_numpy(), dtype=torch.float32)
index_of = {r: i for i, r in enumerate(vectors.index)}


class Block(torch.nn.Module):
    def __init__(self, d=64, heads=4, p=0.1):
        super().__init__()
        self.n1, self.n2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        self.att = torch.nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ff = torch.nn.Sequential(torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(4 * d, d))
        self.drop = torch.nn.Dropout(p)

    def forward(self, x):
        h = self.n1(x)
        x = x + self.drop(self.att(h, h, h, need_weights=False)[0])
        return x + self.drop(self.ff(self.n2(x)))


class SetModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(512, 64)
        self.blocks = torch.nn.Sequential(Block(), Block())

    def forward(self, x):  # x: (n, 512) one set -> (n, 4) scores
        tokens = self.proj(torch.cat([x, TXT]))[None]
        out = self.blocks(tokens)[0]
        return out[: len(x)] @ out[len(x) :].T


def balanced_draw(rows, rng, n):
    fams = family_of[rows]
    present = np.unique(fams)
    per = int(np.ceil(n / len(present)))
    pick = np.concatenate([rng.choice(rows[fams == f], min(per, (fams == f).sum()), replace=False) for f in present])
    return rng.permutation(pick)[:n]


def set_scores(net, rows, rng, size=64, permutations=5):
    net.eval()
    total = np.zeros((len(rows), 4))
    with torch.no_grad():
        for _ in range(permutations):
            order = rng.permutation(len(rows))
            for k in range(0, len(rows), size):
                chunk = order[k : k + size]
                total[chunk] += net(X[rows[chunk]]).numpy()
    return total / permutations


def train(target, seed):
    is_training, is_validation = read4.training_mask(target), None
    used = np.isin(read4.domain, read4.sources_for(target))
    is_validation = used & ~is_training
    train_recs = set(read4.recording[is_training])
    val_recs = set(read4.recording[is_validation])
    rows_train = {d: np.array([index_of[r] for r in vectors.index[dataset_of == d] if r in train_recs], dtype=int)
                  for d in read4.sources_for(target)}
    rows_val = {d: np.array([index_of[r] for r in vectors.index[dataset_of == d] if r in val_recs], dtype=int)
                for d in read4.sources_for(target)}
    rows_train = {d: r for d, r in rows_train.items() if len(np.unique(family_of[r])) > 1}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SetModel()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    best, best_state, history = -1, None, []
    names = list(rows_train)
    for episode in range(1, 2001):
        net.train()
        d = names[rng.integers(len(names))]
        rows = balanced_draw(rows_train[d], rng, int(rng.integers(16, 65)))
        loss = torch.nn.functional.cross_entropy(net(X[rows]), torch.tensor(family_of[rows]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if episode % 250 == 0:
            scores = []
            for dv, rv in rows_val.items():
                if len(rv) == 0 or len(np.unique(family_of[rv])) < 2:
                    continue
                s = set_scores(net, rv, np.random.default_rng(0), permutations=1)
                present = np.unique(family_of[rv])
                pred = present[s[:, present].argmax(1)]
                scores.append(balanced_accuracy_score(family_of[rv], pred))
            v = float(np.mean(scores))
            history.append({"target": target, "seed": seed, "episode": episode, "validation": v, "loss": loss.item()})
            if v > best:
                best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, history


if __name__ == "__main__":
    folder = R / "P6_set_transformer"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in [0, 1, 2]:
        for target in TARGETS:
            done = folder / f"{target}_{seed}.csv"
            if done.exists():
                continue
            net, history = train(target, seed)
            rows = np.array([index_of[r] for r in vectors.index[dataset_of == target]])
            s = set_scores(net, rows, np.random.default_rng(0))
            part = labels_of.loc[vectors.index[rows]].rename_axis("recording").reset_index()
            present = [FAMILIES.index(f) for f in FAMILIES if f in set(part.family)]
            answer = np.array(FAMILIES)[np.array(present)[s[:, present].argmax(1)]]
            answer4 = np.array(FAMILIES)[s.argmax(1)]
            # no inductive reading for a set model: the column repeats the transductive one, so summary.py runs
            part.assign(answer=answer, answer_inductive=answer, answer4=answer4, method="P6_set_transformer",
                        target=target, seed=seed).to_csv(done, index=False)
            pd.DataFrame(history).to_csv(folder / f"{target}_{seed}_history.csv", index=False)
            print("done P6", target, seed, round(balanced_accuracy_score(part.family, answer), 3),
                  round(balanced_accuracy_score(part.family, answer4), 3), flush=True)
