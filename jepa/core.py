"""Minimal code behind the three positive results of the JEPA campaign (see README.md).

- SmallCNN: log-mel CNN encoder (16 kHz, 0.5 s windows -> 256-d)
- SIGReg (Epps-Pulley, sliced) and the two-view LeJEPA loss
- Devillard loading, the two samplers (same texture / other person; sequences of 8 windows) and one training loop
- evaluations: nearest centroid on new people, 3-candidate retrieval, paired bootstraps

Everything here is a trimmed copy of the experiment code kept on the `physical-lejepa` branch, with the same settings.
"""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ_LEN = 8


# ------------------------------------------------------------------ encoder
_MEL = {}


def log_mel(x):
    """(n, 8000) waveforms at 16 kHz -> (n, 1, 64, 51) log-mel."""
    if x.device not in _MEL:
        _MEL[x.device] = torchaudio.transforms.MelSpectrogram(16000, n_fft=1024, hop_length=160, n_mels=64).to(x.device)
    return torch.log(_MEL[x.device](x.float()) + 1e-6)[:, None]


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """About 390k parameters, trained from scratch."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128), _block(128, 256))

    def forward(self, x):
        return self.body(log_mel(x)).mean(dim=(2, 3))


def projector():
    return nn.Sequential(nn.Linear(256, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, 1024),
                         nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, 128))


# ------------------------------------------------------------------ SIGReg and the LeJEPA loss
class EppsPulley(nn.Module):
    def __init__(self, t_max=3.0, n_points=17):
        super().__init__()
        t = torch.linspace(0, t_max, n_points)
        dt = t_max / (n_points - 1)
        phi = (-0.5 * t**2).exp()
        w = torch.full((n_points,), 2 * dt)
        w[[0, -1]] = dt
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)

    def forward(self, x):
        xt = x.unsqueeze(-1) * self.t
        err = (xt.cos().mean(0) - self.phi).square() + xt.sin().mean(0).square()
        return (err @ self.weights) * x.size(0)


class SIGReg(nn.Module):
    """Sliced Epps-Pulley test against an isotropic Gaussian (LeJEPA)."""

    def __init__(self, num_slices=1024):
        super().__init__()
        self.num_slices = num_slices
        self.ep = EppsPulley()
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def forward(self, x):
        with torch.no_grad():
            g = torch.Generator(device=x.device).manual_seed(int(self.step.item()))
            a = torch.randn(x.size(-1), self.num_slices, device=x.device, generator=g)
            a = a / a.norm(dim=0)
            self.step.add_(1)
        return self.ep(x @ a).mean()


def lejepa_loss(za, zb, sigreg, lamb=0.02):
    """Pull both views to their centre + lamb * SIGReg on all projections."""
    c = (za + zb) / 2
    return ((za - c).square().mean(1) + (zb - c).square().mean(1)).mean() / 2 + lamb * sigreg(torch.cat([za, zb]))


# ------------------------------------------------------------------ Devillard
class Devillard:
    """10 people x 10 textures x 5 trials, 16 windows of 0.5 s per trial (mic channel 0).

    `path`: the prepared windows.npz (arrays audio, subject, texture, condition, trial, start),
    default: the DEVILLARD_NPZ environment variable.
    """

    def __init__(self, path=None, device=DEVICE):
        d = np.load(path or os.environ["DEVILLARD_NPZ"])
        self.audio = torch.tensor(d["audio"][:, 0], device=device)
        self.subject, self.texture = d["subject"].astype(str), d["texture"].astype(str)
        self.trial = np.array([f"{s}|{t}|{c}|{k}" for s, t, c, k in zip(self.subject, self.texture, d["condition"].astype(str), d["trial"])])
        self.people = sorted(set(self.subject))
        self.textures = sorted(set(self.texture), key=lambda s: int(s[:-1]))
        order = pd.DataFrame({"trial": self.trial, "start": d["start"], "row": np.arange(len(self.trial))}).sort_values(["trial", "start"])
        self.seq = {t: g.row.to_numpy() for t, g in order.groupby("trial")}  # windows of each trial, in time order

    def person_folds(self):
        rng = np.random.default_rng(0)
        p = np.array(self.people)
        rng.shuffle(p)
        return [list(p[2 * k : 2 * k + 2]) for k in range(5)]

    def rotations(self):
        """New people and new textures: 10 rotations, 2 held-out people x 3 held-out textures (each texture held out 3 times)."""
        rng = np.random.default_rng(0)
        while True:
            triples = np.concatenate([rng.permutation(10) for _ in range(3)]).reshape(10, 3)
            if all(len(set(t)) == 3 for t in triples):
                break
        folds = self.person_folds()
        return [(folds[r % 5], [self.textures[i] for i in triples[r]]) for r in range(10)]


def same_texture_other_person(D, allowed, rng):
    """Pairs of single windows: same texture, another person."""
    idx = np.flatnonzero(allowed)
    by = {}
    for i in idx:
        by.setdefault((D.texture[i], D.subject[i]), []).append(i)
    people = sorted({D.subject[i] for i in idx})

    def draw(n):
        a, b = np.empty((n, 1), int), np.empty((n, 1), int)
        for k in range(n):
            i = idx[rng.integers(len(idx))]
            others = [p for p in people if p != D.subject[i] and (D.texture[i], p) in by]
            pool = by[(D.texture[i], others[rng.integers(len(others))])]
            a[k, 0], b[k, 0] = i, pool[rng.integers(len(pool))]
        return a, b
    return draw


def sequences_same_texture_other_person(D, allowed, rng):
    """Pairs of 8 consecutive windows: same texture, another person (mean of 8 windows)."""
    trials = [t for t, rows in D.seq.items() if allowed[rows].all()]
    tex = {t: D.texture[D.seq[t][0]] for t in trials}
    subj = {t: D.subject[D.seq[t][0]] for t in trials}
    by = {}
    for t in trials:
        by.setdefault(tex[t], []).append(t)

    def seq(t):
        rows = D.seq[t]
        s = rng.integers(len(rows) - SEQ_LEN + 1)
        return rows[s : s + SEQ_LEN]

    def draw(n):
        a, b = [], []
        for _ in range(n):
            t = trials[rng.integers(len(trials))]
            pool = [u for u in by[tex[t]] if subj[u] != subj[t]]
            a.append(seq(t))
            b.append(seq(pool[rng.integers(len(pool))]))
        return np.stack(a), np.stack(b)
    return draw


def encode(net, audio, rows):
    """rows: (n, L) window indices -> (n, 256), the mean of the L window vectors."""
    n, L = rows.shape
    return net(audio[torch.as_tensor(rows.reshape(-1), device=audio.device)]).view(n, L, -1).mean(1)


def train(D, draw, seed, steps=3000, batch=128):
    """LeJEPA on pairs from `draw` (single windows: batch 128 pairs; mean of 8 windows: batch 32 sequence pairs). Returns the CNN."""
    torch.manual_seed(seed)
    net, proj, sigreg = SmallCNN().to(DEVICE), projector().to(DEVICE), SIGReg().to(DEVICE)
    params = list(net.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    for _ in range(steps):
        a, b = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            z = proj(encode(net, D.audio, np.concatenate([a, b]))).float()
            loss = lejepa_loss(z[:batch], z[batch:], sigreg)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def trial_vectors(net, D):
    """One vector per trial: the mean of its 16 window vectors (normalised)."""
    Z = torch.cat([net(D.audio[i : i + 1024]).float() for i in range(0, len(D.audio), 1024)]).cpu().numpy()
    m = pd.DataFrame(Z).groupby(D.trial).mean()
    meta = pd.DataFrame({"trial": D.trial, "subject": D.subject, "texture": D.texture}).drop_duplicates("trial").set_index("trial").loc[m.index]
    x = m.to_numpy()
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12), meta


# ------------------------------------------------------------------ evaluations
def nearest_centroid(x, meta, held, textures):
    """New people: texture of each held-out person's trial = nearest texture centroid of the training people."""
    tr = ~meta.subject.isin(held).to_numpy()
    c = np.stack([x[tr & (meta.texture == t).to_numpy()].mean(0) for t in textures])
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    return meta[~tr].assign(answer=np.array(textures)[(x[~tr] @ c.T).argmax(1)]).reset_index()


def retrieval3(x, meta, people, textures):
    """New people and new textures: a trial of one held-out person, 3 candidates (the held-out textures, same trial index)
    from the other held-out person."""
    meta = meta.assign(k=[int(t.split("|")[-1]) for t in meta.index])
    pos = {t: i for i, t in enumerate(meta.index)}
    rows = []
    for qa, qb in [(people[0], people[1]), (people[1], people[0])]:
        cand = meta[(meta.subject == qb) & meta.texture.isin(textures)]
        for trial, q in meta[(meta.subject == qa) & meta.texture.isin(textures)].iterrows():
            for k in sorted(cand.k.unique()):
                c = cand[cand.k == k]
                if len(c) == len(textures):
                    s = x[[pos[i] for i in c.index]] @ x[pos[trial]]
                    rows.append({"query person": qa, "texture": q.texture, "correct": float(c.texture.to_numpy()[s.argmax()] == q.texture)})
    return pd.DataFrame(rows)


def paired_bootstrap(cells, a, b, n=2000, seed=0):
    """Mean of a - b over cells, 95 % interval from resampling cells (rows)."""
    rng = np.random.default_rng(seed)
    d = (cells[a] - cells[b]).to_numpy()
    draws = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def surface_bootstrap(table, a, b, tasks, n=2000, seed=0):
    """Frozen retrieval: mean over datasets of top-1(a) - top-1(b), resampling query surfaces within each dataset.

    `table`: one row per (task, query surface) with columns n and the per-arm number of correct answers."""
    rng = np.random.default_rng(seed)
    per = [(g[a].to_numpy() - g[b].to_numpy(), g["n"].to_numpy()) for t, g in table.groupby("task") if t in tasks]
    obs = np.mean([s.sum() / c.sum() for s, c in per])
    draws = []
    for _ in range(n):
        v = []
        for s, c in per:
            i = rng.integers(0, len(s), len(s))
            v.append(s[i].sum() / c[i].sum())
        draws.append(np.mean(v))
    return obs, np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def results_dir():
    return Path(os.environ.get("JEPA_RESULTS", Path(__file__).resolve().parent / "results"))
