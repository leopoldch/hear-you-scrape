"""T1-T4 of the journal (14/12): tricks with no training, on the cached recording vectors of the LODO bench.

python lodo/tricks.py          (from the repository root, after L0 and L5)
T1: target centring + removal of the target's top-k principal components.
T2: text-anchored Gaussian EM (simple TransCLIP / StatA-like version).
T3: LEACE "source" eraser fitted on the 9 training sources (L0 vectors only).
T4: T1 then T2.
Settings are chosen, for each target, on the other datasets only (each read as a target, L0 vectors).
D1: principal angles between the family LDA subspaces of the datasets (diagnostic, no mark).
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from transformers import ClapModel, ClapProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summary as S  # noqa: E402

FAMILIES = ["wood", "metal", "textile", "polymer"]
R = Path("results/lodo")
TARGETS = S.TARGETS
PARTNER = {"LMT108": "LMT69", "LMT69": "LMT108"}

# ---------------------------------------------------------------- text vectors (same as lodo.py)
model = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
templates = ["the sound of scraping {}", "a stick scratching a {} surface", "rubbing a finger on {}",
             "friction noise of sliding on {}", "scratching {}"]
words = {"wood": ["wood", "a wooden board", "timber"], "metal": ["metal", "steel", "aluminium"],
         "textile": ["fabric", "cloth", "textile"], "polymer": ["plastic", "rubber", "vinyl"]}


def text_vectors_of(sentences):
    inputs = processor(text=sentences, return_tensors="pt", padding=True, truncation=True, max_length=77)
    with torch.no_grad():
        out = model.get_text_features(**inputs)
    out = getattr(out, "pooler_output", out)
    return torch.nn.functional.normalize(out, dim=-1)


TXT = np.stack([torch.nn.functional.normalize(
    text_vectors_of([t.format(w) for t in templates for w in words[f]]).mean(0), dim=0).numpy()
    for f in FAMILIES]).astype(np.float64)


# ---------------------------------------------------------------- data
def load(method, target, seed):
    v = pd.read_csv(R / method / f"{target}_{seed}_vectors.csv.gz", index_col=0)
    a = pd.read_csv(R / method / f"{target}_{seed}.csv").set_index("recording").loc[v.index]
    return v.to_numpy(np.float64), a


L0 = {t: load("L0", t, 0) for t in TARGETS}
# check that our reading reproduces L0 exactly
for t in TARGETS:
    v, a = L0[t]


def present(a):
    fams = [f for f in FAMILIES if f in set(a.family)]
    return fams, [FAMILIES.index(f) for f in fams]


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def centred_cos(x, idx):
    c = unit(x) @ TXT[idx].T
    return c - c.mean(0)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def em(x, c, tau, lam, iters=20):
    z = unit(x)
    logp_text = np.log(softmax(c / tau) + 1e-12)
    q = softmax(c / tau)
    for _ in range(iters):
        mu = (q.T @ z) / (q.sum(0)[:, None] + 1e-9)
        d = ((z[:, None, :] - mu[None]) ** 2).sum(-1)
        var = (q * d).sum() / (q.sum() * z.shape[1]) + 1e-9
        q = softmax(lam * logp_text - d / (2 * var))
    return q


def scores(v, idx, cfg, eraser=None):
    x = v if eraser is None else eraser(v)
    x = x - x.mean(0)
    k = cfg.get("k", 0)
    if k:
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        p = vt[:k]
        x = x - x @ p.T @ p
    c = centred_cos(x, idx)
    if "tau" in cfg:
        c = em(x, c, cfg["tau"], cfg["lam"])
    return c


def bacc(a, c, fams):
    return balanced_accuracy_score(a.family, np.array(fams)[c.argmax(1)])


GRIDS = {
    "T1": [{"k": k} for k in (0, 1, 2, 4, 8, 16)],
    "T2": [{"tau": t, "lam": l} for t in (0.01, 0.03, 0.1) for l in (0.5, 1, 2)],
    "T4": [{"k": k, "tau": t, "lam": l} for k in (0, 1, 2, 4, 8, 16) for t in (0.01, 0.03, 0.1) for l in (0.5, 1, 2)],
}


def sources_for(target):
    return [d for d in TARGETS if d != target and d != PARTNER.get(target)]


# ---------------------------------------------------------------- LEACE eraser (T3)
def leace_for(target):
    src = sources_for(target)
    X = np.concatenate([L0[s][0] for s in src])
    g = np.concatenate([[s] * len(L0[s][0]) for s in src])
    mu = X.mean(0)
    C = np.cov((X - mu).T)
    C += 1e-3 * np.trace(C) / len(C) * np.eye(len(C))
    w, U = np.linalg.eigh(C)
    W, Winv = U @ np.diag(w ** -0.5) @ U.T, U @ np.diag(w ** 0.5) @ U.T
    Z = (X - mu) @ W
    M = np.stack([Z[g == s].mean(0) for s in src])
    M -= M.mean(0)
    Q, _ = np.linalg.qr(M.T)
    P = Q @ Q.T
    return lambda v: mu + ((v - mu) @ W @ (np.eye(len(P)) - P)) @ Winv


# ---------------------------------------------------------------- run
inner = {}  # (method, dataset, config index) -> balanced accuracy on L0 vectors
for m in ("T1", "T2", "T4"):
    for d in TARGETS:
        v, a = L0[d]
        fams, idx = present(a)
        for i, cfg in enumerate(GRIDS[m]):
            inner[m, d, i] = bacc(a, scores(v, idx, cfg), fams)

# sanity: T1 with k = 0 is exactly the L0 reading
for d in TARGETS:
    ref = balanced_accuracy_score(L0[d][1].family, L0[d][1].answer)
    assert abs(inner["T1", d, 0] - ref) < 1e-9, (d, inner["T1", d, 0], ref)

chosen = {}
for m in ("T1", "T2", "T4"):
    for t in TARGETS:
        best = max(range(len(GRIDS[m])), key=lambda i: np.mean([inner[m, s, i] for s in sources_for(t)]))
        chosen[m, t] = GRIDS[m][best]


def write(name, base, seeds, make_cfg, eraser_for=None):
    folder = R / name
    folder.mkdir(parents=True, exist_ok=True)
    for t in TARGETS:
        for seed in seeds:
            v, a = load(base, t, seed)
            fams, idx = present(a)
            c = scores(v, idx, make_cfg(t), None if eraser_for is None else eraser_for(t))
            out = a.reset_index().assign(answer=np.array(fams)[c.argmax(1)], method=name)
            out.to_csv(folder / f"{t}_{seed}.csv", index=False)


for m in ("T1", "T2", "T4"):
    write(f"{m}_L0", "L0", [0], lambda t, m=m: chosen[m, t])
    write(f"{m}_L5", "L5", [0, 1, 2], lambda t, m=m: chosen[m, t])
write("T3_L0", "L0", [0], lambda t: {}, leace_for)


def table(name, base):
    tab, ref = S.answers(name), S.answers(base)
    per, per_b = S.score(tab, "answer"), S.score(ref, "answer")
    mm, mb = S.metrics(per), S.metrics(per_b)
    iv = S.paired_draws(tab, ref, "answer")
    improved = sum(per[t] > per_b[t] for t in TARGETS)
    gain = mm["Macro"] - mb["Macro"]
    return {"method": name, "base": base, **{t: per[t] for t in TARGETS}, **mm, "Macro gain": gain,
            "gain low": iv["Macro"][0], "gain high": iv["Macro"][1], "targets improved": improved,
            "passed": mm["Public-6"] >= 0.50 and mm["Hard"] >= 0.40 and mm["Worst"] >= 0.35 and gain >= 0.05
            and iv["Macro"][0] > 0 and improved >= 7,
            "useful": gain >= 0.03 and iv["Macro"][0] > 0}


rows = [table(f"{m}_L0", "L0") for m in ("T1", "T2", "T3", "T4")]
rows += [table(f"{m}_L5", "L5") for m in ("T1", "T2", "T4")]
out = pd.DataFrame(rows)
out.to_csv(R / "summary_tricks.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).T.to_string())
print("chosen settings:", {f"{m}|{t}": c for (m, t), c in chosen.items()})

# ---------------------------------------------------------------- D1: shared family subspace?
allv = np.concatenate([L0[t][0] - L0[t][0].mean(0) for t in TARGETS])
_, _, vt = np.linalg.svd(allv, full_matrices=False)
P32 = vt[:32].T
subspaces = {}
for t in TARGETS:
    v, a = L0[t]
    fams, _ = present(a)
    if len(fams) < 2:
        continue
    x = (v - v.mean(0)) @ P32
    y = a.family.to_numpy()
    means = np.stack([x[y == f].mean(0) for f in fams])
    Sw = sum(np.cov((x[y == f] - means[i]).T) * (sum(y == f) - 1) for i, f in enumerate(fams)) / len(x)
    Sw += 1e-2 * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    Sb = np.cov((means - means.mean(0)).T)
    w, U = np.linalg.eig(np.linalg.solve(Sw, Sb))
    Q, _ = np.linalg.qr(np.real(U[:, np.argsort(-np.real(w))[: len(fams) - 1]]))
    subspaces[t] = Q
rng = np.random.default_rng(0)
rand = np.mean([np.linalg.svd(np.linalg.qr(rng.normal(size=(32, 3)))[0].T @ np.linalg.qr(rng.normal(size=(32, 3)))[0],
                              compute_uv=False)[0] for _ in range(2000)])
ang = pd.DataFrame({a: {b: np.linalg.svd(subspaces[a].T @ subspaces[b], compute_uv=False)[0] for b in subspaces}
                    for a in subspaces})
ang.to_csv(R / "D1_family_subspaces.csv")
print("D1: cos of the first principal angle between family LDA subspaces (1 = shared, random 3-d in 32-d:",
      round(rand, 3), ")")
print(ang.round(2).to_string())
