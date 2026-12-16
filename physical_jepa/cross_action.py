"""J10-TUM of physical_jepa/plan.md (addendum 16/12 01:45, commit 6f792b2): sliding sound <-> tapping sound (TUM).

python physical_jepa/cross_action.py smoke    windows + 20 steps of every arm
python physical_jepa/cross_action.py j10      5 surface folds x 3 seeds x 3 arms (resumable), then the summary
Output: results/physical_jepa/tum_cross_action/{runs/*.csv, J10_summary.csv}
"""
import glob
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lodo"))
import lejepa_cnn as CNN  # noqa: E402
import lejepa_heads as H  # noqa: E402

device = H.device
OUT = Path("results/physical_jepa/tum_cross_action")
ARMS = ["CA-tap", "CA-slide", "CA-random"]
W = 8000


def windows():
    slide, tap, rec_s, rec_t, meta = [], [], [], [], []
    for f in sorted(glob.glob(str(Path.home() / "hys-prep/tum/*.npz"))):
        t = np.load(f, allow_pickle=True)
        if not ("sound" in t.files and "soundTapSteelTooltip" in t.files and t["sound"].size and t["soundTapSteelTooltip"].size):
            continue
        name = Path(f).stem
        s = torchaudio.functional.resample(torch.tensor(t["sound"], dtype=torch.float32), 44100, 16000).numpy()
        for start in (0, 4000, 8000):
            if start + W <= len(s):
                slide.append(s[start : start + W])
                rec_s.append(name)
        p = torchaudio.functional.resample(torch.tensor(t["soundTapSteelTooltip"], dtype=torch.float32), 44100, 16000).numpy()
        chunks = p[: len(p) // W * W].reshape(-1, W)
        for c in chunks[np.argsort(-np.square(chunks).mean(1))[:4]]:
            tap.append(c)
            rec_t.append(name)
        meta.append({"recording": name, "surface": name.rsplit("_I", 1)[0], "cls": str(t["class"])})
    norm = lambda x: np.stack(x) / (np.sqrt(np.square(np.stack(x)).mean(1, keepdims=True)) + 1e-12)  # noqa: E731
    return norm(slide), np.array(rec_s), norm(tap), np.array(rec_t), pd.DataFrame(meta).set_index("recording")


SLIDE, REC_S, TAP, REC_T, META = windows()
SLIDE_T = torch.tensor(SLIDE, dtype=torch.float16, device=device)
TAP_T = torch.tensor(TAP, dtype=torch.float16, device=device)
SURF_S = META.loc[REC_S].surface.to_numpy()
SURF_T = META.loc[REC_T].surface.to_numpy()
CLASSES = sorted(META.cls.unique(), key=int)


def folds():
    rng = np.random.default_rng(0)
    s = np.array(sorted(META.surface.unique()))
    rng.shuffle(s)
    return [list(s[k::5]) for k in range(5)]


class Residual(nn.Module):
    def __init__(self, d=128, hidden=512):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, z):
        return z + self.l2(nn.functional.gelu(self.l1(z)))


def sampler(arm, held, rng):
    ok_s = np.flatnonzero(~np.isin(SURF_S, held))
    ok_t = np.flatnonzero(~np.isin(SURF_T, held))
    tap_of = pd.Series(ok_t).groupby(REC_T[ok_t]).apply(np.array).to_dict()
    slide_of_surface = pd.Series(ok_s).groupby(SURF_S[ok_s]).apply(np.array).to_dict()

    def draw(n):
        a = ok_s[rng.integers(len(ok_s), size=n)]
        b = np.empty(n, int)
        for k, i in enumerate(a):
            if arm == "CA-tap":
                pool = tap_of[REC_S[i]]
            elif arm == "CA-random":
                pool = ok_t
            else:  # CA-slide: a slide window of the other instance of the same surface (itself if no other instance)
                same = slide_of_surface[SURF_S[i]]
                other = same[REC_S[same] != REC_S[i]]
                pool = other if len(other) else same
            b[k] = pool[rng.integers(len(pool))]
        return a, b
    return draw


def train(arm, held, seed, steps=3000, batch=128):
    torch.manual_seed(seed)
    draw = sampler(arm, held, np.random.default_rng(seed + 100))
    es, ps = CNN.SmallCNN().to(device), CNN.projector().to(device)
    two = arm != "CA-slide"
    et, pt = (CNN.SmallCNN().to(device), CNN.projector().to(device)) if two else (es, ps)
    st, ts = Residual().to(device), Residual().to(device)
    sigreg = H.SlicedEppsPulley().to(device)
    mods = (es, ps, et, pt, st, ts) if two else (es, ps)
    params = list({id(p): p for m in mods for p in m.parameters()}.values())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    warm = int(0.05 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    for _ in range(steps):
        a, b = draw(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            za = ps(es(SLIDE_T[a])).float()
            if two:
                zb = pt(et(TAP_T[b])).float()
                loss = ((st(za) - zb).square().mean(1) + (ts(zb) - za).square().mean(1)).mean() / 2 + 0.02 * sigreg(za) + 0.02 * sigreg(zb)
            else:  # J5 loss: centre of the two views
                zb = ps(es(SLIDE_T[b])).float()
                c = (za + zb) / 2
                loss = ((za - c).square().mean(1) + (zb - c).square().mean(1)).mean() / 2 + 0.02 * sigreg(torch.cat([za, zb]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    es.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Z = np.concatenate([es(SLIDE_T[i : i + 1024]).float().cpu().numpy() for i in range(0, len(SLIDE_T), 1024)])
    assert np.isfinite(Z).all()
    return Z


def evaluate(Z, held):
    m = pd.DataFrame(Z).groupby(REC_S).mean()
    meta = META.loc[m.index]
    x = m.to_numpy() / (np.linalg.norm(m.to_numpy(), axis=1, keepdims=True) + 1e-12)
    train_rows = ~meta.surface.isin(held).to_numpy()
    present = [c for c in CLASSES if (train_rows & (meta.cls == c).to_numpy()).any()]
    cent = np.stack([x[train_rows & (meta.cls == c).to_numpy()].mean(0) for c in present])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    return meta[~train_rows].assign(answer=np.array(present)[(x[~train_rows] @ cent.T).argmax(1)]).reset_index()


def j10():
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    for seed in [0, 1, 2]:
        for f, held in enumerate(folds()):
            for arm in ARMS:
                out = OUT / "runs" / f"{arm}_{seed}_{f}.csv"
                if out.exists():
                    continue
                evaluate(train(arm, held, seed), held).assign(method=arm, seed=seed, fold=f).to_csv(out, index=False)
                print("done", arm, seed, f, flush=True)
    summary()


def summary():
    t = pd.concat(pd.read_csv(p, dtype={"cls": str, "answer": str}) for p in sorted((OUT / "runs").glob("*.csv")))
    t["correct"] = t.cls == t.answer
    cells = t.groupby(["method", "cls", "surface"]).correct.mean().unstack(0).reset_index()
    bacc = lambda c, col: c.groupby("cls")[col].mean().mean()  # noqa: E731
    rng = np.random.default_rng(0)
    rows = []
    for arm, ctrl in [("CA-tap", "CA-random"), ("CA-tap", "CA-slide"), ("CA-slide", "CA-random")]:
        boot = [bacc(p, arm) - bacc(p, ctrl) for p in (cells.iloc[rng.integers(0, len(cells), len(cells))] for _ in range(2000))]
        rows.append({"arm": arm, "control": ctrl, "bacc arm": bacc(cells, arm), "bacc control": bacc(cells, ctrl),
                     "diff": bacc(cells, arm) - bacc(cells, ctrl), "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5)})
    s = pd.DataFrame(rows)
    s["beats"] = s.low > 0
    s.to_csv(OUT / "J10_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    print("criterion (tap beats random AND slide):", bool(s.iloc[:2].beats.all()))


def smoke():
    print("slide windows", SLIDE.shape, "tap windows", TAP.shape, "recordings", len(META), "surfaces", META.surface.nunique(),
          "classes", META.cls.value_counts().to_dict())
    held = folds()[0]
    for arm in ARMS:
        Z = train(arm, held, 0, steps=20)
        print("smoke", arm, Z.shape, len(evaluate(Z, held)), flush=True)


if __name__ == "__main__":
    {"smoke": smoke, "j10": j10, "summary": summary}[sys.argv[1]]()
