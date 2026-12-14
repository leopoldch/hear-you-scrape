"""Piste 1 of PISTES_LEO_2026-12-14.md: the object's resonances hidden in the friction (Random Decrement).

python lodo/resonance.py validity      the test that decides if the piste goes on (SENS3 and TUM)
(from the repository root, CPU only)

Representation (fixed before any score, journal 14/12):
1. 16 kHz mono. Envelope = |x| smoothed by a 1 ms moving average. Micro-impacts = peaks of the envelope above
   median + 4 MAD, at least 5 ms apart.
2. Random Decrement: the 50 ms (800 samples) after each event, each segment divided by its own RMS, averaged.
   A recording (or the windows of a recording) with fewer than 100 events is excluded and counted.
3. ESPRIT with 12 poles on the averaged response (Hankel of 400 rows); keep poles inside the unit circle with
   50 Hz < f < 7.9 kHz; amplitudes by least squares on the Vandermonde matrix.
4. Fixed vector: 2D histogram log-frequency (16 bins, 50 Hz - 8 kHz) x log-damping (8 bins, sigma = -ln|z| fs,
   10 - 5000 1/s) weighted by the relative amplitudes (sum 1), plus the decay slope of 8 log bands (50 Hz - 8 kHz)
   of the averaged response (slope of log RMS over 2.5 ms frames). 136 numbers.
Validity test: SENS3 (friction = the cached sliding windows of each material; taps = Tapping_Hardness audio of the
two participants) and TUM (friction = soundSteelTooltip, taps = soundTapSteelTooltip, instances 1 and 2).
Same representation for friction and taps. One vector per surface and kind (mean over its recordings), each
feature z-scored over the surfaces of the dataset, cosine distance. For each surface: rank of its own tap among
the taps of all surfaces of the dataset (friction -> tap). Pass: top-1 >= 3 x chance (3/N) in BOTH datasets.
Control: mean cosine similarity of friction vectors between different surfaces vs between the two halves of the
same surface (if they are as similar, the setup is what we see). Reported, no mark.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

OUT = Path("results/lodo")
RATE, AFTER = 16000, 800


def envelope_peaks(x):
    env = np.convolve(np.abs(x), np.ones(16) / 16, mode="same")
    med = np.median(env)
    mad = np.median(np.abs(env - med)) + 1e-12
    above = env > med + 4 * mad
    # local maxima above the threshold, at least 5 ms (80 samples) apart, greedy by height
    cand = np.flatnonzero(above[1:-1] & (env[1:-1] >= env[:-2]) & (env[1:-1] > env[2:])) + 1
    cand = cand[np.argsort(-env[cand])]
    taken = np.zeros(len(x), dtype=bool)
    keep = []
    for c in cand:
        if not taken[max(0, c - 80) : c + 80].any():
            keep.append(c)
            taken[c] = True
    return np.sort(np.array(keep, dtype=int))


def random_decrement(signals):
    # signals: list of 1D arrays at 16 kHz (the windows or the recording); segments never cross two signals
    segs = []
    for x in signals:
        x = np.asarray(x, dtype=np.float64)
        for p in envelope_peaks(x):
            if p + AFTER <= len(x):
                s = x[p : p + AFTER]
                segs.append(s / (np.sqrt((s**2).mean()) + 1e-12))
    if len(segs) < 100:
        return None, len(segs)
    return np.mean(segs, axis=0), len(segs)


def esprit(y, poles=12, rows=400):
    n = len(y)
    H = np.lib.stride_tricks.sliding_window_view(y, n - rows + 1)[:rows]
    U = np.linalg.svd(H, full_matrices=False)[0][:, :poles]
    z = np.linalg.eigvals(np.linalg.pinv(U[:-1]) @ U[1:])
    V = np.vander(z, n, increasing=True).T
    amp = np.abs(np.linalg.lstsq(V, y.astype(complex), rcond=None)[0])
    f = np.angle(z) * RATE / (2 * np.pi)
    sigma = -np.log(np.abs(z) + 1e-12) * RATE
    ok = (np.abs(z) < 1) & (f > 50) & (f < 7900)
    return f[ok], sigma[ok], amp[ok]


F_EDGES = np.geomspace(50, 8000, 17)
S_EDGES = np.geomspace(10, 5000, 9)
B_EDGES = np.geomspace(50, 8000, 9)


def band_decay(y):
    Y = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(len(y), 1 / RATE)
    out = []
    for lo, hi in zip(B_EDGES[:-1], B_EDGES[1:]):
        part = np.fft.irfft(np.where((freqs >= lo) & (freqs < hi), Y, 0), len(y))
        frames = part[: len(part) // 40 * 40].reshape(-1, 40)
        level = np.log(np.sqrt((frames**2).mean(1)) + 1e-12)
        out.append(np.polyfit(np.arange(len(level)) * 40 / RATE, level, 1)[0])
    return np.array(out)


def representation(signals):
    y, count = random_decrement(signals)
    if y is None:
        return None, count
    f, sigma, amp = esprit(y)
    hist = np.histogram2d(np.clip(f, 50, 7999), np.clip(sigma, 10, 4999), bins=[F_EDGES, S_EDGES],
                          weights=amp / (amp.sum() + 1e-12))[0].ravel()
    return np.concatenate([hist, band_decay(y) / 1000]), count


def to16k(x, rate):
    x = np.asarray(x, dtype=np.float64).ravel()
    return resample_poly(x, 160, 441) if rate == 44100 else x


# ---------------------------------------------------------------- datasets
def tum():
    rows = []
    for path in sorted(glob.glob("/tmp/hys/prep/tum/*.npz")):
        d = np.load(path, allow_pickle=True)
        if "soundSteelTooltip" not in d.files or "soundTapSteelTooltip" not in d.files:
            continue
        rows.append({"surface": str(d["materialID"]) if "materialID" in d.files else Path(path).stem.rsplit("_I", 1)[0],
                     "instance": str(d["instance"]) if "instance" in d.files else Path(path).stem[-1],
                     "friction": [to16k(d["soundSteelTooltip"], 44100)],
                     "tap": [to16k(d["soundTapSteelTooltip"], 44100)]})
    return rows


def sens3():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mixed_sources import load_everything
    windows, info = load_everything()
    part = info[info.dataset == "SENS3"]
    rows = []
    for path in sorted(glob.glob("/tmp/hys/prep/sound/sens3_tap/*.npz")):
        material, participant = Path(path).stem.split("_", 1)
        d = np.load(path)
        tap = d["x"].astype(np.float64) * float(d["scale"])
        mine = part[part.surface.astype(str) == f"SENS3 | {material}"]  # cached names are "SENS3 | <n>"
        if len(mine) == 0:
            continue  # a material without a family (not in the bench)
        recs = np.unique(mine.recording)
        half = {0: recs[0::2], 1: recs[1::2]}[int(participant[-1]) % 2]  # two halves, so the control has pairs
        rows.append({"surface": material, "instance": participant, "tap": [tap],
                     "friction": [windows[i].astype(np.float64) for i in mine.index[np.isin(mine.recording, half)]]})
    return rows


def validity():
    lines = []
    for name, rows in [("TUM", tum()), ("SENS3", sens3())]:
        reps, excluded = [], {"friction": 0, "tap": 0}
        for r in rows:
            fr, nf = representation(r["friction"])
            tp, nt = representation(r["tap"])
            excluded["friction"] += fr is None
            excluded["tap"] += tp is None
            if fr is not None and tp is not None:
                reps.append({"surface": r["surface"], "instance": r["instance"], "friction": fr, "tap": tp})
        table = pd.DataFrame(reps)
        if len(table) == 0 or table.surface.nunique() < 2:
            line = {"dataset": name, "surfaces": 0, "chance": np.nan, "top1": np.nan, "top1 / chance": 0.0,
                    "excluded friction": excluded["friction"], "excluded tap": excluded["tap"],
                    "note": "every recording excluded (< 100 events): the test cannot be run"}
            lines.append(line)
            print(line, flush=True)
            continue
        surf = table.groupby("surface")
        F = np.stack(surf.friction.apply(lambda s: np.mean(np.stack(s.to_list()), 0)))
        T = np.stack(surf.tap.apply(lambda s: np.mean(np.stack(s.to_list()), 0)))

        def z(a):
            return (a - a.mean(0)) / (a.std(0) + 1e-9)
        Fz, Tz = z(F), z(T)
        Fz /= np.linalg.norm(Fz, axis=1, keepdims=True) + 1e-12
        Tz /= np.linalg.norm(Tz, axis=1, keepdims=True) + 1e-12
        sim = Fz @ Tz.T
        n = len(sim)
        rank = np.array([(sim[i] > sim[i, i]).sum() + 1 for i in range(n)])
        top1 = (rank == 1).mean()
        # control: friction of two instances of one surface vs friction of different surfaces
        both = table.groupby("surface").filter(lambda g: len(g) >= 2)
        fz = z(np.stack(table.friction.to_list()))
        fz /= np.linalg.norm(fz, axis=1, keepdims=True) + 1e-12
        S = fz @ fz.T
        same = (table.surface.to_numpy()[:, None] == table.surface.to_numpy()[None]) & ~np.eye(len(table), dtype=bool)
        other = table.surface.to_numpy()[:, None] != table.surface.to_numpy()[None]
        line = {"dataset": name, "surfaces": n, "chance": 1 / n, "top1": top1, "top1 / chance": top1 * n,
                "mean rank": rank.mean(), "mean rank chance": (n + 1) / 2,
                "excluded friction": excluded["friction"], "excluded tap": excluded["tap"],
                "control same-surface cos": S[same].mean() if same.any() else np.nan,
                "control other-surface cos": S[other].mean(), "pairs with 2 instances": len(both)}
        lines.append(line)
        print(line, flush=True)
    out = pd.DataFrame(lines)
    out["pass"] = out["top1 / chance"] >= 3
    out.to_csv(OUT / "P1_validity.csv", index=False)
    print(out.round(3).to_string(index=False))
    print("VALID" if out["pass"].all() else "NOT VALID: the piste stops (both datasets must pass)")


if __name__ == "__main__":
    {"validity": validity}[sys.argv[1]]()
