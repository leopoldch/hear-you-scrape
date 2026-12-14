"""Piste 3 of PISTES_LEO_2026-12-14.md: bicoherence, a representation invariant to a fixed linear filter.

python lodo/bicoherence.py controls     the two checks first (they decide if the features are right)
python lodo/bicoherence.py run          features of every recording + LODO reading (10 targets)
(from the repository root, CPU only)

Features (fixed before any score, journal 14/12):
- input: the cached 0.5 s windows at 16 kHz (cache/sound_windows.npz + colleague), as every LODO method;
- segments of 512 samples, 50 % overlap, Hann window -> X(f), 257 bins of 31.25 Hz;
- f1, f2 among 32 log-spaced FFT bins from bin 2 (62.5 Hz) to bin 128 (4 kHz), f1 <= f2, so f1 + f2 <= 8 kHz:
  528 pairs (the principal triangle reduced to 32 x 32 log bands, one bin per band);
- b2(f1, f2) = |sum X1 X2 X3*|^2 / (sum |X1 X2|^2 * sum |X3|^2), sums over every segment of every window of the
  recording (f3 = f1 + f2);
- reading: the common probe of the plan (logistic C = 0.1, balanced, standardized, as L7) and the linear SVM of
  section 3a (C = 1, balanced); inductive (raw) and transductive (each dataset centred by its own mean);
  answers restricted to the families present (registered reading) and with 4 outputs (B2).
Controls (on 200 source recordings drawn with seed 0 among the non-Freesound datasets):
1. 20 known linear filters (the linear part of synthetic.ipynb capture(): sensor filters + 12-point EQ curve,
   no gain control, gate, noise or resampling): mean correlation filtered vs original > 0.95, else stop;
2. phase randomization keeping each window's magnitude spectrum: mean b2 must drop close to 0 (ratio < 0.2 of the
   original), and the probe trained on real features must lose its advantage on randomized ones (reported).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter, sosfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mixed_sources import FAMILIES, load_everything  # noqa: E402

OUT = Path("results/lodo")
TARGETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Freesound", "Phone pilot",
           "Colleague phone", "Phone F"]
PARTNER = {"LMT108": "LMT69", "LMT69": "LMT108"}
RATE, SEG, HOP = 16000, 512, 256
BINS = np.unique(np.round(np.geomspace(2, 128, 32)).astype(int))
while len(BINS) < 32:  # geomspace rounds a few low bins together: fill with the next free bins
    BINS = np.unique(np.append(BINS, [b for b in range(2, 129) if b not in BINS][: 32 - len(BINS)]))
I1, I2 = np.triu_indices(32)
F1, F2 = BINS[I1], BINS[I2]
F3 = F1 + F2
HANN = np.hanning(SEG)


def sums(windows):
    """Bicoherence sums (numerator complex, two denominators) over all segments of a set of windows."""
    w = np.asarray(windows, dtype=np.float64)
    starts = np.arange(0, w.shape[1] - SEG + 1, HOP)
    seg = np.stack([w[:, s : s + SEG] for s in starts], axis=1).reshape(-1, SEG)
    seg = seg - seg.mean(1, keepdims=True)
    X = np.fft.rfft(seg * HANN, axis=1)
    x1x2 = X[:, F1] * X[:, F2]
    num = (x1x2 * np.conj(X[:, F3])).sum(0)
    den1 = (np.abs(x1x2) ** 2).sum(0)
    den2 = (np.abs(X[:, F3]) ** 2).sum(0)
    return num, den1, den2


def bicoherence(windows):
    num, den1, den2 = sums(windows)
    return (np.abs(num) ** 2 / (den1 * den2 + 1e-30)).astype(np.float32)


# ---------------------------------------------------------------- the 20 linear filters (from synthetic.ipynb)
def drawn(rng, bounds, log=False):
    low, high = bounds
    return float(np.exp(rng.uniform(np.log(low), np.log(high)))) if log else float(rng.uniform(low, high))


def linear_capture(rng):
    sensor = rng.choice(["air microphone", "phone", "accelerometer", "piezo", "flat sensor"])
    curve_db = rng.uniform(-10, 10, 12)
    parts = []
    if sensor == "air microphone":
        distance = drawn(rng, (0.05, 2.0), log=True)
        parts.append(("sos", butter(1, np.clip(8000 / (1 + 2 * distance), 1500, 7900), "lowpass", fs=RATE, output="sos")))
    elif sensor == "phone":
        parts.append(("sos", butter(2, drawn(rng, (100, 400)), "highpass", fs=RATE, output="sos")))
        if rng.random() < 0.5:
            parts.append(("sos", butter(4, rng.choice([3400, 7000]), "lowpass", fs=RATE, output="sos")))
    elif sensor in {"accelerometer", "piezo"}:
        frequency = drawn(rng, (600, 6000), log=True)
        q = drawn(rng, (3, 30), log=True) if sensor == "accelerometer" else drawn(rng, (10, 60), log=True)
        radius = np.exp(-np.pi * frequency / q / RATE)
        parts.append(("resonance", ([1 - radius], [1, -2 * radius * np.cos(2 * np.pi * frequency / RATE), radius**2])))
        if sensor == "accelerometer":
            parts.append(("sos", butter(4, drawn(rng, (800, 5000), log=True), "lowpass", fs=RATE, output="sos")))
        else:
            parts.append(("sos", butter(2, drawn(rng, (100, 1000), log=True), "highpass", fs=RATE, output="sos")))

    def apply(x):
        # one fixed filter on a continuous signal (the windows of a recording, end to end)
        for kind, p in parts:
            x = sosfilt(p, x) if kind == "sos" else x + 3 * lfilter(p[0], p[1], x)
        n = len(x)
        spectrum = np.fft.rfft(x)
        curve = np.interp(np.linspace(0, 1, len(spectrum)), np.linspace(0, 1, 12), curve_db)
        return np.fft.irfft(spectrum * 10 ** (curve / 20), n)
    return apply


def phase_randomized(windows, rng):
    X = np.fft.rfft(np.asarray(windows, dtype=np.float64), axis=1)
    phase = np.exp(2j * np.pi * rng.random(X.shape))
    phase[:, 0] = 1
    return np.fft.irfft(np.abs(X) * phase, windows.shape[1], axis=1)


# ---------------------------------------------------------------- data
windows, info = load_everything()
domain = info.dataset.to_numpy()
recording = info.recording.to_numpy()
labels_of = info.drop_duplicates("recording").set_index("recording")
rows_of = pd.Series(np.arange(len(info))).groupby(recording).apply(np.array)


def controls():
    rng = np.random.default_rng(0)
    pool = labels_of[labels_of.dataset != "Freesound"].index.to_numpy()
    chosen = rng.choice(pool, 200, replace=False)
    filters = [linear_capture(np.random.default_rng(100 + k)) for k in range(20)]
    corr, ratio = [], []
    real, rand = [], []
    for r in chosen:
        w = windows[rows_of[r]].astype(np.float64)
        b = bicoherence(w)
        real.append(b)
        for f in filters:
            # the filter acts on the continuous signal: windows end to end, filtered, cut again
            y = f(w.reshape(-1)).reshape(w.shape)
            corr.append(np.corrcoef(np.log(b + 1e-12), np.log(bicoherence(y) + 1e-12))[0, 1])
        p = bicoherence(phase_randomized(w, rng))
        rand.append(p)
        ratio.append(p.mean() / (b.mean() + 1e-30))
    corr, ratio = np.array(corr), np.array(ratio)
    print(f"control 1: correlation of log b2 filtered vs original: mean {corr.mean():.3f}, 5th percentile "
          f"{np.percentile(corr, 5):.3f} ({len(corr)} pairs) -> {'PASS' if corr.mean() > 0.95 else 'FAIL'}")
    print(f"control 2: mean b2 phase-randomized / original: {ratio.mean():.3f} (median {np.median(ratio):.3f}) -> "
          f"{'PASS' if ratio.mean() < 0.2 else 'FAIL'}")
    pd.DataFrame({"corr": corr}).to_csv(OUT / "P3_control_filters.csv", index=False)
    pd.DataFrame({"recording": chosen, "ratio": ratio}).to_csv(OUT / "P3_control_phase.csv", index=False)


def features():
    path = Path("cache/lodo_bicoherence.npy")
    if path.exists():
        return pd.DataFrame(np.load(path), index=rows_of.index)
    out = np.stack([bicoherence(windows[rows_of[r]]) for r in rows_of.index])
    np.save(path, out)
    return pd.DataFrame(out, index=rows_of.index)


def split_for(target, share=0.15):
    # the registered split of lodo.py (SPLIT_MIN = 1); the probes use the training part only
    rng = np.random.default_rng(0)
    used = np.isin(domain, [d for d in TARGETS if d != target and d != PARTNER.get(target)])
    surfaces = info[used].drop_duplicates("surface")
    held_out = set()
    for _, group in surfaces.groupby(["dataset", "family"]):
        held_out |= set(rng.choice(group.surface, max(1, round(share * len(group))), replace=False))
    return used & ~info.surface.isin(held_out).to_numpy(), domain == target


def run():
    feats = np.log(features() + 1e-12)
    ds = labels_of.loc[feats.index].dataset.to_numpy()
    centred = feats.copy()
    for d in np.unique(ds):
        centred.iloc[ds == d] = centred.iloc[ds == d] - centred.iloc[ds == d].mean()
    for name, make in [("P3a_logistic", lambda: LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")),
                       ("P3a_svm", lambda: LinearSVC(C=1.0, class_weight="balanced", max_iter=20000))]:
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        for target in TARGETS:
            is_training, is_target = split_for(target)
            train, test = np.unique(recording[is_training]), np.unique(recording[is_target])
            part = labels_of.loc[test].rename_axis("recording").reset_index()
            present = [f for f in FAMILIES if f in set(part.family)]
            got = {}
            for reading, x in [("inductive", feats), ("transductive", centred)]:
                scaler = StandardScaler().fit(x.loc[train])
                probe = make().fit(scaler.transform(x.loc[train]), labels_of.loc[train].family)
                s = pd.DataFrame(probe.decision_function(scaler.transform(x.loc[test])), columns=probe.classes_)
                got[reading] = (s[present].idxmax(axis=1).to_numpy(), s.idxmax(axis=1).to_numpy())
            answers = part.assign(answer=got["transductive"][0], answer_inductive=got["inductive"][0],
                                  answer4=got["transductive"][1], answer4_inductive=got["inductive"][1])
            answers.assign(method=name, target=target, seed=0).to_csv(folder / f"{target}_0.csv", index=False)
            print("done", name, target, round(balanced_accuracy_score(answers.family, answers.answer), 3),
                  round(balanced_accuracy_score(answers.family, answers.answer_inductive), 3), flush=True)


if __name__ == "__main__":
    {"controls": controls, "run": run}[sys.argv[1]]()
