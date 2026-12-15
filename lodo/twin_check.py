"""Point 3 of Léo's review (plan, 15/12 10:45): is LMT69 "G4Beech" physically the same surface as LMT108 "G4Beech_0"?

python lodo/twin_check.py
Friction acceleration of both devices (LMT69: Testing/AccelScansComponents, 10 people; LMT108: AccelScansComponents/
Movement, 20 passes), the 3 axes combined by DFT321, 10 kHz -> 16 kHz, windows of 1 s each divided by its RMS,
frozen BEATs (a reference encoder, not the model), one mean vector per surface, standardized inside each device over
its bench surfaces. Percentile of the twin among the 20 candidates of the other device (19 exact twins + Beech), both
directions, averaged. Pre-registered rule: Beech is included if its percentile is >= 0.80.
The 19 exact twins are scored the same way, as a check that the measure works.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen  # noqa: E402  (frozen BEATs, as in L7)

PREP = Path.home() / "hys-prep"


def dft321(x):
    X = np.fft.rfft(x.astype(np.float64), axis=0)
    magnitude = np.sqrt(np.square(np.abs(X)).sum(1))
    phase = np.angle(X.sum(1))
    return np.fft.irfft(magnitude * np.exp(1j * phase), n=len(x))


def windows_of(signal):
    y = torchaudio.functional.resample(torch.tensor(signal, dtype=torch.float32), 10000, 16000).numpy()
    w = y[: len(y) // 16000 * 16000].reshape(-1, 16000)
    return w / (np.sqrt(np.square(w).mean(1, keepdims=True)) + 1e-12)


def main():
    run, step = frozen.encoder("beats")
    info = frozen.lodo.info
    names = {d: sorted({s.split(" | ")[1] for s in info[info.dataset == d].surface}) for d in ["LMT69", "LMT108"]}
    vectors = {}
    for device, pattern, load in [
            ("LMT69", "lmt69/slide__{}_*.npy", lambda f: np.load(f)),
            ("LMT108", "lmt108/accel__*__{}__*.npz", lambda f: np.load(f)["x"].astype(np.float64) * float(np.load(f)["scale"]))]:
        for name in names[device]:
            files = sorted(glob.glob(str(PREP / pattern.format(name))))
            w = np.concatenate([windows_of(dft321(load(f))) for f in files]) if files else np.zeros((0, 16000))
            if len(w) == 0:
                print("no accel", device, name, flush=True)
                continue
            with torch.no_grad():
                v = np.concatenate([run(torch.tensor(w[i : i + step], dtype=torch.float32, device=frozen.device)).cpu().numpy()
                                    for i in range(0, len(w), step)])
            vectors[(device, name)] = v.mean(0)
        print(device, "done", flush=True)
    table = {}
    for device in ["LMT69", "LMT108"]:
        m = pd.DataFrame({n: v for (d, n), v in vectors.items() if d == device}).T
        table[device] = (m - m.mean()) / (m.std() + 1e-9)
    exact = sorted(set(names["LMT69"]) & set(names["LMT108"]))
    pairs = [(t, t) for t in exact] + [("G4Beech", "G4Beech_0")]
    L = table["LMT69"].loc[[a for a, _ in pairs]].to_numpy()
    Rr = table["LMT108"].loc[[b for _, b in pairs]].to_numpy()
    L /= np.linalg.norm(L, axis=1, keepdims=True)
    Rr /= np.linalg.norm(Rr, axis=1, keepdims=True)
    s = L @ Rr.T
    rows = []
    for i, (a, b) in enumerate(pairs):
        others = [j for j in range(len(pairs)) if j != i]
        rows.append({"LMT69": a, "LMT108": b, "percentile": ((s[i, others] < s[i, i]).mean() + (s[others, i] < s[i, i]).mean()) / 2})
    out = pd.DataFrame(rows)
    out.to_csv("results/lodo/twin_check_accel.csv", index=False)
    print(out.round(3).to_string(index=False))
    beech = out.iloc[-1].percentile
    print("19 exact twins mean", round(out.iloc[:-1].percentile.mean(), 3), "| Beech", round(beech, 3),
          "->", "INCLUDED (>= 0.80)" if beech >= 0.80 else "EXCLUDED (< 0.80)")


if __name__ == "__main__":
    main()
