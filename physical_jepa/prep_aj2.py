"""AJ2 data (plan addendum AJ2, commit 9e66b88): raw Cluster audio, 118 textures x 160 acquisitions, 4 central windows each.

python physical_jepa/prep_aj2.py   ->  ~/hys-prep/aj2_cluster.npz
  windows float16 (n, 8000), texture, direction, velocity, force, repeat, acquisition (one row per window)
Same preparation as the bench: resample_poly 160 / rate//100 to 16 kHz, 0.5 s windows, RMS normalized.
"""
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

ROOT = Path("data/cluster/cluster_haptic_texture_dataset/sensor_data/audio")
OUT = Path.home() / "hys-prep/aj2_cluster.npz"


def central_windows(samples, rate, k=4):
    x = signal.resample_poly(np.asarray(samples, dtype=float), 160, rate // 100)
    w = x[: len(x) // 8000 * 8000].reshape(-1, 8000)
    if len(w) >= 6:
        w = w[2:6]
    else:
        s = max(0, (len(w) - k) // 2)
        w = w[s : s + k]
    level = np.sqrt((w**2).mean(1, keepdims=True))
    return (w / (level + 1e-12))[level[:, 0] > 0]


def main():
    windows, meta = [], []
    files = sorted(ROOT.glob("*/*.wav"))
    for n, f in enumerate(files):
        tex, d, v, force, rep = f.stem.split("_")
        rate, s = wavfile.read(f)
        w = central_windows(s.reshape(len(s), -1)[:, 0], rate)
        windows.append(w.astype(np.float16))
        meta += [(int(tex), int(d), int(v), int(force), int(rep), f.stem)] * len(w)
        if n % 2000 == 0:
            print(n, len(files), flush=True)
    m = np.array(meta, dtype=object)
    np.savez(OUT, windows=np.concatenate(windows), texture=m[:, 0].astype(int), direction=m[:, 1].astype(int),
             velocity=m[:, 2].astype(int), force=m[:, 3].astype(int), repeat=m[:, 4].astype(int), acquisition=m[:, 5].astype(str))
    print("windows", sum(len(w) for w in windows), "acquisitions", len(files), "textures", len({x[0] for x in meta}),
          "windows per acquisition", np.bincount([len(w) for w in windows]))


if __name__ == "__main__":
    main()
