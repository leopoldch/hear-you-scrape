"""J15 extra training windows (plan addendum J15, commit 3d74b2b): TUM and Cluster surfaces absent from the bench.

python physical_jepa/prep_j15.py   ->  ~/hys-prep/j15_extra.npz (windows float16 (n, 8000), dataset, surface, recording)
Same preparation as the bench (data.ipynb): 0.5 s windows at 16 kHz (resample_poly 160 / rate//100), RMS normalized.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile

PREP = Path.home() / "hys-prep"
CLUSTER = Path("data/cluster/cluster_haptic_texture_dataset/sensor_data/audio")


def sound_windows(samples, rate):
    samples = signal.resample_poly(np.asarray(samples, dtype=float), 160, rate // 100)
    return samples[: len(samples) // 8000 * 8000].reshape(-1, 8000)


def main():
    bench = np.load("cache/sound_windows.npz", allow_pickle=True)
    b = pd.DataFrame({"dataset": bench["dataset"], "surface": bench["surface"]}).drop_duplicates()
    bench_tum = set(b[b.dataset == "TUM"].surface)
    bench_cluster = set(b[b.dataset == "Cluster"].surface.astype(str))
    windows, rows = [], []

    def add(dataset, surface, recording, pieces):
        level = np.sqrt((pieces**2).mean(axis=1, keepdims=True))
        pieces = (pieces / (level + 1e-12))[level[:, 0] > 0]
        windows.append(pieces.astype(np.float16))
        rows.extend([{"dataset": dataset, "surface": f"{dataset} | {surface}", "recording": f"{dataset} | extra {recording}"}] * len(pieces))

    for f in sorted(glob.glob(str(PREP / "tum/*.npz"))):
        t = np.load(f, allow_pickle=True)
        surface, instance = Path(f).stem.rsplit("_I", 1)
        if surface in bench_tum or "soundSteelTooltip" not in t.files or not t["soundSteelTooltip"].size:
            continue
        add("TUM", surface, f"{surface}_I{instance}", sound_windows(t["soundSteelTooltip"], 44100))
    rng = np.random.default_rng(0)
    for folder in sorted(CLUSTER.iterdir(), key=lambda p: int(p.name)):
        if folder.name in bench_cluster:
            continue
        files = sorted(folder.glob("*.wav"))
        for f in rng.choice(files, 12, replace=False):
            rate, samples = wavfile.read(f)
            add("Cluster", folder.name, f.stem, sound_windows(samples.reshape(len(samples), -1)[:, 0], rate))
    table = pd.DataFrame(rows)
    np.savez(PREP / "j15_extra.npz", windows=np.concatenate(windows), **{c: table[c].to_numpy() for c in table.columns})
    print(table.groupby("dataset").agg(windows=("recording", "size"), recordings=("recording", "nunique"), surfaces=("surface", "nunique")))


if __name__ == "__main__":
    main()
