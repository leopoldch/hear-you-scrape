"""Reader for Devillard et al. (bare finger, 10 people x 10 textures x 5 trials of 60 s), streamed from datah5.zip.

python physical_jepa/prep_devillard.py     (CPU; reads every h5 from the zip in memory, nothing is unzipped on disk)
Output: ~/hys-prep/devillard/windows.npz (resumable per trial through ~/hys-prep/devillard/trials/*.npz)

Per trial, 16 windows of 0.5 s evenly spaced over the trial (after the first and before the last second), for the 4
Kistler channels at 12.5 kHz (HAVdb importer: channels 0-1 audio, 2-3 vibration), resampled to 16 kHz, stored as
float16 after dividing each window by its RMS (the bench convention). With each window: the mean normal force
(|Fz| of the force-torque sensor) and the mean finger speed (position at ~31 Hz, finite differences) over the window:
the gesture variables u of the mission (§6.3). The texture names of the 2025 release are not known yet (6 of 10):
labels are the release's IDs (7t ... 120t); no family is guessed.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torchaudio

sys.path.insert(0, str(Path.home() / ".local/lib/python3.12/site-packages"))
import h5py  # noqa: E402

ZIP = Path.home() / "hear-you-scrape/data/devillard/datah5.zip"
OUT = Path.home() / "hys-prep/devillard"
WINDOWS, SECONDS, RATE, TARGET = 16, 0.5, 12500, 16000


def windows_of(kistler, t_kistler, ft, t_ft, pos, t_pos):
    t0, t1 = t_kistler[0] + 1.0, t_kistler[-1] - 1.0 - SECONDS
    starts = np.linspace(t0, t1, WINDOWS)
    speed = np.r_[0.0, np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1) / np.maximum(np.diff(t_pos), 1e-6)]
    signals, force, velocity = [], [], []
    for s in starts:
        i = np.searchsorted(t_kistler, s)
        chunk = kistler[i : i + int(SECONDS * RATE)].T  # (4, 6250)
        y = torchaudio.functional.resample(torch.tensor(chunk, dtype=torch.float32), RATE, TARGET).numpy()[:, : int(SECONDS * TARGET)]
        y = y - y.mean(1, keepdims=True)
        signals.append((y / (np.sqrt(np.square(y).mean(1, keepdims=True)) + 1e-12)).astype(np.float16))
        f = (t_ft >= s) & (t_ft < s + SECONDS)
        p = (t_pos >= s) & (t_pos < s + SECONDS)
        force.append(float(np.abs(ft[f, 2]).mean()) if f.any() else np.nan)
        velocity.append(float(speed[p].mean()) if p.any() else np.nan)
    return np.stack(signals), np.array(force), np.array(velocity), starts - t_kistler[0]


def main():
    (OUT / "trials").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(ZIP)
    names = sorted(i.filename for i in z.infolist() if i.filename.endswith(".h5"))
    for n, name in enumerate(names):
        stem = Path(name).stem
        done = OUT / "trials" / f"{stem}.npz"
        if done.exists():
            continue
        with h5py.File(io.BytesIO(z.read(name)), "r") as f:
            k, tk = f["kistler_data"][:], f["time_kistler"][:, 0]
            ft, tf = f["ft_sensor_data"][:], f["time_ft_sensor"][:, 0]
            pos, tp = f["pos_data"][:], f["time_pos"][:, 0]
        x, force, speed, start = windows_of(k, tk, ft, tf, pos, tp)
        parts = stem.split("_")  # subject_0_7t_cte_force_3
        np.savez(done, x=x, force=force, speed=speed, start=start, subject=f"{parts[0]}_{parts[1]}", texture=parts[2],
                 condition="_".join(parts[3:-1]), trial=int(parts[-1]))
        print(n, stem, x.shape, round(np.nanmean(force), 3), round(np.nanmean(speed), 4), flush=True)
    rows = [np.load(p) for p in sorted((OUT / "trials").glob("*.npz"))]
    np.savez(OUT / "windows.npz",
             audio=np.concatenate([r["x"][:, :2] for r in rows]), vibration=np.concatenate([r["x"][:, 2:] for r in rows]),
             force=np.concatenate([r["force"] for r in rows]), speed=np.concatenate([r["speed"] for r in rows]),
             start=np.concatenate([r["start"] for r in rows]),
             subject=np.concatenate([[str(r["subject"])] * WINDOWS for r in rows]),
             texture=np.concatenate([[str(r["texture"])] * WINDOWS for r in rows]),
             condition=np.concatenate([[str(r["condition"])] * WINDOWS for r in rows]),
             trial=np.concatenate([[int(r["trial"])] * WINDOWS for r in rows]))
    print("windows", sum(len(r["x"]) for r in rows))


if __name__ == "__main__":
    main()
