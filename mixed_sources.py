"""Data shared by the notebooks that train one model on every source and test it on our phones.

Training sources: the six public datasets with sound and every Freesound scrape we can label.
Test: our phone recordings (pilot, colleague, teammates). 0.5 s windows at 16 kHz, same loudness.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.metrics import balanced_accuracy_score

FAMILIES = ["wood", "metal", "textile", "polymer"]
SOURCES = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Freesound"]


def ffmpeg():
    # the system ffmpeg, or the one of the imageio-ffmpeg package where there is none (JupyterHub)
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def read_audio(path, most=None):
    # mono 16 kHz, 0.5 s windows, same loudness; silent windows removed; at most the `most` loudest
    command = [ffmpeg(), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"]
    samples = np.frombuffer(subprocess.run(command, capture_output=True, check=True).stdout, dtype=np.float32)
    pieces = samples[: len(samples) // 8000 * 8000].reshape(-1, 8000).astype(np.float64)
    level = np.sqrt((pieces**2).mean(axis=1))
    if len(pieces) == 0 or level.max() == 0:
        return np.zeros((0, 8000))
    if most:
        keep = np.sort(np.argsort(level)[::-1][:most])
    else:
        keep = np.arange(len(pieces))
    keep = keep[level[keep] > 0.05 * level.max()]
    return pieces[keep] / level[keep, None]


def freesound_windows():
    # every Freesound scrape of freesound/download_all.py, at most its 8 loudest windows
    sounds = pd.read_csv("data/freesound/sounds_all.csv")
    if not Path("cache/freesound_all_windows.npz").exists():
        windows, owners = [], []
        for row in sounds.itertuples():
            pieces = read_audio(row.file, most=8)
            windows.append(pieces.astype(np.float16))
            owners += [row.id] * len(pieces)
        np.savez("cache/freesound_all_windows.npz", windows=np.concatenate(windows), id=np.array(owners))
    saved = np.load("cache/freesound_all_windows.npz")
    info = pd.DataFrame({"dataset": "Freesound", "recording": saved["id"].astype(str)})
    info["surface"] = info.recording
    labels = sounds.assign(recording=sounds.id.astype(str))[["recording", "family"]]
    return saved["windows"], info.merge(labels, on="recording", how="left")


def teammate_windows():
    # data/own_recordings/teammates/labels.csv: one row per file (file, family, person, object)
    labels_file = Path("data/own_recordings/teammates/labels.csv")
    if not labels_file.exists():
        return None
    table = pd.read_csv(labels_file)
    windows, rows = [], []
    for row in table.itertuples():
        pieces = read_audio(labels_file.parent / row.file)
        windows.append(pieces.astype(np.float16))
        rows += [{"dataset": f"Phone {row.person}", "recording": row.file, "surface": row.object,
                  "family": row.family}] * len(pieces)
    return np.concatenate(windows), pd.DataFrame(rows)


def load_everything():
    ours = np.load("cache/sound_windows.npz", allow_pickle=True)
    colleague = np.load("cache/colleague_windows.npz", allow_pickle=True)
    parts = [
        (ours["windows"], pd.DataFrame({c: ours[c] for c in ["dataset", "recording", "surface", "family"]})),
        (colleague["windows"], pd.DataFrame({"dataset": "Colleague phone", "recording": colleague["recording"],
                                             "surface": colleague["recording"], "family": colleague["family"]})),
        freesound_windows(),
    ]
    teammates = teammate_windows()
    if teammates is not None:
        parts.append(teammates)
    windows = np.concatenate([w.astype(np.float16) for w, _ in parts])
    info = pd.concat([i for _, i in parts], ignore_index=True).astype(str)
    info["recording"] = info.dataset + " | " + info.recording
    info["surface"] = info.dataset + " | " + info.surface
    return windows, info


def split(info, seed=0, share=0.15):
    # training / validation (15 % of the surfaces of each source x family) / test (the phones)
    rng = np.random.default_rng(seed)
    surfaces = info[info.dataset.isin(SOURCES)].drop_duplicates("surface")
    held_out = set()
    for _, group in surfaces.groupby(["dataset", "family"]):
        held_out |= set(rng.choice(group.surface, max(1, round(share * len(group))), replace=False))
    is_validation = info.surface.isin(held_out).to_numpy()
    is_training = info.dataset.isin(SOURCES).to_numpy() & ~is_validation
    is_phone = info.dataset.str.contains("Phone|phone").to_numpy()
    return is_training, is_validation, is_phone


def cells_of(info, is_training):
    # the training windows of every source x family pair, to draw the same number from each
    cells = {}
    for (dataset, family), group in info[is_training].groupby(["dataset", "family"]):
        cells[dataset, family] = group.index.to_numpy()
    return cells


def augment(x, rng):
    # random band (like another microphone), noise 10-40 dB below the signal, random gain
    out = []
    for window in x:
        if rng.random() < 0.5:
            window = torchaudio.functional.highpass_biquad(window, 16000, float(rng.uniform(50, 800)))
        if rng.random() < 0.5:
            window = torchaudio.functional.lowpass_biquad(window, 16000, float(rng.uniform(2000, 7900)))
        if rng.random() < 0.5:
            snr = rng.uniform(10, 40)
            window = window + torch.randn_like(window) * window.std() * 10 ** (-snr / 20)
        window = window / (window.std() + 1e-8)
        out.append(window * float(rng.uniform(0.5, 2.0)))
    return torch.stack(out)


def interval(answers, draws=2000):
    # 95 % interval of the balanced accuracy, drawing the recordings again
    rng = np.random.default_rng(0)
    values = []
    for _ in range(draws):
        part = answers.iloc[rng.integers(0, len(answers), len(answers))]
        values.append(balanced_accuracy_score(part.family, part.answer))
    return np.percentile(values, [2.5, 97.5])
