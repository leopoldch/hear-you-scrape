"""Shared data for the exploration jobs (~/hys-explore on the hub).

Reads the data of ~/hear-you-scrape (branch big-models) without writing anything there.
Freesound windows and CLAP window vectors are cached in ~/hys-explore/cache.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch import nn

REPO = Path.home() / "hear-you-scrape"
HERE = Path.home() / "hys-explore"
CACHE = HERE / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
import os

os.chdir(REPO)  # mixed_sources uses paths relative to the repo; we only read there
import mixed_sources as ms  # noqa: E402
from mixed_sources import FAMILIES, SOURCES  # noqa: E402,F401


def freesound_windows():
    path = CACHE / "freesound_windows.npz"
    sounds = pd.read_csv(REPO / "data/freesound/sounds_all.csv")
    if not path.exists():
        windows, owners = [], []
        for n, row in enumerate(sounds.itertuples()):
            pieces = ms.read_audio(REPO / row.file, most=8)
            windows.append(pieces.astype(np.float16))
            owners += [row.id] * len(pieces)
            if n % 500 == 0:
                print("freesound", n, len(sounds), flush=True)
        np.savez(path, windows=np.concatenate(windows), id=np.array(owners))
    saved = np.load(path)
    info = pd.DataFrame({"dataset": "Freesound", "recording": saved["id"].astype(str)})
    info["surface"] = info.recording
    labels = sounds.assign(recording=sounds.id.astype(str))[["recording", "family"]]
    return saved["windows"], info.merge(labels, on="recording", how="left")


def load_everything():
    # same as mixed_sources.load_everything, with our own Freesound cache
    ours = np.load(REPO / "cache/sound_windows.npz", allow_pickle=True)
    colleague = np.load(REPO / "cache/colleague_windows.npz", allow_pickle=True)
    parts = [
        (ours["windows"], pd.DataFrame({c: ours[c] for c in ["dataset", "recording", "surface", "family"]})),
        (colleague["windows"], pd.DataFrame({"dataset": "Colleague phone", "recording": colleague["recording"],
                                             "surface": colleague["recording"], "family": colleague["family"]})),
        freesound_windows(),
    ]
    teammates = ms.teammate_windows()
    if teammates is not None:
        parts.append(teammates)
    windows = np.concatenate([w.astype(np.float16) for w, _ in parts])
    info = pd.concat([i for _, i in parts], ignore_index=True).astype(str)
    info["recording"] = info.dataset + " | " + info.recording
    info["surface"] = info.dataset + " | " + info.surface
    return windows, info


def clap_window_vectors(windows, device="cuda", checkpoint=None, name="clap_window_vectors"):
    path = CACHE / f"{name}.npy"
    if path.exists():
        v = np.load(path)
        if len(v) == len(windows):
            return v
    from transformers import ClapModel, ClapProcessor

    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(device).eval()
    processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(saved, dict):  # shared_clap: the audio part of the full state dict
            missing, unexpected = clap.load_state_dict(saved, strict=False)
            assert not unexpected and all(not k.startswith("audio") for k in missing), (unexpected, missing[:5])
        else:  # all_public.pt: (audio_model, audio_projection)
            clap.audio_model.load_state_dict(saved[0])
            clap.audio_projection.load_state_dict(saved[1])
    out = []
    for i in range(0, len(windows), 128):
        batch = torch.tensor(windows[i : i + 128].astype(np.float32)) * 0.1
        batch = torchaudio.functional.resample(batch, 16000, 48000).numpy()
        inputs = processor(audio=list(batch), sampling_rate=48000, return_tensors="pt").to(device)
        with torch.no_grad():
            f = clap.get_audio_features(**inputs)
            f = f.pooler_output if hasattr(f, "pooler_output") else f
            out.append(nn.functional.normalize(f, dim=-1).cpu().numpy().astype(np.float16))
        if i % 12800 == 0:
            print("clap", i, len(windows), flush=True)
    v = np.concatenate(out)
    np.save(path, v)
    del clap
    torch.cuda.empty_cache()
    return v
