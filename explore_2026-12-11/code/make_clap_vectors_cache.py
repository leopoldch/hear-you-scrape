"""Rebuild the missing cache/clap_vectors.npy of the repo exactly as new_setup.ipynb does (it was not in the bundle)."""
import os
from pathlib import Path
import numpy as np, torch, torchaudio
from transformers import ClapModel, ClapProcessor
os.chdir(Path.home() / "hear-you-scrape")
device = "cuda"
model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(device).eval()
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
windows = np.load("cache/sound_windows.npz", allow_pickle=True)["windows"]
vectors = []
for start in range(0, len(windows), 32):
    batch = torch.tensor(windows[start : start + 32].astype(np.float32)) * 0.1
    batch = torchaudio.functional.resample(batch, 16000, 48000).numpy()
    inputs = processor(audio=list(batch), sampling_rate=48000, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.get_audio_features(**inputs).pooler_output
    vectors.append(torch.nn.functional.normalize(out, dim=-1).cpu().numpy())
vectors = np.concatenate(vectors)
np.save("cache/clap_vectors.npy.tmp.npy", vectors)
os.replace("cache/clap_vectors.npy.tmp.npy", "cache/clap_vectors.npy")
print("saved", vectors.shape, vectors.dtype)
