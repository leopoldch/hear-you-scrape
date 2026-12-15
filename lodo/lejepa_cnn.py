"""Point 4 of Léo's review (plan, 15/12 10:45): a small CNN learned from scratch on log-mel windows, same LeJEPA loss.
A head on frozen CLAP cannot recover what CLAP already discarded; this is the test of the hypothesis.

python lodo/lejepa_cnn.py align    J0 / J0-matched / J5 alignment on held-out twins + sensor information
python lodo/lejepa_cnn.py lodo     LODO reading with the common probe -> results/lodo/{J0,J0m,J5}_cnn
Settings: log-mel 64 (n_fft 1024, hop 160) of the 16 kHz bench windows, 4 conv blocks 3x3 (32, 64, 128, 256, BN, ReLU,
max-pool 2), global mean -> 256 (evaluated), projector 256 -> 1024 -> 1024 -> 128 (trained through, not evaluated),
LeJEPA loss lambda 0.02, AdamW lr 1e-3 wd 0.05, 3000 steps, batches of 128 pairs, 3 seeds.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lejepa_heads as H  # noqa: E402

WINDOWS = torch.tensor(np.asarray(H.lodo.windows, dtype=np.float16), device=H.device)  # (39650, 8000)
assert len(WINDOWS) == len(H.info)
MEL = torchaudio.transforms.MelSpectrogram(16000, n_fft=1024, hop_length=160, n_mels=64).to(H.device)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))

    def forward(self, x):  # x: (n, 8000) waveforms
        spec = torch.log(MEL(x.float()) + 1e-6)[:, None]  # (n, 1, 64, 51)
        return self.body(spec).mean(dim=(2, 3))  # (n, 256)


def projector():
    return nn.Sequential(nn.Linear(256, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, 1024),
                         nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, 128))


def train_cnn(draw, seed, steps=3000, batch=128):
    torch.manual_seed(seed)
    net, proj, sigreg = SmallCNN().to(H.device), projector().to(H.device), H.SlicedEppsPulley().to(H.device)
    opt = torch.optim.AdamW(list(net.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=0.05)
    net.train(), proj.train()
    for _ in range(steps):
        a, b = draw(batch)
        z = proj(net(torch.cat([WINDOWS[a], WINDOWS[b]]))).view(2, batch, -1)
        loss = H.lejepa_loss(z, 2, sigreg)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(WINDOWS[i : i + 1024]).cpu().numpy() for i in range(0, len(WINDOWS), 1024)])


if __name__ == "__main__":
    if sys.argv[1] == "smoke":  # shapes and speed only, not a result
        import time
        t = time.time()
        Z = train_cnn(H.pairs_j0(np.ones(len(H.info), bool), np.random.default_rng(0)), 0, steps=20)
        print("cnn", Z.shape, bool(np.isfinite(Z).all()), sum(p.numel() for p in SmallCNN().parameters()), round(time.time() - t, 1), "s")
    elif sys.argv[1] == "align":
        H.align(trainer=train_cnn, prefix="cnn", frozen=None)
    else:
        H.lodo_reading(trainer=train_cnn, prefix="cnn")
