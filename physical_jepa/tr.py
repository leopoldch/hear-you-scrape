"""TR of physical_jepa/plan.md (addendum 16/12, commit 1dd1634): cross-device transfer of frozen encoders.

TWINS20=1 python physical_jepa/tr.py run        Devillard encoders (3 seeds x Dev-SUP, Dev-J5) + random E1, saved weights,
                                                strict LODO probe (train.probe) on the bench for TR-RAND, TR-DEVSUP, TR-DEVJ6, TR-CLAP
Then: python physical_jepa/summary.py J15 TR-RAND TR-DEVSUP TR-DEVJ6 TR-CLAP
Output: results/physical_jepa/lodo/TR-*/<target>_<seed>.csv, ~/hys-models/tr/*.pt
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402  (bench windows, probe)
import devillard as D  # noqa: E402

CNN, H, device = T.CNN, T.H, T.device
MODELS = Path.home() / "hys-models/tr"


def bench_vectors(net):
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Z = np.concatenate([net(CNN.WINDOWS[i : i + 1024]).float().cpu().numpy() for i in range(0, len(CNN.WINDOWS), 1024)])
    assert np.isfinite(Z).all()
    return Z


def probe_all(arm, Z, seed):
    folder = T.OUT / "lodo" / arm
    folder.mkdir(parents=True, exist_ok=True)
    means = H.recording_means(Z)
    for target in T.TARGETS:
        out = folder / f"{target}_{seed}.csv"
        if not out.exists():
            T.probe(means, target).assign(method=arm, target=target, seed=seed).to_csv(out, index=False)
    print("done", arm, seed, flush=True)


def run():
    MODELS.mkdir(parents=True, exist_ok=True)
    everyone = np.ones(len(D.subject), bool)
    for seed in [0, 1, 2]:
        for arm, dev_arm in [("TR-DEVSUP", "Dev-SUP"), ("TR-DEVJ6", "Dev-J5"), ("TR-RAND", None)]:
            if (T.OUT / "lodo" / arm / f"Phone F_{seed}.csv").exists():
                continue
            if dev_arm is None:
                torch.manual_seed(seed)
                net = CNN.SmallCNN().to(device)
            else:
                _, net = D.train(dev_arm, everyone, seed, return_net=True)
            torch.save(net.state_dict(), MODELS / f"{arm}_{seed}.pt")
            probe_all(arm, bench_vectors(net), seed)
    clap = H.X  # frozen CLAP vectors of the bench windows (512 d); deterministic probe, one seed copied to 3
    for seed in [0, 1, 2]:
        probe_all("TR-CLAP", clap, seed)


if __name__ == "__main__":
    run()
