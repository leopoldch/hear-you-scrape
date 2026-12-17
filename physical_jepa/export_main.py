"""Export the compact result tables used by the notebooks on main (folder jepa/results/). No training, no new scores.

TWINS20=1 python physical_jepa/export_main.py <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

R = Path("results/physical_jepa")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

# J6-Dev: every held-out trial answer of the 4 arms (5 person folds x 3 seeds)
t = pd.concat(pd.read_csv(p) for a in ["Dev-J0m", "Dev-J5", "Dev-C1", "Dev-SUP"] for p in sorted((R / "devillard/runs").glob(f"{a}_*.csv")))
t[["method", "seed", "fold", "subject", "texture", "answer"]].to_csv(out / "j6dev_answers.csv", index=False)
pd.read_csv(R / "devillard/J6dev_measures.csv").to_csv(out / "j6dev_measures.csv", index=False)

# J12 protocol: top-1 per cell (rotation x query person x texture), mean over trials and seeds
files = [p for a in ["J12-RAND", "J12-J0", "J12-J6", "J12-SUP", "J12-J6-512"] for p in (R / "j12/runs").glob(f"{a}_*.csv")]
files += list((R / "j16/runs").glob("J16-mean_rot*.csv"))
j = pd.concat(pd.read_csv(p) for p in files)
j.groupby(["method", "rotation", "query person", "texture"]).correct.mean().rename("top1").reset_index().to_csv(out / "j12_cells.csv", index=False)

# RX, RX-Hard, RX-Family: per (test, task, query surface) the number of episodes and of right answers (mean of seeds)
import rx2  # noqa: E402

ARMS = [("RAND", 3), ("DEVJ6", 3), ("J16M", 3), ("DEVSUP", 3), ("CLAP", 1)]
tables = []
for test, ep in [("RX", pd.read_csv(R / "rx/episodes.csv")), ("RX-Hard", pd.read_csv(R / "rx/episodes_hard.csv")),
                 ("RX-Family", pd.read_csv(R / "rx/episodes_family.csv"))]:
    if "right" not in ep:
        ep["right"] = ep["query surface"]
    tab = ep.groupby(["task", "query surface"]).size().rename("n").to_frame()
    for arm, n in ARMS:
        c = np.mean([rx2.answer(np.load(rx2.MODELS / f"{arm}_{s}_recordings.npz", allow_pickle=True)["z"].astype(np.float32), ep) for s in range(n)], 0)
        tab[arm] = pd.Series(c).groupby([ep.task, ep["query surface"]]).sum()
    tables.append(tab.reset_index().assign(test=test))
pd.concat(tables)[["test", "task", "query surface", "n"] + [a for a, _ in ARMS]].to_csv(out / "rx_surfaces.csv", index=False)

# LODO (frozen encoders, strict transductive): balanced accuracy per target, mean of seeds
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

rows = []
for arm in ["TR-RAND", "TR-DEVJ6", "TR-J16M", "TR-CLAP"]:
    for p in (R / "lodo" / arm).glob("*_[0-9].csv"):
        f = pd.read_csv(p)
        rows.append({"encoder": arm, "target": f.target[0], "seed": f.seed[0], "bacc": balanced_accuracy_score(f.family, f.answer4)})
pd.DataFrame(rows).groupby(["encoder", "target"]).bacc.mean().reset_index().to_csv(out / "lodo_frozen_per_target.csv", index=False)
print(sorted(p.name for p in out.iterdir()))
