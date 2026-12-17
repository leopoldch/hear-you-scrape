"""TR16 window-count analysis at a constant population (plan, commit a3e2f0c): recordings with >= 8 windows only,
nested K in {1, 2, 4, 8}, saved embeddings of TR-J16M, TR-DEVJ6, TR-RAND (no training).

TWINS20=1 python physical_jepa/tr16_k.py
Output: results/physical_jepa/lodo/<arm>-P8K<k>/<target>_<seed>.csv, results/physical_jepa/tr16_P8_population.csv
Then: python physical_jepa/summary.py <the 12 arms>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402
import tr16  # noqa: E402

KS = [1, 2, 4, 8]
ARMS = ["TR-J16M", "TR-DEVJ6", "TR-RAND"]


def main():
    rng = np.random.default_rng(0)
    rows = pd.Series(np.arange(len(T.recording))).groupby(T.recording).apply(np.array).to_dict()
    order = {r: rng.permutation(v) for r, v in sorted(rows.items()) if len(v) >= 8}  # population: >= 8 windows
    labels = T.lodo.labels_of
    pop = []
    targets = []
    for t in T.TARGETS:
        recs = np.unique(T.recording[T.dataset == t])
        kept = [r for r in recs if r in order]
        fams = labels.loc[kept].family.nunique() if kept else 0
        pop.append({"target": t, "recordings": len(recs), "kept (>= 8 windows)": len(kept), "families kept": fams})
        if fams >= 2:
            targets.append(t)
    pd.DataFrame(pop).to_csv(T.OUT / "tr16_P8_population.csv", index=False)
    print(pd.DataFrame(pop).to_string(index=False), "\ncounted targets:", targets, flush=True)
    for arm in ARMS:
        for seed in [0, 1, 2]:
            Z = np.load(tr16.MODELS / f"{arm}_{seed}_bench.npy").astype(np.float32)
            for K in KS:
                means = pd.DataFrame({r: Z[o[:K]].mean(0) for r, o in order.items()}).T
                folder = T.OUT / "lodo" / f"{arm}-P8K{K}"
                folder.mkdir(parents=True, exist_ok=True)
                for t in T.TARGETS:
                    if t not in targets:
                        (folder / f"{t}_{seed}.not_computable").write_text("fewer than 2 families among recordings with >= 8 windows\n")
                        continue
                    out = folder / f"{t}_{seed}.csv"
                    if not out.exists():
                        tr16.probe_subset(means, t).assign(method=f"{arm}-P8K{K}", target=t, seed=seed).to_csv(out, index=False)
            print("done", arm, seed, flush=True)


if __name__ == "__main__":
    main()
