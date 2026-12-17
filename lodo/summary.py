"""Tables of lodo/plan.md from results/lodo/: per-target scores, Macro, Hard, Worst, Public-6, paired gain over L0.

python lodo/summary.py L1 [L2 ...]       (from the repository root)
Intervals: 2000 draws of the physical objects (surfaces) of each target, the same draws for the method and L0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

FOLDER = Path("results/lodo")
TARGETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Freesound",
           "Phone pilot", "Colleague phone", "Phone F"]
HARD = ["Cluster", "SENS3", "TUM"]
PUBLIC = TARGETS[:6]
MARKS = {"Public-6": 0.50, "Hard": 0.40, "Worst": 0.35}


def answers(method):
    files = [f for f in (FOLDER / method).glob("*_[0-9].csv")]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def metrics(per_target):
    # restricted to the targets of the comparison (an arm with a non-computable target, e.g. AJ2 without Cluster)
    hard, public = [t for t in HARD if t in TARGETS], [t for t in PUBLIC if t in TARGETS]
    return {"Macro": np.mean([per_target[t] for t in TARGETS]), "Hard": np.mean([per_target[t] for t in hard]),
            "Public-6": np.mean([per_target[t] for t in public]), "Worst": min(per_target[t] for t in TARGETS)}


def score(table, column):
    # mean over seeds of the balanced accuracy of each target
    return {t: np.mean([balanced_accuracy_score(p.family, p[column]) for _, p in table[table.target == t].groupby("seed")])
            for t in TARGETS}


def fast_bacc(truth, guess):
    values = [np.mean(guess[truth == f] == f) for f in np.unique(truth)]
    return np.mean(values) if len(values) > 1 else np.nan


def paired_draws(method_table, base_table, column, draws=2000):
    rng = np.random.default_rng(0)
    gains = {k: [] for k in ["Macro", "Hard", "Public-6"]}
    prepared = {}
    for t in TARGETS:
        parts = []
        for table in (method_table, base_table):
            part = table[table.target == t].reset_index(drop=True)
            groups = part.groupby("surface").indices
            parts.append((part.family.to_numpy(), part[column].to_numpy(), part.seed.to_numpy(), groups))
        prepared[t] = (parts, list(parts[0][3]))
    for _ in range(draws):
        scores = [{}, {}]
        for t in TARGETS:
            parts, objects = prepared[t]
            chosen = rng.choice(len(objects), len(objects))
            for k, (fam, ans, seed, groups) in enumerate(parts):
                idx = np.concatenate([groups[objects[c]] for c in chosen if objects[c] in groups])
                vals = [fast_bacc(fam[idx][seed[idx] == s], ans[idx][seed[idx] == s]) for s in np.unique(seed[idx])]
                scores[k][t] = np.nanmean(vals)
        mm, bm = metrics(scores[0]), metrics(scores[1])
        for k in gains:
            gains[k].append(mm[k] - bm[k])
    return {k: np.nanpercentile(v, [2.5, 97.5]) for k, v in gains.items()}


def report(method, draws=2000):
    table, base = answers(method), answers("L0")
    rows = []
    for column, reading in [("answer", "transductive"), ("answer_inductive", "inductive")]:
        per, per_base = score(table, column), score(base, column)
        m, b = metrics(per), metrics(per_base)
        intervals = paired_draws(table, base, column, draws) if method != "L0" else {}
        improved = sum(per[t] > per_base[t] for t in TARGETS)
        row = {"method": method, "reading": reading, **{t: per[t] for t in TARGETS}, **m,
               "Macro gain": m["Macro"] - b["Macro"], "targets improved": improved}
        for k, (lo, hi) in intervals.items():
            row[f"{k} gain low"], row[f"{k} gain high"] = lo, hi
        row["passed"] = (method != "L0" and m["Public-6"] >= 0.50 and m["Hard"] >= 0.40 and m["Worst"] >= 0.35
                         and row["Macro gain"] >= 0.05 and intervals["Macro"][0] > 0 and improved >= 7)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = pd.concat([report(m) for m in sys.argv[1:]], ignore_index=True)
    out.to_csv(FOLDER / f"summary_{'_'.join(sys.argv[1:])}.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).T.to_string())
