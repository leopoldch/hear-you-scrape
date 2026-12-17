"""RX-Hard and RX-Family of physical_jepa/plan.md (commit cbd706d): saved RX recording vectors, cosine only, NO training.

TWINS20=1 python physical_jepa/rx2.py
Output: results/physical_jepa/rx/{episodes_hard.csv, episodes_family.csv, RX2_eligibility.csv, RX2_per_dataset.csv, RX2_comparisons.csv}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rx  # noqa: E402

OUT, MODELS = rx.OUT, rx.MODELS
lab, recs = rx.lab, rx.recs
SUPP = ["Colleague phone", "Freesound"]
ARMS = [("RAND", 3), ("DEVJ6", 3), ("J16M", 3), ("DEVSUP", 3), ("J17a", 3), ("CLAP", 1)]


def build():
    rng = np.random.default_rng(1)
    hard, fam, elig = [], [], []
    for d in rx.DATASETS + SUPP:
        g = lab[lab.dataset == d]
        by = g.groupby("surface").apply(lambda x: list(x.index)).to_dict()
        fam_of = g.drop_duplicates("surface").set_index("surface").family.to_dict()
        surfs_of = {f: sorted(s for s in by if fam_of[s] == f) for f in sorted(set(fam_of.values()))}
        # RX-Hard (main datasets only)
        if d in rx.DATASETS:
            multi = {f: [s for s in ss if len(by[s]) >= 2] for f, ss in surfs_of.items()}
            ok = sorted(f for f, ss in multi.items() if len(ss) >= 3)
            for f, ss in multi.items():
                elig.append({"task": "RX-Hard", "dataset": d, "family": f, "surfaces with >=2 recordings": len(ss), "eligible": f in ok})
            for e in range(rx.N_EP if ok else 0):
                f = ok[rng.integers(len(ok))]
                three = [multi[f][i] for i in rng.choice(len(multi[f]), 3, replace=False)]
                qs = three[rng.integers(3)]
                q = by[qs][rng.integers(len(by[qs]))]
                c = []
                for s in three:
                    pool = [r for r in by[s] if r != q]
                    c.append(pool[rng.integers(len(pool))])
                hard.append({"task": d, "episode": e, "family": f, "query surface": qs, "query": q,
                             "c0": c[0], "c1": c[1], "c2": c[2], "s0": three[0], "s1": three[1], "s2": three[2], "right": qs})
        # RX-Family
        fams = sorted(surfs_of)
        qf = sorted(f for f in fams if len(surfs_of[f]) >= 2)
        ok = len(fams) >= 3 and len(qf) > 0
        elig.append({"task": "RX-Family", "dataset": d, "family": ",".join(fams), "surfaces with >=2 recordings": None,
                     "eligible": ok, "query families": ",".join(qf)})
        for e in range(rx.N_EP if ok else 0):
            f = qf[rng.integers(len(qf))]
            qs, ps = [surfs_of[f][i] for i in rng.choice(len(surfs_of[f]), 2, replace=False)]
            others = [x for x in fams if x != f]
            o = [others[i] for i in rng.choice(len(others), 2, replace=False)]
            ss = [ps] + [surfs_of[x][rng.integers(len(surfs_of[x]))] for x in o]
            order = rng.permutation(3)
            ss = [ss[i] for i in order]
            q = by[qs][rng.integers(len(by[qs]))]
            c = [by[s][rng.integers(len(by[s]))] for s in ss]
            fam.append({"task": d, "episode": e, "family": f, "query surface": qs, "query": q,
                        "c0": c[0], "c1": c[1], "c2": c[2], "s0": ss[0], "s1": ss[1], "s2": ss[2], "right": ps})
    return pd.DataFrame(hard), pd.DataFrame(fam), pd.DataFrame(elig)


def answer(V, ep):
    pos = {r: i for i, r in enumerate(recs)}
    x = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    q = x[ep["query"].map(pos).to_numpy()]
    s = np.stack([(x[ep[c].map(pos).to_numpy()] * q).sum(1) for c in ["c0", "c1", "c2"]], 1)
    chosen = ep[["s0", "s1", "s2"]].to_numpy()[np.arange(len(ep)), s.argmax(1)]
    return (chosen == ep["right"].to_numpy()).astype(float)


def level(ep, a, tasks, rng, n=2000):
    per = []
    for t in tasks:
        m = (ep.task == t).to_numpy()
        g = pd.DataFrame({"s": ep["query surface"][m].to_numpy(), "c": a[m]}).groupby("s").c.agg(["sum", "count"])
        per.append((g["sum"].to_numpy(), g["count"].to_numpy()))
    draws = []
    for _ in range(n):
        v = []
        for s, c in per:
            i = rng.integers(0, len(s), len(s))
            v.append(s[i].sum() / c[i].sum())
        draws.append(np.mean(v))
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def main():
    hard, fam, elig = build()
    hard.to_csv(OUT / "episodes_hard.csv", index=False)
    fam.to_csv(OUT / "episodes_family.csv", index=False)
    elig.to_csv(OUT / "RX2_eligibility.csv", index=False)
    print(elig.to_string(index=False), flush=True)
    rows, comps = [], []
    rng = np.random.default_rng(0)
    for name, ep in [("RX-Hard", hard), ("RX-Family", fam)]:
        C = {}
        for arm, n in ARMS:
            C[arm] = np.mean([answer(np.load(MODELS / f"{arm}_{s}_recordings.npz", allow_pickle=True)["z"].astype(np.float32), ep) for s in range(n)], 0)
        tasks = list(ep.task.unique())
        main_tasks = [t for t in tasks if t in rx.DATASETS]
        per = pd.DataFrame({a: pd.Series(c).groupby(ep.task.to_numpy()).mean() for a, c in C.items()}).loc[tasks]
        rows.append(per.assign(test=name))
        print(name, "\n", per.round(3).to_string(), flush=True)
        groups = {"mean main": main_tasks, "mean main non-phones": [t for t in main_tasks if t not in rx.PHONES],
                  **{t: [t] for t in tasks}}
        for g, ts in groups.items():
            if not ts:
                continue
            for a in ["DEVJ6", "J16M", "DEVSUP", "J17a", "CLAP"]:
                d, lo, hi = rx.boot(ep.rename(columns={}), C[a], C["RAND"], ts, rng)
                alo, ahi = level(ep, C[a], ts, rng)
                comps.append({"test": name, "group": g, "arm": a, "arm top1": np.mean([C[a][(ep.task == t).to_numpy()].mean() for t in ts]),
                              "RAND top1": np.mean([C["RAND"][(ep.task == t).to_numpy()].mean() for t in ts]),
                              "diff": d, "low": lo, "high": hi, "beats RAND": lo > 0, "arm low": alo, "arm high": ahi, "above chance": alo > 1 / 3})
            rlo, rhi = level(ep, C["RAND"], ts, rng)
            comps.append({"test": name, "group": g, "arm": "RAND", "arm top1": np.mean([C["RAND"][(ep.task == t).to_numpy()].mean() for t in ts]),
                          "arm low": rlo, "arm high": rhi, "above chance": rlo > 1 / 3})
    pd.concat(rows).to_csv(OUT / "RX2_per_dataset.csv")
    s = pd.DataFrame(comps)
    s.to_csv(OUT / "RX2_comparisons.csv", index=False)
    print(s.round(3).to_string(index=False))
    for name in ["RX-Hard", "RX-Family"]:
        m = s[(s.test == name) & (s.group == "mean main")].set_index("arm")
        print(name, "criterion:", bool(m.loc["DEVJ6", "beats RAND"] or m.loc["J16M", "beats RAND"]),
              "| JEPA above chance:", bool(m.loc["DEVJ6", "above chance"] or m.loc["J16M", "above chance"]))


if __name__ == "__main__":
    main()
