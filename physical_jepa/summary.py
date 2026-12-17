"""Readings of physical_jepa/plan.md §3-§4 for the LODO arms in results/physical_jepa/lodo/<arm>/.

python physical_jepa/summary.py J7a J7b J7bw J7d C1 C2 SUP [J7c]
Writes results/physical_jepa/lodo/summary_<arms>.csv (against L0) and comparisons_<arms>.csv (J7b against its
controls, and the other arms against J7b), each reading separately:
  strict transductive (answer4)     - main reading of the plan
  strict inductive (answer4_inductive)
  historical transductive (answer), historical inductive (answer_inductive)
L0 strict = L0 with TUM read with 4 outputs (lodo/read4.py, results/lodo/L0/TUM_<seed>_answer4.csv); the other targets
have all 4 families, so their strict answer is the registered one.
Intervals: 2000 paired draws of the surfaces of each target (lodo/summary.py), mean of 3 seeds.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lodo"))
import summary as S  # noqa: E402

R = Path("results/physical_jepa/lodo")
READINGS = [("answer4", "strict transductive"), ("answer4_inductive", "strict inductive"),
            ("answer", "historical transductive"), ("answer_inductive", "historical inductive")]


def arm_table(arm):
    files = sorted((R / arm).glob("*_[0-9].csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def l0_table():
    t = pd.concat([pd.read_csv(f) for f in Path("results/lodo/L0").glob("*_[0-9].csv")], ignore_index=True)
    t["answer4"], t["answer4_inductive"] = t.answer, t.answer_inductive
    for seed in sorted(t.seed.unique()):
        four = pd.read_csv(f"results/lodo/L0/TUM_{seed}_answer4.csv")
        rows = (t.target == "TUM") & (t.seed == seed)
        key = t.loc[rows, "recording"].to_numpy()
        m = four.set_index("index" if "index" in four else "recording")
        assert set(key) <= set(m.index), "L0 TUM strict answers do not cover the recordings"
        t.loc[rows, "answer4"] = m.loc[key, "answer4"].to_numpy()
        if "answer4_inductive" in m:
            t.loc[rows, "answer4_inductive"] = m.loc[key, "answer4_inductive"].to_numpy()
    return t


def compare(table, base, column, name, base_name, check_marks):
    targets = [t for t in S.TARGETS if (table.target == t).any() and (base.target == t).any()]
    S.TARGETS[:] = targets  # restrict to the exact intersection (plan §3), restored by the caller
    per, per_b = S.score(table, column), S.score(base, column)
    m, b = S.metrics(per), S.metrics(per_b)
    ci = S.paired_draws(table, base, column, 2000)
    improved = sum(per[t] > per_b[t] for t in targets)
    row = {"arm": name, "against": base_name, "reading": column, "targets": len(targets), **{t: per[t] for t in targets},
           **m, "Macro gain": m["Macro"] - b["Macro"], "Macro gain low": ci["Macro"][0], "Macro gain high": ci["Macro"][1],
           "Hard gain low": ci["Hard"][0], "Hard gain high": ci["Hard"][1], "targets improved": improved}
    if check_marks:
        row["passed (LODO marks)"] = (len(targets) == 10 and m["Public-6"] >= 0.50 and m["Hard"] >= 0.40 and m["Worst"] >= 0.35
                                      and row["Macro gain"] >= 0.05 and ci["Macro"][0] > 0 and improved >= 7)
    else:
        row["beats (low > 0)"] = bool(ci["Macro"][0] > 0)
    return row


def main(arms):
    full = list(S.TARGETS)
    tables = {a: arm_table(a) for a in arms}
    base = l0_table()
    rows, comp = [], []
    for column, reading in READINGS:
        for a in arms:
            if column not in tables[a]:
                continue
            S.TARGETS[:] = full
            rows.append({**compare(tables[a], base, column, a, "L0", True), "reading": reading})
        pairs = [("J7b", "C1"), ("J7b", "C2"), ("J7b", "SUP"), ("J7a", "J7b"), ("J7d", "J7b"), ("J7bw", "J7b"), ("J7c", "J7b"),
                 ("J7a", "C2"), ("J7d", "C2"), ("J8a", "J7b"), ("J8a", "J8a-C1"), ("J8a-C1", "C1"), ("J11", "J7b"), ("J11", "J11-shuf"), ("J11-shuf", "J7b"), ("J15", "J15-C2"), ("J15", "J7b"), ("J15", "J15-bench"), ("J15-C2", "J7b"), ("J15-bench", "J15-C2"), ("TR-DEVJ6", "TR-RAND"), ("TR-DEVJ6", "TR-DEVSUP"), ("TR-DEVSUP", "TR-RAND"), ("J15", "TR-DEVJ6"), ("TR-CLAP", "TR-DEVJ6"), ("AJ2", "AJ2-noact"), ("AJ2", "TR-RAND"), ("AJ2", "J7b"), ("AJ2-noact", "TR-RAND"), ("TR-J16M", "TR-DEVJ6"), ("TR-J16M", "TR-RAND"), ("TR-J16M", "TR-CLAP")] + \
            [(f"{a}-K{k}", f"{c}-K{k}") for k in (1, 2, 4, 8) for a, c in (("TR-J16M", "TR-DEVJ6"), ("TR-DEVJ6", "TR-RAND"), ("TR-J16M", "TR-RAND"))] + \
            [(f"{a}-P8K{k}", f"{c}-P8K{k}") for k in (1, 2, 4, 8) for a, c in (("TR-J16M", "TR-DEVJ6"), ("TR-DEVJ6", "TR-RAND"), ("TR-J16M", "TR-RAND"))] + \
            [(f"{a}-P8K8", f"{a}-P8K1") for a in ("TR-J16M", "TR-DEVJ6", "TR-RAND")]
        for a, c in pairs:
            if a in tables and c in tables:
                S.TARGETS[:] = full
                comp.append({**compare(tables[a], tables[c], column, a, c, False), "reading": reading})
    S.TARGETS[:] = full
    tag = "_".join(arms)
    out, out_c = pd.DataFrame(rows), pd.DataFrame(comp)
    out.to_csv(R / f"summary_{tag}.csv", index=False)
    out_c.to_csv(R / f"comparisons_{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["arm", "against", "reading", "targets", "Macro", "Hard", "Public-6", "Worst", "Macro gain", "Macro gain low",
            "Macro gain high", "targets improved"]
    print(out[cols + ["passed (LODO marks)"]].round(3).to_string(index=False))
    print(out_c[cols + ["beats (low > 0)"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
