"""Steps 2-3 of PHYSICAL_JEPA_MISSION.md (§4.2-4.3): the correspondence graph, rebuilt for every LODO fold.

python physical_jepa/correspondence_graph.py     (after inventory.py; CPU)
Output: results/physical_jepa/graph/{edges.csv, per_fold.csv, dataset_matrix_<level>.csv, contact_matrix.csv, summary.md}

Levels (weights are the mission's initial hypotheses, not probabilities):
  A 1.00  same physical surface, different datasets      only the LMT69/LMT108 twins checked with the accelerometer
  B 1.00  same object, different tools                   recording pairs of one named object with two tools, in one
                                                         phone set (pilot, F). The colleague's set names a material,
                                                         not an object ("G bois doigt 1"): not counted until checked.
  C 0.60  same precise material, different objects       equal canonical names, not generic, different physical_object_id
  D 0.30  close measured physical properties             none: no property is measured with a comparable protocol in
                                                         two datasets (density only in TUM). Reported as 0, not built.
  E 0.10  same family only                               counted, not listed (it is every cross-dataset pair of a family)
"Usable now" = the surface has audio on the hub: the bench surfaces, plus the TUM surfaces whose recordings are in
~/hys-prep/tum. Other surfaces (Cluster, LMT108, SENS3 outside the bench; HaTT; Devillard) are counted as "potential".
A fold drops the target and its partner (LMT69 <-> LMT108), with every edge touching them.
"""
import itertools
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = Path("results/physical_jepa/graph")
TARGETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Freesound", "Phone pilot", "Colleague phone", "Phone F"]
PARTNER = {"LMT108": "LMT69", "LMT69": "LMT108"}
WEIGHT = {"A": 1.0, "B": 1.0, "C": 0.6, "D": 0.3, "E": 0.1}
FAMILIES = ["wood", "metal", "textile", "polymer"]


def load():
    inv = pd.read_csv("results/physical_jepa/inventory/material_inventory.csv")
    inv["usable"] = inv.in_bench | ((inv.dataset == "TUM") & (inv.original_material_name != "unknown")) \
        | ((inv.dataset == "Devillard") & inv.get("audio_prepared", False).fillna(False).astype(bool))
    return inv


def edges_of(inv):
    rows = []
    # A: shared physical object across datasets
    for obj, g in inv.groupby("physical_object_id"):
        for a, b in itertools.combinations(g.itertuples(), 2):
            if a.dataset != b.dataset:
                rows.append(("A", a.surface_id, b.surface_id, a.dataset, b.dataset, a.contact_type, b.contact_type, a.usable and b.usable))
    # B: one named object, two tools, in a phone set (recording-level pairs are drawn later; here one edge per object)
    for r in inv[inv.dataset.isin(["Phone pilot", "Phone F"])].itertuples():
        tools = [t for t in str(r.tool_material).split(";") if t and t != "unknown"]
        if len(tools) >= 2 and not str(r.original_material_name).startswith("wood (unknown"):
            rows.append(("B", r.surface_id, r.surface_id, r.dataset, r.dataset, " | ".join(tools), " | ".join(tools), r.usable))
    # C: same precise material, different physical objects (within or across datasets)
    precise = inv[~inv.name_is_generic & (inv.canonical_material_name != "unknown")]
    for name, g in precise.groupby("canonical_material_name"):
        for a, b in itertools.combinations(g.itertuples(), 2):
            if a.physical_object_id != b.physical_object_id:
                rows.append(("C", a.surface_id, b.surface_id, a.dataset, b.dataset, a.contact_type, b.contact_type, a.usable and b.usable))
    return pd.DataFrame(rows, columns=["level", "a", "b", "dataset_a", "dataset_b", "contact_a", "contact_b", "usable"])


def family_pairs(inv, keep):
    """Level E: number of cross-dataset surface pairs sharing a family (usable surfaces of the kept datasets)."""
    n = inv[inv.usable & inv.dataset.isin(keep) & inv.material_family.isin(FAMILIES)].groupby(["material_family", "dataset"]).size()
    total = 0
    for fam in FAMILIES:
        counts = n.get(fam, pd.Series(dtype=int))
        total += (counts.sum() ** 2 - (counts ** 2).sum()) // 2
    return int(total)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = load()
    edges = edges_of(inv)
    edges.to_csv(OUT / "edges.csv", index=False)
    datasets = sorted(inv.dataset.unique())
    for level in ["A", "B", "C"]:
        e = edges[(edges.level == level) & edges.usable]
        m = pd.DataFrame(0, index=datasets, columns=datasets)
        for a, b in zip(e.dataset_a, e.dataset_b):  # symmetric count of usable edges between two datasets
            m.loc[a, b] += 1
            if a != b:
                m.loc[b, a] += 1
        m.to_csv(OUT / f"dataset_matrix_{level}.csv")
    e = edges[edges.level.isin(["A", "C"])]
    pd.crosstab(e.contact_a, e.contact_b).to_csv(OUT / "contact_matrix.csv")
    folds = []
    for target in ["(none)"] + TARGETS:
        keep = [d for d in datasets if d != target and d != PARTNER.get(target)]
        e = edges[edges.dataset_a.isin(keep) & edges.dataset_b.isin(keep)]
        usable = e[e.usable]
        g = nx.Graph()
        g.add_nodes_from(inv[inv.usable & inv.dataset.isin(keep)].surface_id)
        g.add_edges_from(zip(usable[usable.level.isin(["A", "C"])].a, usable[usable.level.isin(["A", "C"])].b))
        linked = [c for c in nx.connected_components(g) if len(c) > 1]
        cross = usable[usable.dataset_a != usable.dataset_b]
        folds.append({"target excluded": target,
                      **{f"{lv} usable": int((usable.level == lv).sum()) for lv in ["A", "B", "C"]},
                      **{f"{lv} potential": int((e.level == lv).sum()) for lv in ["A", "B", "C"]},
                      "D usable": 0,
                      "E usable (surface pairs)": family_pairs(inv, keep),
                      "cross-dataset A+C usable": int(cross.level.isin(["A", "C"]).sum()),
                      "dataset pairs linked by A or C": int(cross[cross.level.isin(["A", "C"])][["dataset_a", "dataset_b"]]
                                                            .apply(lambda r: tuple(sorted(r)), axis=1).nunique()),
                      "surfaces touched by A-C": len(set(usable[usable.level.isin(["A", "C"])].a) | set(usable[usable.level.isin(["A", "C"])].b)),
                      "components with >1 surface (A,C)": len(linked),
                      "largest component": max((len(c) for c in linked), default=0)})
    per_fold = pd.DataFrame(folds)
    per_fold.to_csv(OUT / "per_fold.csv", index=False)
    usable_all = edges[edges.usable]
    levels = usable_all.level.value_counts().reindex(["A", "B", "C"], fill_value=0)
    lines = ["# Correspondence graph (generated by physical_jepa/correspondence_graph.py)", "",
             f"Surfaces in the inventory: {len(inv)}; usable now (audio on the hub): {int(inv.usable.sum())}.", "",
             "Edges usable now by level: " + ", ".join(f"{k} {v}" for k, v in levels.items()) + ", D 0 (no comparable measured property), E counted per fold.", "",
             "Cross-dataset pairs usable now, by dataset pair (A and C):", "",
             usable_all[(usable_all.dataset_a != usable_all.dataset_b) & usable_all.level.isin(["A", "C"])]
             .assign(pair=lambda d: d[["dataset_a", "dataset_b"]].apply(lambda r: " <-> ".join(sorted(r)), axis=1))
             .groupby(["pair", "level"]).size().unstack(fill_value=0).to_string(), "",
             "Per LODO fold:", "", per_fold.to_string(index=False)]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
