"""Step 1 of PHYSICAL_JEPA_MISSION.md (§4.1): an inventory of every surface we know of, with what is known about it.

python physical_jepa/inventory.py          (from the repository root, on the hub; CPU)
Output: results/physical_jepa/inventory/material_inventory.csv and inventory_summary.csv

Rule: a field that no source states stays "unknown". Nothing is guessed from a name except the two mechanical steps
below, which are written here so they can be checked:
- canonical_material_name = the original name with the LMT group prefix (G1..G9), version numbers, "_0", "plate",
  "material <n>" removed, CamelCase split, lower case. It is a key for exact matches only, never for synonyms.
- name_is_generic = the canonical name only contains family or category words (fabric, wood, metal, paper, foam,
  ...). A generic name never counts as "the same precise material" (level C of the correspondence graph).
Physical identity across datasets (physical_object_id shared) is set ONLY for the LMT69 / LMT108 twins checked with the
accelerometer (results/lodo/twin_check_accel.csv, all >= 0.6, mean 0.93; G4Beech confirmed at 1.0 on 15/12).
"""
import csv
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = Path("results/physical_jepa/inventory")
PREP = Path.home() / "hys-prep"
GENERIC = {"fabric", "textile", "cloth", "wood", "wooden", "metal", "plastic", "paper", "foam", "vinyl", "leather",
           "rubber", "sandpaper", "carpet", "unknown", "object", "material", "every", "of", "class", "bois", "metal",
           "plastique", "jean", "jeans", "polymer", "spoon", "cuillere", "casserole", "gourde", "regle", "ruler", "pan",
           "g", "glass", "stone", "ceramic", "mesh", "unknown object"}

# What each dataset records, from the archives listed on 15/12 (PHYSICAL_LEJEPA V2) and the dataset descriptions.
SETUPS = {
    "Cluster": dict(contact_type="machine-driven probe (Ender S1 3-axis machine, load cell)", tool_material="unknown (probe)",
                    available_modalities="audio 44.1 kHz (noise cancelled);acceleration 3 axes 6 kHz "
                                         "(raw audio, force, position, images exist but are not on the hub)",
                    available_actions="sliding: 8 directions x 5 speeds (20-60 mm/s) x 2 normal forces (0.5, 1 N) x 2 passes",
                    available_physical_properties="static and dynamic friction coefficients (texture_list.xlsx)",
                    metadata_source="families.csv;texture_list.xlsx;README.md (raw data, 15/12)"),
    "LMT108": dict(contact_type="hand-held tool", tool_material="unknown (rigid tip)",
                   available_modalities="audio;acceleration(3 axes);friction force(FSR1,FSR2);metal detection;reflectance;photos",
                   available_actions="sliding;tapping", available_physical_properties="friction force;metal detection;reflectance",
                   metadata_source="LMT_108_SurfaceMaterials_Database_V1.1.zip listing"),
    "LMT69": dict(contact_type="hand-held tool", tool_material="unknown (rigid tip)",
                  available_modalities="audio(stereo);acceleration(3 axes);friction;photos (unattributed IMG files)",
                  available_actions="sliding;tapping", available_physical_properties="friction",
                  metadata_source="LMT_TextureDB_1.4.zip listing"),
    "SENS3": dict(contact_type="finger", tool_material="fingertip",
                  available_modalities="audio;acceleration(3 axes);forces and torques;position and speed;temperature;heat flux;photo;video",
                  available_actions="sliding;tapping;pressing;static contact",
                  available_physical_properties="friction (forces);compliance (pressing);thermal (heat flux);thickness;13 people's ratings",
                  metadata_source="SENS3 Readme.txt and 4TU description"),
    "TUM": dict(contact_type="hand-held tool (Texplorer2)", tool_material="unknown for sound; steel for soundSteelTooltip",
                available_modalities="audio;acceleration;friction force;normal force;pressure;folding;temperature;metal;reflectance;magnetic;photos",
                available_actions="sliding;tapping;pressing;folding",
                available_physical_properties="friction force;normal force;pressure;folding angle;temperature;metal;reflectance;magnetic;density",
                metadata_source="LMT_FinalDatabase.zip recordings (prep_tum)"),
    "HaTT": dict(contact_type="hand-held tool", tool_material="unknown", available_modalities="not on the hub (local zips missing)",
                 available_actions="unknown", available_physical_properties="unknown", metadata_source="families.csv"),
    "Greatest Hits": dict(contact_type="drumstick", tool_material="unknown", available_modalities="audio (video not on the hub)",
                          available_actions="hitting;scratching", available_physical_properties="none",
                          metadata_source="bench labels (material per video)"),
    "Freesound": dict(contact_type="unknown", tool_material="unknown", available_modalities="audio",
                      available_actions="unknown (scraping queries)", available_physical_properties="none",
                      metadata_source="data/freesound/sounds_all.csv"),
    "Devillard": dict(contact_type="finger", tool_material="bare fingertip (10 people)",
                      available_modalities="audio 12.5 kHz (2 channels);vibration (finger accelerometers);force-torque;position",
                      available_actions="sliding: lateral, proximal-distal, circular, free (std x3); constant force; constant speed",
                      available_physical_properties="friction (force-torque sensor)",
                      metadata_source="datah5.zip (HAVdb), Sci Data 2025 Fig. 2 names (physical_jepa/devillard_textures.csv)"),
}
TOOL_WORDS = {"doigt": "finger", "metal": "metal", "plastique": "plastic", "plastic": "plastic", "bois": "wood",
              "pointemetal": "metal tip", "pointeplastique": "plastic tip"}


def canonical(name):
    n = re.sub(r"^G\d+", "", str(name))
    n = re.sub(r"_0$", "", n)
    n = re.sub(r"Version\s*\d*", "", n)
    n = re.sub(r"(?i)\bmaterial\s*\d+\b", "", n)
    n = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n)
    n = re.sub(r"(?i)\bplate\b", "", n)
    n = re.sub(r"[_\-]+", " ", n)
    return re.sub(r"\s+", " ", n).strip().lower()


def generic(c):
    words = set(re.findall(r"[a-z]+", c))
    return (not words) or words <= GENERIC


def bench():
    from mixed_sources import load_everything
    windows, info = load_everything()
    del windows
    return info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = bench()
    counts = info.drop_duplicates("recording").groupby("surface").size()
    in_bench = set(info.surface)
    family_of = info.drop_duplicates("surface").set_index("surface").family
    twins = pd.read_csv("results/lodo/twin_check_accel.csv")
    twin_of = {}
    for r in twins.itertuples():
        twin_of[f"LMT69 | {r.LMT69}"] = twin_of[f"LMT108 | {r.LMT108}"] = f"LMT shared sample {r.LMT69}"
    rows = []

    def add(dataset, surface, name, family, setup=None, **extra):
        key = f"{dataset} | {surface}"
        c = canonical(name)
        row = {"dataset": dataset, "setup_id": setup or dataset, "surface_id": key,
               "physical_object_id": twin_of.get(key, key), "original_material_name": name,
               "canonical_material_name": c or "unknown", "name_is_generic": generic(c),
               "material_family": family if isinstance(family, str) and family else "unknown",
               **SETUPS.get(dataset, {}), "number_of_recordings": int(counts.get(key, 0)), "in_bench": key in in_bench}
        row.update(extra)
        rows.append(row)

    with open(ROOT / "families.csv") as f:
        fam = list(csv.DictReader(f))
    names = {"cluster": "Cluster", "lmt108": "LMT108", "sens3": "SENS3", "hatt": "HaTT"}
    raw = ROOT / "data/cluster/cluster_haptic_texture_dataset"
    cluster = pd.read_excel(raw / "texture_list.xlsx").set_index("Texture_id") if (raw / "texture_list.xlsx").exists() else None
    for r in fam:
        if r["dataset"] in names:
            d = names[r["dataset"]]
            family = r["family"] or family_of.get(f"{d} | {r['surface']}", "")
            extra = {}
            if d == "Cluster" and cluster is not None and int(r["surface"]) in cluster.index:  # key = Texture_id (names repeat)
                t = cluster.loc[int(r["surface"])]
                extra = dict(source_category=str(t["Category"]).strip(), source_subcategory=str(t["Sub Category"]).strip(),
                             static_friction=float(t["Static friction coefficient"]),
                             dynamic_friction=float(t["Dynamic friction coefficient"]),
                             raw_recordings_on_hub=len(list((raw / "sensor_data/audio" / str(int(r["surface"]))).glob("*.wav"))))
            add(d, r["surface"], r["name"].strip(), family, **extra)
    # LMT69: its names are LMT codes (no families.csv rows)
    for s in sorted(info[info.dataset == "LMT69"].surface.unique()):
        n = s.split(" | ")[1]
        add("LMT69", n, re.sub(r"^G\d+", "", n), family_of[s])
    # TUM: the English material name stored in every recording
    tum = {}
    for path in sorted(glob.glob(str(PREP / "tum/*_I1.npz"))):
        d = np.load(path, allow_pickle=True)
        tum[Path(path).stem[:-3]] = (str(d["materialNameEnglish"]), float(d["density"]) if "density" in d.files else np.nan)
    for surface, (name, density) in sorted(tum.items()):
        add("TUM", surface, name, family_of.get(f"TUM | {surface}", ""), measured_density=density)
    for s in sorted(set(info[info.dataset == "TUM"].surface) - {f"TUM | {k}" for k in tum}):
        add("TUM", s.split(" | ")[1], "unknown", family_of[s])
    # Phones: object and tool from the recording names (pilot, colleague) or labels.csv (F)
    for s in sorted(info[info.dataset == "Phone pilot"].surface.unique()):
        recs = info[info.surface == s].recording.unique()
        tools = sorted({TOOL_WORDS.get(r.split()[-1].rsplit("_", 2)[-2], "unknown") for r in recs})
        add("Phone pilot", s.split(" | ")[1], s.split(" | ")[1].replace("_", " "), family_of[s],
            setup="Phone pilot", contact_type="hand-held objects", tool_material=";".join(tools),
            available_modalities="audio", available_actions="scraping", available_physical_properties="none",
            metadata_source="recording names <material>_<object>_<tool>_<n>")
    for s in sorted(info[info.dataset == "Colleague phone"].surface.unique()):
        words = s.split(" | ")[1].split()
        tool = TOOL_WORDS.get(words[2].lower(), "unknown") if len(words) > 2 else "unknown"
        add("Colleague phone", s.split(" | ")[1], " ".join(words[1:2] + words[4:]), family_of[s],
            setup=f"Colleague phone | tool {tool}", contact_type="hand-held objects", tool_material=tool,
            available_modalities="audio", available_actions="scraping", available_physical_properties="none",
            metadata_source="recording names G <surface> <tool> <n> [(object)]")
    labels = pd.read_csv("data/own_recordings/teammates/labels.csv")
    for obj, g in labels.groupby("object"):
        person = g.person.iloc[0]
        add(f"Phone {person}", obj, obj, g.family.iloc[0], setup=f"Phone {person}", contact_type="hand-held objects",
            tool_material=";".join(sorted({TOOL_WORDS.get(t, t) for t in g.tool.astype(str)})), available_modalities="audio",
            available_actions="scraping", available_physical_properties="none",
            metadata_source="data/own_recordings/teammates/labels.csv")
    # Greatest Hits and Freesound: one row per bench surface (a video x material / one sound); objects are unknown
    for d in ["Greatest Hits", "Freesound"]:
        for s in sorted(info[info.dataset == d].surface.unique()):
            add(d, s.split(" | ")[1], s.split(" | ")[1].split()[-1] if d == "Greatest Hits" else "unknown", family_of[s],
                physical_object_id_note="unknown object")
    dev = pd.read_csv(Path(__file__).resolve().parent / "devillard_textures.csv")
    trials = len(list((PREP / "devillard/trials").glob("*.npz")))
    for r in dev.itertuples():  # family blank in the csv = outside the 4 families (rule column), pre-training only
        add("Devillard", r.surface, r.name, r.family if isinstance(r.family, str) else "", family_rule=r.rule,
            audio_prepared=trials == 500, number_of_people=10)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "material_inventory.csv", index=False)
    summary = table.groupby("dataset").agg(surfaces=("surface_id", "nunique"), in_bench=("in_bench", "sum"),
                                           recordings_in_bench=("number_of_recordings", "sum"),
                                           generic_names=("name_is_generic", "sum"),
                                           families=("material_family", lambda f: ";".join(f"{k}:{v}" for k, v in f.value_counts().items())))
    summary.to_csv(OUT / "inventory_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
