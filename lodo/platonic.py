"""T-J2 without training (PHYSICAL_LEJEPA_2026-12-15.md): does frozen CLAP audio line up with frozen DINOv2 images
of the same surface, up to a rotation? Settings fixed before any score (journal of the plan, 15/12 09:40).

python lodo/platonic.py images     DINOv2 vector of every surface that has photos -> cache/platonic_images.csv
python lodo/platonic.py align      alignment on distinct surfaces against its two controls -> results/lodo/TJ2_align*.csv
python lodo/platonic.py lodo       LODO reading through the image space -> results/lodo/TJ2_clap_to_dino/<target>_0.csv
"""
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results/lodo")
CACHE = Path("cache")
FAMILIES = ["wood", "metal", "textile", "polymer"]
TARGETS = ["Cluster", "LMT108", "LMT69", "SENS3", "TUM", "Greatest Hits", "Freesound", "Phone pilot",
           "Colleague phone", "Phone F"]
PARTNER = {"LMT108": "LMT69", "LMT69": "LMT108"}
WITH_IMAGES = ["LMT108", "SENS3", "TUM"]
L108 = "https://zeus.lkn.ei.tum.de/downloads/texture/download/LMT_108_SurfaceMaterials_Database_V1.1.zip"
SENS3_API = "https://data.4tu.nl/v2/articles/e7f8f6dd-b61c-42fc-bea9-5ff103cbe396/files"


def bench():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mixed_sources import load_everything
    windows, info = load_everything()
    del windows
    return info.reset_index(drop=True)


# ------------------------------------------------------------------ images
def photos(info):
    """Yield (surface, PIL image) for every bench surface of LMT108, SENS3 and TUM that has photos."""
    from PIL import Image
    from remotezip import RemoteZip
    wanted = set(info[info.dataset == "LMT108"].surface)
    z = RemoteZip(L108)
    for n in z.namelist():
        m = re.search(r"ImageScans/Flash/(?:Training|Testing)/Flash_(G\d+[A-Za-z0-9]+?)_Image_", n)
        if m:
            for surface in [f"LMT108 | {m[1]}", f"LMT108 | {m[1]}_0"]:
                if surface in wanted:
                    yield surface, Image.open(io.BytesIO(z.read(n))).convert("RGB")
    wanted = set(info[info.dataset == "SENS3"].surface)
    for entry in json.load(urllib.request.urlopen(SENS3_API, timeout=60)):
        m = re.fullmatch(r"Material(\d+)\.zip", entry["name"])
        if m and f"SENS3 | {m[1]}" in wanted:
            z = RemoteZip(entry["download_url"])
            for n in z.namelist():
                if n.lower().endswith(".tiff") or n.lower().endswith(".tif"):
                    yield f"SENS3 | {m[1]}", Image.open(io.BytesIO(z.read(n))).convert("RGB")
    tum = info[info.dataset == "TUM"]
    wanted = set(tum.surface)
    for path in sorted((Path.home() / "hys-prep/tum_images").glob("*.npz")):
        d = np.load(path)
        surface = "TUM | " + path.stem.rsplit("_I", 1)[0]  # bench names are the file name without the instance
        if surface in wanted and "macroImage" in d.files:
            yield surface, Image.fromarray(d["macroImage"])


def images():
    import torch
    from transformers import AutoImageProcessor, AutoModel
    info = bench()
    name = "facebook/dinov2-with-registers-large"
    processor, model = AutoImageProcessor.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    rows = []
    with torch.no_grad():
        for surface, image in photos(info):
            out = model(**processor(images=image, return_tensors="pt"))
            rows.append([surface] + out.pooler_output[0].float().numpy().tolist())
            if len(rows) % 50 == 0:
                print("images", len(rows), surface, flush=True)
    table = pd.DataFrame(rows).rename(columns={0: "surface"})
    vectors = table.groupby("surface").mean()
    vectors.insert(0, "photos", table.groupby("surface").size())
    vectors.to_csv(CACHE / "platonic_images.csv")
    have = {d: int(vectors.index.str.startswith(d + " |").sum()) for d in WITH_IMAGES}
    need = {d: int(info[info.dataset == d].surface.nunique()) for d in WITH_IMAGES}
    print("surfaces with photos", have, "of", need, flush=True)


# ------------------------------------------------------------------ shared pieces
def unit(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def centred_by_dataset(frame, dataset):
    out = frame.copy()
    for d in np.unique(dataset):
        rows = dataset == d
        out.iloc[rows] = out.iloc[rows] - out.iloc[rows].mean()
    return out


def procrustes(A, B):
    u, _, vt = np.linalg.svd(A.T @ B, full_matrices=False)
    return u @ vt  # (512, 1024), columns orthonormal: A @ W lives in the image space


def load_pairs(info):
    clap = np.load(CACHE / "lodo_frozen_clap.npy").astype(np.float32)
    assert len(clap) == len(info), (len(clap), len(info))  # cache rows are the bench windows, in order
    clap = unit(clap)
    audio = pd.DataFrame(clap).groupby(info.surface.to_numpy()).mean()
    img = pd.read_csv(CACHE / "platonic_images.csv", index_col=0).drop(columns="photos")
    common = [s for s in img.index if s in audio.index]
    dataset = np.array([s.split(" | ")[0] for s in common])
    A = unit(centred_by_dataset(audio.loc[common], dataset).to_numpy())
    B = unit(centred_by_dataset(img.loc[common], dataset).to_numpy())
    return common, dataset, A, B, clap


def percentile_of_truth(mapped, B, dataset):
    """For each audio surface, the share of same-dataset images (in this set) that are less similar than its own."""
    sim = mapped @ B.T
    out = np.empty(len(B))
    for i in range(len(B)):
        same = np.flatnonzero((dataset == dataset[i]) & (np.arange(len(B)) != i))
        out[i] = (sim[i, same] < sim[i, i]).mean() if len(same) else np.nan
    return out


def linear_cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y))


def mutual_knn(X, Y, k=5):
    def nn(Z):
        s = Z @ Z.T
        np.fill_diagonal(s, -np.inf)
        return np.argsort(-s, axis=1)[:, :k]
    a, b = nn(unit(X)), nn(unit(Y))
    return np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(X))])


# ------------------------------------------------------------------ alignment on distinct surfaces
def align():
    info = bench()
    common, dataset, A, B, _ = load_pairs(info)
    rng = np.random.default_rng(0)
    fold = np.empty(len(common), dtype=int)
    for d in np.unique(dataset):
        rows = np.flatnonzero(dataset == d)
        fold[rng.permutation(rows)] = np.arange(len(rows)) % 5
    truth = np.full(len(common), np.nan)
    random_rot, shuffled = np.zeros((100, len(common))), np.zeros((100, len(common)))
    cka, knn, cka_null, knn_null = [], [], [], []
    for f in range(5):
        tr, te = fold != f, fold == f
        W = procrustes(A[tr], B[tr])
        truth[te] = percentile_of_truth(A[te] @ W, B[te], dataset[te])
        cka.append(linear_cka(A[te], B[te]))
        knn.append(mutual_knn(A[te], B[te]))
        for k in range(100):
            q, _ = np.linalg.qr(rng.standard_normal((B.shape[1], A.shape[1])))
            random_rot[k, te] = percentile_of_truth(A[te] @ q.T, B[te], dataset[te])
            perm = np.arange(len(common))
            for d in np.unique(dataset):
                rows = np.flatnonzero(tr & (dataset == d))
                perm[rows] = rng.permutation(rows)
            shuffled[k, te] = percentile_of_truth(A[te] @ procrustes(A[perm[tr]], B[tr]), B[te], dataset[te])
            mix = rng.permutation(np.flatnonzero(te))
            cka_null.append(linear_cka(A[mix], B[te]))
            knn_null.append(mutual_knn(A[mix], B[te]))
    boot = np.array([np.nanmean(truth[rng.integers(0, len(truth), len(truth))]) for _ in range(2000)])
    rows = []
    for name, rows_of in [("all", np.ones(len(common), bool))] + [(d, dataset == d) for d in np.unique(dataset)]:
        rows.append({"surfaces": name, "n": int(rows_of.sum()), "percentile of the true image": np.nanmean(truth[rows_of]),
                     "random rotation mean": np.nanmean(random_rot[:, rows_of]),
                     "random rotation p95": np.nanpercentile(np.nanmean(random_rot[:, rows_of], 1), 95),
                     "shuffled pairs mean": np.nanmean(shuffled[:, rows_of]),
                     "shuffled pairs p95": np.nanpercentile(np.nanmean(shuffled[:, rows_of], 1), 95)})
    table = pd.DataFrame(rows)
    table.loc[0, "low"], table.loc[0, "high"] = np.percentile(boot, [2.5, 97.5])
    table.loc[0, "pass"] = bool(table.loc[0, "low"] > max(table.loc[0, "random rotation p95"], table.loc[0, "shuffled pairs p95"]))
    table.loc[0, "CKA held-out"], table.loc[0, "CKA shuffled p95"] = np.mean(cka), np.percentile(cka_null, 95)
    table.loc[0, "mutual 5-NN held-out"], table.loc[0, "mutual 5-NN shuffled p95"] = np.mean(knn), np.percentile(knn_null, 95)
    table.to_csv(R / "TJ2_align.csv", index=False)
    pd.DataFrame({"surface": common, "fold": fold, "percentile": truth}).to_csv(R / "TJ2_align_surfaces.csv", index=False)
    print(table.round(3).T.to_string())


# ------------------------------------------------------------------ LODO reading through the image space
def lodo():
    info = bench()
    common, dataset, A, B, clap = load_pairs(info)
    recs = pd.DataFrame(clap).groupby(info.recording.to_numpy()).mean()
    labels = info.drop_duplicates("recording").set_index("recording")
    folder = R / "TJ2_clap_to_dino"
    folder.mkdir(parents=True, exist_ok=True)
    common = np.array(common)
    fam_of = info.drop_duplicates("surface").set_index("surface").family
    for target in TARGETS:
        sources = [d for d in WITH_IMAGES if d != target and d != PARTNER.get(target)]
        use = np.isin(dataset, sources)
        W = procrustes(A[use], B[use])
        fams = fam_of.loc[common[use]].to_numpy()
        protos = unit(np.stack([B[use][fams == f].mean(0) if (fams == f).any() else np.zeros(B.shape[1]) for f in FAMILIES]))
        mine = labels.index[labels.dataset == target]
        x = recs.loc[mine].to_numpy()
        source_recs = labels.index[labels.dataset.isin(sources)]
        part = labels.loc[mine].rename_axis("recording").reset_index()
        present = [FAMILIES.index(f) for f in FAMILIES if f in set(part.family)]
        out = {}
        for reading, centre in [("answer", x.mean(0)), ("answer_inductive", recs.loc[source_recs].to_numpy().mean(0))]:
            s = unit(unit(x - centre) @ W) @ protos.T
            s[:, [i for i in range(4) if not (fams == FAMILIES[i]).any()]] = -np.inf  # a family no source surface has
            out[reading] = np.array(FAMILIES)[np.array(present)[s[:, present].argmax(1)]]
            out[reading.replace("answer", "answer4")] = np.array(FAMILIES)[s.argmax(1)]
        part.assign(**out, method="TJ2_clap_to_dino", target=target, seed=0).to_csv(folder / f"{target}_0.csv", index=False)
        from sklearn.metrics import balanced_accuracy_score
        print("done TJ2", target, sources, round(balanced_accuracy_score(part.family, out["answer"]), 3),
              round(balanced_accuracy_score(part.family, out["answer_inductive"]), 3), flush=True)


if __name__ == "__main__":
    {"images": images, "align": align, "lodo": lodo}[sys.argv[1]]()
