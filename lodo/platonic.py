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
    return u @ vt  # (512, 1024) with orthonormal ROWS (W W^T = I): A @ W lives in the image space


KS = [None, 16, 32, 64]  # None = full 512 -> 1024; k = PCA to k dimensions on each side first (plan, 15/12 10:45, point 2)


def pca_basis(M, k):
    mean = M.mean(0)
    return mean, np.linalg.svd(M - mean, full_matrices=False)[2][:k].T  # (d, k)


def spaces(A_fit, B_fit, k):
    """Functions sending audio and image vectors to the space where they are compared, fitted on A_fit/B_fit only."""
    if k is None:
        return (lambda a: a), (lambda b: b), A_fit.shape[1], B_fit.shape[1]
    ma, Pa = pca_basis(A_fit, k)
    mb, Pb = pca_basis(B_fit, k)
    return (lambda a: (a - ma) @ Pa), (lambda b: (b - mb) @ Pb), k, k


def random_orthogonal(rng, d_in, d_out):
    q, _ = np.linalg.qr(rng.standard_normal((max(d_in, d_out), min(d_in, d_out))))
    return q if d_in >= d_out else q.T  # (d_in, d_out) with orthonormal rows or columns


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
    tables, per_surface = [], []
    for k in KS:
        rng = np.random.default_rng(0)
        truth = np.full(len(common), np.nan)
        random_rot, shuffled = np.zeros((100, len(common))), np.zeros((100, len(common)))
        cka, knn, cka_null, knn_null = [], [], [], []
        for f in range(5):
            tr, te = fold != f, fold == f
            fa, fb, da, db = spaces(A[tr], B[tr], k)
            a_tr, b_tr, a_te, b_te = fa(A[tr]), fb(B[tr]), fa(A[te]), unit(fb(B[te]))
            W = procrustes(a_tr, b_tr)
            truth[te] = percentile_of_truth(a_te @ W, b_te, dataset[te])
            cka.append(linear_cka(a_te, b_te))
            knn.append(mutual_knn(a_te, b_te))
            for j in range(100):
                random_rot[j, te] = percentile_of_truth(a_te @ random_orthogonal(rng, da, db), b_te, dataset[te])
                perm = np.arange(len(common))
                for d in np.unique(dataset):
                    rows = np.flatnonzero(tr & (dataset == d))
                    perm[rows] = rng.permutation(rows)
                shuffled[j, te] = percentile_of_truth(a_te @ procrustes(fa(A[perm[tr]]), b_tr), b_te, dataset[te])
                mix = rng.permutation(np.flatnonzero(te))
                cka_null.append(linear_cka(fa(A[mix]), b_te))
                knn_null.append(mutual_knn(fa(A[mix]), b_te))
        boot = np.array([np.nanmean(truth[rng.integers(0, len(truth), len(truth))]) for _ in range(2000)])
        name = "full 512->1024" if k is None else f"PCA {k}"
        rows = []
        for group, sel in [("all", np.ones(len(common), bool))] + [(d, dataset == d) for d in np.unique(dataset)]:
            rows.append({"space": name, "surfaces": group, "n": int(sel.sum()),
                         "percentile of the true image": np.nanmean(truth[sel]),
                         "random rotation mean": np.nanmean(random_rot[:, sel]),
                         "random rotation p95": np.nanpercentile(np.nanmean(random_rot[:, sel], 1), 95),
                         "shuffled pairs mean": np.nanmean(shuffled[:, sel]),
                         "shuffled pairs p95": np.nanpercentile(np.nanmean(shuffled[:, sel], 1), 95)})
        t = pd.DataFrame(rows)
        t.loc[0, "low"], t.loc[0, "high"] = np.percentile(boot, [2.5, 97.5])
        t.loc[0, "pass"] = bool(t.loc[0, "low"] > max(t.loc[0, "random rotation p95"], t.loc[0, "shuffled pairs p95"]))
        t.loc[0, "CKA held-out"], t.loc[0, "CKA shuffled p95"] = np.mean(cka), np.percentile(cka_null, 95)
        t.loc[0, "mutual 5-NN held-out"], t.loc[0, "mutual 5-NN shuffled p95"] = np.mean(knn), np.percentile(knn_null, 95)
        tables.append(t)
        per_surface.append(pd.DataFrame({"space": name, "surface": common, "fold": fold, "percentile": truth}))
        print(t.round(3).T.to_string(), flush=True)
    pd.concat(tables).to_csv(R / "TJ2_align.csv", index=False)
    pd.concat(per_surface).to_csv(R / "TJ2_align_surfaces.csv", index=False)


# ------------------------------------------------------------------ LODO reading through the image space
def lodo():
    from sklearn.metrics import balanced_accuracy_score
    info = bench()
    common, dataset, A, B, clap = load_pairs(info)
    recs = pd.DataFrame(clap).groupby(info.recording.to_numpy()).mean()
    labels = info.drop_duplicates("recording").set_index("recording")
    common = np.array(common)
    fam_of = info.drop_duplicates("surface").set_index("surface").family
    for k in KS:
        method = "TJ2_clap_to_dino" + ("" if k is None else f"_pca{k}")
        folder = R / method
        folder.mkdir(parents=True, exist_ok=True)
        for target in TARGETS:
            sources = [d for d in WITH_IMAGES if d != target and d != PARTNER.get(target)]
            use = np.isin(dataset, sources)
            fa, fb, _, _ = spaces(A[use], B[use], k)
            W = procrustes(fa(A[use]), fb(B[use]))
            fams = fam_of.loc[common[use]].to_numpy()
            b_src = unit(fb(B[use]))
            protos = unit(np.stack([b_src[fams == f].mean(0) if (fams == f).any() else np.zeros(b_src.shape[1]) for f in FAMILIES]))
            mine = labels.index[labels.dataset == target]
            x = recs.loc[mine].to_numpy()
            source_recs = labels.index[labels.dataset.isin(sources)]
            part = labels.loc[mine].rename_axis("recording").reset_index()
            present = [FAMILIES.index(f) for f in FAMILIES if f in set(part.family)]
            out = {}
            for reading, centre in [("answer", x.mean(0)), ("answer_inductive", recs.loc[source_recs].to_numpy().mean(0))]:
                s_ = unit(fa(unit(x - centre)) @ W) @ protos.T
                s_[:, [i for i in range(4) if not (fams == FAMILIES[i]).any()]] = -np.inf  # a family no source surface has
                out[reading] = np.array(FAMILIES)[np.array(present)[s_[:, present].argmax(1)]]
                out[reading.replace("answer", "answer4")] = np.array(FAMILIES)[s_.argmax(1)]
            part.assign(**out, method=method, target=target, seed=0).to_csv(folder / f"{target}_0.csv", index=False)
            print("done", method, target, sources, round(balanced_accuracy_score(part.family, out["answer"]), 3),
                  round(balanced_accuracy_score(part.family, out["answer_inductive"]), 3), flush=True)


if __name__ == "__main__":
    {"images": images, "align": align, "lodo": lodo}[sys.argv[1]]()
