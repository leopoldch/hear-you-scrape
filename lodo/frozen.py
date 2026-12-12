"""L7 of lodo/plan.md: frozen encoders, same probe, every target left out in turn.

python lodo/frozen.py clap beats m2d m2d_clap audio_jepa      (from the repository root)
Encoders that need outside code read it from ~/hys-models (M2D repo + weights, Audio-JEPA repo + weights).
Each 0.5 s window is repeated to fill the clip length the encoder was trained on (as CLAP does), times 0.1 like
every notebook. Probe: logistic regression C = 0.1, balanced classes, on standardized recording means (scaler fit on
the training recordings). Readings: inductive (raw means) and transductive (each source and the target centred by
their own mean). M2D-CLAP is also read with the text prompts, exactly like L0.
"""
import sys
import types
from importlib.machinery import ModuleSpec
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lodo  # noqa: E402  (loads the windows, the split and CLAP)
from lodo import FAMILIES, OUT, TARGETS, TARGETS_RUN, device, domain, labels_of, recording, split_for, windows  # noqa: E402

MODELS = Path.home() / "hys-models"
CACHE = Path("cache")


def repeated(x, samples):
    return x.repeat(1, int(np.ceil(samples / x.shape[1])))[:, :samples]


def encoder(name):
    if name == "clap":
        return lambda x: lodo.sound_vectors(x), 64
    if name == "beats":
        sys.path.insert(0, str(Path("models/beats").resolve()))
        from BEATs import BEATs, BEATsConfig
        ck = torch.load("models/beats/BEATs_iter3_plus_AS2M.pt", map_location="cpu", weights_only=True)
        net = BEATs(BEATsConfig(ck["cfg"]))
        net.load_state_dict(ck["model"])
        pre = net.preprocess

        def pre32(source, **kw):
            with torch.autocast("cuda", enabled=False):
                return pre(source.float(), **kw)
        net.preprocess = pre32
        net = net.to(device).eval()

        def run(x):
            with torch.autocast("cuda", dtype=torch.float16):
                return net.extract_features(x * 0.1)[0].mean(dim=1).float()
        return run, 64
    if name in ("m2d", "m2d_clap"):
        sys.path.insert(0, str(MODELS / "m2d_repo" / "examples"))
        from portable_m2d import Config, PortableM2D
        weight = {"m2d": "m2d_vit_base-80x608p16x16-221006-mr7_enconly/checkpoint-300.pth",
                  "m2d_clap": "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth"}[name]
        # a fresh Config each time: PortableM2D's default Config() is one shared object that get_backbone edits
        net = PortableM2D(str(MODELS / weight), cfg=Config()).to(device).eval()
        samples = {"m2d": 608 * 160, "m2d_clap": 1001 * 160}[name]
        if name == "m2d_clap":
            # the CLAP towers (audio_proj with a semantic token) need the flat 768-d patch tokens
            encoder.m2d_net = PortableM2D(str(MODELS / weight), cfg=Config(), flat_features=True).to(device).eval()

        def run(x):
            return net.get_scene_embeddings(repeated(x * 0.1, samples)).float()
        return run, 32
    if name == "audio_jepa":
        sys.path.insert(0, str(MODELS / "audio_jepa_hf"))
        import inference_example as ie
        ie.install_flash_attn_shim()
        root = MODELS / "audio_jepa_repo"
        sys.path.insert(0, str(root))
        ie.stub_upstream_inits(root)
        from src.models.components.vision_transformer import VisionTransformer
        net = VisionTransformer(input_size=(ie.TARGET_TIME_BINS, ie.N_MELS), patch_size=ie.PATCH_SIZE, in_chans=1,
                                embed_dim=ie.EMBED_DIM, depth=ie.DEPTH, num_heads=ie.NUM_HEADS, mlp_ratio=ie.MLP_RATIO,
                                use_flash_attn=False)
        state = torch.load(MODELS / "audio_jepa_hf" / "JEPA.ckpt", map_location="cpu", weights_only=False)
        raw = state.get("state_dict", state)
        net.load_state_dict({k[len("encoder."):]: v for k, v in raw.items()
                             if k.startswith("encoder.") and not k.startswith("encoder_")}, strict=True)
        net = net.to(device).eval()

        def run(x):
            x = torchaudio.functional.resample(x.float() * 0.1, 16000, ie.SAMPLE_RATE)
            x = repeated(x, ie.SAMPLE_RATE * ie.CLIP_LENGTH_S).cpu()
            specs = torch.stack([ie.compute_mel_spec(w[None]) for w in x]).to(device)
            return net(specs).mean(dim=1).float()
        return run, 32
    raise ValueError(name)


def window_vectors(name):
    path = CACHE / f"lodo_frozen_{name}.npy"
    if path.exists():
        return np.load(path)
    run, step = encoder(name)
    out = []
    with torch.no_grad():
        for i in range(0, len(windows), step):
            out.append(run(torch.tensor(windows[i : i + step].astype(np.float32), device=device)).cpu().numpy())
            if i % (step * 200) == 0:
                print(name, i, len(windows), flush=True)
    v = np.concatenate(out).astype(np.float16)
    np.save(path, v)
    return v


def probe_answers(means, target):
    is_training, _, is_target = split_for(target)
    train = np.unique(recording[is_training])
    test = np.unique(recording[is_target])
    part = labels_of.loc[test].rename_axis("recording").reset_index()
    present = [f for f in FAMILIES if f in set(part.family)]
    answers = {}
    for reading in ["inductive", "transductive"]:
        x = means.copy()
        if reading == "transductive":
            for d in np.unique(labels_of.loc[means.index].dataset):
                rows = (labels_of.loc[means.index].dataset == d).to_numpy()
                x.iloc[rows] = x.iloc[rows] - x.iloc[rows].mean()
        scaler = StandardScaler().fit(x.loc[train])
        probe = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(
            scaler.transform(x.loc[train]), labels_of.loc[train].family)
        chances = pd.DataFrame(probe.predict_proba(scaler.transform(x.loc[test])), columns=probe.classes_)[present]
        answers[reading] = chances.idxmax(axis=1).to_numpy()
    return part.assign(answer=answers["transductive"], answer_inductive=answers["inductive"])


def m2d_clap_text_answers(target):
    # same reading as L0 with the M2D-CLAP audio and text towers
    if not hasattr(encoder, "m2d_net"):
        encoder("m2d_clap")
    net = encoder.m2d_net
    with torch.no_grad():
        text = []
        for f in FAMILIES:
            t = net.encode_clap_text([s.format(w) for s in lodo.templates for w in lodo.words[f]])
            t = torch.nn.functional.normalize(t.float(), dim=-1).mean(0)
            text.append((t / t.norm()).cpu().numpy())
    text = np.array(text)
    path = CACHE / "lodo_frozen_m2d_clap_audio.npy"
    if not path.exists():
        out = []
        with torch.no_grad():
            for i in range(0, len(windows), 32):
                x = torch.tensor(windows[i : i + 32].astype(np.float32), device=device)
                a = net.encode_clap_audio(repeated(x * 0.1, 1001 * 160))
                out.append(torch.nn.functional.normalize(a.float(), dim=-1).cpu().numpy())
        np.save(path, np.concatenate(out).astype(np.float16))
    v = np.load(path).astype(np.float32)
    means = pd.DataFrame(v).groupby(recording).mean()
    saved = lodo.family_texts
    lodo.family_texts = torch.tensor(text, device=device)  # read() uses lodo.family_texts
    is_training, _, is_target = split_for(target)
    target_vectors = means.loc[np.unique(recording[is_target])]
    trans = lodo.read(target_vectors, target_vectors.to_numpy().mean(0))
    train_vectors = means.loc[np.unique(recording[is_training])]
    center, cos_center = lodo.inductive_reference(train_vectors)
    ind = lodo.read(target_vectors, center, cos_center)
    lodo.family_texts = saved
    return trans.assign(answer_inductive=ind.answer.to_numpy())


if __name__ == "__main__":
    if lodo.os.environ.get("LODO_SMOKE"):  # each encoder on 64 windows: shapes only, not a result
        for name in sys.argv[1:]:
            run, _ = encoder(name)
            with torch.no_grad():
                out = run(torch.tensor(windows[:64].astype(np.float32), device=device))
            print(name, tuple(out.shape), float(out.float().std()), bool(torch.isfinite(out).all()), flush=True)
            if name == "m2d_clap":
                t = encoder.m2d_net.encode_clap_text(["the sound of scraping wood"])
                a = encoder.m2d_net.encode_clap_audio(repeated(torch.tensor(windows[:4].astype(np.float32), device=device) * 0.1, 1001 * 160))
                print("m2d_clap text", tuple(t.shape), "audio", tuple(a.shape), flush=True)
        sys.exit()
    for name in sys.argv[1:]:
        v = window_vectors(name).astype(np.float32)
        means = pd.DataFrame(v).groupby(recording).mean()
        for method, fn in [(f"L7_{name}", lambda t: probe_answers(means, t))] + (
                [("L7_m2d_clap_text", m2d_clap_text_answers)] if name == "m2d_clap" else []):
            folder = OUT / method
            folder.mkdir(parents=True, exist_ok=True)
            for target in TARGETS_RUN:
                done = folder / f"{target}_0.csv"
                if done.exists():
                    continue
                answers = fn(target)
                answers.assign(method=method, target=target, seed=0).to_csv(done, index=False)
                print("done", method, target, round(balanced_accuracy_score(answers.family, answers.answer), 3),
                      round(balanced_accuracy_score(answers.family, answers.answer_inductive), 3), flush=True)
