"""TUM building materials: the signals of prep_tum.py (same npz, same fields) plus the photos, reduced.

python lodo/prep_tum_images.py
Every recording (instances 1 and 2) is read once over FTP (about 89 MB each). The signals and labels go to
/tmp/hys/prep/tum/<name>.npz exactly as prep_tum.py writes them (so prep_tum.py then skips them); the macro,
display and illuminated photos (4032 x 3024) are reduced to a short side of 384 px and saved as
~/hys-prep/tum_images/<name>.npz (uint8). Nothing else is stored.
"""
import io
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.io
from PIL import Image

sys.path.insert(0, str(Path.home() / "ift7030-lacha/auto_2026-11-11/conclusions_2026-11-10/scripts/classification"))
sys.path.insert(0, str(Path.home() / "ift7030-lacha/auto_2026-11-11/scripts"))
from remote_zip import open_remote_zip  # noqa: E402
from prep_tum import INSTANCES, LABELS, PHYSICS, SERVER, SIGNALS  # noqa: E402

OUT = Path("/tmp/hys/prep/tum")
IMAGES = Path.home() / "hys-prep/tum_images"
PHOTOS = ["macroImage", "displayImage", "illuminatedImage"]


def small(picture):
    image = Image.fromarray(np.asarray(picture, dtype=np.uint8))
    scale = 384 / min(image.size)
    return np.asarray(image.resize((round(image.size[0] * scale), round(image.size[1] * scale)), Image.BICUBIC))


def download(names):
    archive = open_remote_zip(*SERVER)
    for name in names:
        signals, photos = OUT / (Path(name).stem + ".npz"), IMAGES / (Path(name).stem + ".npz")
        if photos.exists() and signals.exists():
            continue
        try:
            content = scipy.io.loadmat(io.BytesIO(archive.open(name).read()), squeeze_me=True, struct_as_record=False)
        except (TypeError, ValueError, OSError) as error:
            print("SKIPPED", name, error, flush=True)
            continue
        recording = content["finalMaterialRecording"]
        if not signals.exists():
            kept = {f: getattr(recording, f) for f in SIGNALS + PHYSICS + LABELS if hasattr(recording, f)}
            np.savez(signals, has_physics=True, **kept)
        kept = {f: getattr(recording, f) for f in PHOTOS if hasattr(recording, f)}
        kept = {f: v for f, v in kept.items() if np.asarray(v).ndim == 3 and min(np.asarray(v).shape[:2]) > 0}  # some are empty
        np.savez(photos, **{f: small(v) for f, v in kept.items()},
                 materialID=str(getattr(recording, "materialID", "")), instance=str(getattr(recording, "instance", "")))
        print(photos.name, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    wanted = [n for n in open_remote_zip(*SERVER).namelist() if re.search(rf"_I({'|'.join(INSTANCES)})\.mat$", n)]
    print(len(wanted), "recordings to read", flush=True)
    with Pool(3) as pool:
        pool.map(download, [wanted[worker::3] for worker in range(3)])
