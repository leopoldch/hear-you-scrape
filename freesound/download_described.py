"""Plan D: every Freesound sound tagged with a scraping action, with its name, tags and description.

No material needed: the text itself is the training signal. 0.5 to 120 s, no music tags.
Previews in data/freesound/described/ (or reused from the family folders), list in sounds_described.csv.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from download_all import ACTIONS, COMMON, fetch, pages

OUT = Path("data/freesound")
(OUT / "described").mkdir(parents=True, exist_ok=True)
found = pages(filter=f"tag:{ACTIONS} {COMMON}", sort="created_asc")
existing = {p.stem: p for p in OUT.glob("*/*.mp3")}
paths = [existing.get(str(s["id"]), OUT / "described" / f"{s['id']}.mp3") for s in found]
with ThreadPoolExecutor(4) as pool:
    ok = list(pool.map(fetch, paths, [s["previews"]["preview-hq-mp3"] for s in found]))
rows = [{"id": s["id"], "name": s["name"], "tags": " ".join(s["tags"]), "description": s["description"][:1000],
         "duration": s["duration"], "license": s["license"], "username": s["username"],
         "url": f"https://freesound.org/s/{s['id']}/", "file": str(p)}
        for s, p, good in zip(found, paths, ok) if good]
pd.DataFrame(rows).to_csv(OUT / "sounds_described.csv", index=False)
print(len(rows), "sounds with their text")
