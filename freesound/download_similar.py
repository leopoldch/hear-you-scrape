"""Plan E: grow cleaner Freesound labels with the similarity search.

Seeds: sounds of sounds_all.csv whose name, tags and description together name exactly one family. At most 200
seeds per family (Freesound allows about 2000 requests a day). Each similar sound (API, up to 15 per seed) gets the
seed's family if its own name, tags and description name no other family and it is tagged with a scraping action
or named like one. List in data/freesound/sounds_similar.csv (seeds + their similar sounds).
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from download_all import FIELDS, MATERIALS, TOKEN, families_named, fetch

OUT = Path("data/freesound")
ACTION_WORDS = {"scrape", "scraping", "scratch", "scratching", "rub", "rubbing", "friction", "sliding", "dragging",
                "scraped", "scratches", "rubbed"}

sounds = pd.read_csv(OUT / "sounds_all.csv").fillna("")
text = sounds.name + " " + sounds.tags + " " + sounds.description
sounds["named"] = [families_named(t) for t in text]
seeds = sounds[[named == {f} for named, f in zip(sounds.named, sounds.family)]]
seeds = pd.concat([g.head(200) for _, g in seeds.groupby("family")])
print(seeds.family.value_counts().to_string(), flush=True)

rows = []
known = set(sounds.id)
for seed in seeds.itertuples():
    rows.append({**seed._asdict(), "found by": "seed"})
    answer = requests.get(f"https://freesound.org/apiv2/sounds/{seed.id}/similar/", timeout=60,
                          params={"token": TOKEN, "fields": FIELDS, "page_size": 15}).json()
    time.sleep(1.1)
    for sound in answer.get("results", []):
        words = set(re.findall(r"[a-z]+", (sound["name"] + " " + " ".join(sound["tags"])).lower()))
        all_text = " ".join([sound["name"], " ".join(sound["tags"]), sound["description"]])
        if sound["id"] in known or not words & ACTION_WORDS or not 0.5 <= sound["duration"] <= 120:
            continue
        if families_named(all_text) - {seed.family}:
            continue
        known.add(sound["id"])
        rows.append({"id": sound["id"], "family": seed.family, "found by": f"similar to {seed.id}",
                     "name": sound["name"], "tags": " ".join(sound["tags"]), "duration": sound["duration"],
                     "license": sound["license"], "username": sound["username"],
                     "url": f"https://freesound.org/s/{sound['id']}/",
                     "file": str(OUT / seed.family / f"{sound['id']}.mp3"),
                     "description": sound["description"][:300].replace("\n", " "), "preview": sound["previews"]["preview-hq-mp3"]})

table = pd.DataFrame(rows)
new = table[table["found by"] != "seed"]
with ThreadPoolExecutor(4) as pool:
    ok = list(pool.map(fetch, [Path(f) for f in new.file], new.preview))
table = pd.concat([table[table["found by"] == "seed"], new[ok]]).drop(columns=["preview", "named", "Index"], errors="ignore")
table.to_csv(OUT / "sounds_similar.csv", index=False)
print(table.assign(seed=table["found by"] == "seed").groupby(["family", "seed"]).size().to_string())
