"""Download every Freesound scrape we can label with one material family.

Two searches per family, both limited to sounds tagged with a scraping action (scrape, rub, friction...):
1. a material word of the family in the tags, and no material word of another family in the tags;
2. a material word of the family in the name or the description (Freesound text search), kept only if the name,
   tags and description together name no material of another family.
0.5 to 120 s, no music tags. HQ mp3 previews in data/freesound/<family>/, list in data/freesound/sounds_all.csv.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

TOKEN = Path(".secrets/freesound_key").read_text().strip()
OUT = Path("data/freesound")
ACTIONS = "(scrape OR scraping OR scratch OR scratching OR rub OR rubbing OR friction OR sliding OR dragging)"
MATERIALS = {
    "wood": ["wood", "wooden"],
    "metal": ["metal", "metallic", "steel", "iron", "aluminium", "aluminum", "tin"],
    "textile": ["fabric", "cloth", "textile", "carpet", "rug", "denim", "cotton", "wool", "towel", "jeans", "velvet",
                "felt", "silk", "linen", "nylon", "polyester", "fleece", "corduroy", "canvas", "burlap", "jute"],
    "polymer": ["plastic", "pvc", "polystyrene", "acrylic", "rubber", "vinyl", "silicone", "polyethylene", "plexiglass"],
}
FIELDS = "id,name,tags,duration,samplerate,channels,license,username,previews,description"
COMMON = "duration:[0.5 TO 120] -tag:(music OR loop OR melody OR drum OR beat OR synth)"


def families_named(text):
    words = set(re.findall(r"[a-z]+", text.lower()))
    return {family for family, names in MATERIALS.items() if words & set(names)}


def pages(**params):
    found, page = [], 1
    while True:
        answer = requests.get("https://freesound.org/apiv2/search/text/", timeout=60, params={
            **params, "fields": FIELDS, "token": TOKEN, "page_size": 150, "page": page}).json()
        found += answer.get("results", [])
        if not answer.get("next"):
            return found
        page += 1
        time.sleep(1.2)


def search(family):
    others = [w for f, ws in MATERIALS.items() if f != family for w in ws]
    by_tags = pages(filter=f"tag:{ACTIONS} tag:({' OR '.join(MATERIALS[family])}) "
                           f"-tag:({' OR '.join(others)}) {COMMON}")
    by_text = []
    for word in MATERIALS[family]:
        for sound in pages(query=word, filter=f"tag:{ACTIONS} {COMMON}"):
            text = " ".join([sound["name"], " ".join(sound["tags"]), sound["description"]])
            if families_named(text) == {family}:
                by_text.append(sound)
    unique = {}
    for sound, how in [(s, "tags") for s in by_tags] + [(s, "text") for s in by_text]:
        unique.setdefault(sound["id"], (sound, how))
    return list(unique.values())


def fetch(path, url):
    if path.exists():
        return True
    for _ in range(3):
        try:
            audio = requests.get(url, timeout=60)
            if audio.status_code == 200:
                path.write_bytes(audio.content)
                return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False


def main():
    rows = []
    for family in MATERIALS:
        (OUT / family).mkdir(parents=True, exist_ok=True)
        found = search(family)
        paths = [OUT / family / f"{sound['id']}.mp3" for sound, _ in found]
        with ThreadPoolExecutor(4) as pool:
            done = list(pool.map(fetch, paths, [s["previews"]["preview-hq-mp3"] for s, _ in found]))
        for (sound, how), path, ok in zip(found, paths, done):
            if ok:
                rows.append({"id": sound["id"], "family": family, "found by": how, "name": sound["name"],
                             "tags": " ".join(sound["tags"]), "duration": sound["duration"], "license": sound["license"],
                             "username": sound["username"], "url": f"https://freesound.org/s/{sound['id']}/",
                             "file": str(path), "description": sound["description"][:300].replace("\n", " ")})
        print(family, sum(r["family"] == family for r in rows), flush=True)

    table = pd.DataFrame(rows)
    # a sound found for two families is dropped
    table = table[~table.id.duplicated(keep=False)]
    table.to_csv(OUT / "sounds_all.csv", index=False)
    print(table.groupby(["family", "found by"]).size().to_string())


if __name__ == "__main__":
    main()
