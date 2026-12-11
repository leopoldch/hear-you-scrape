# Plans written before any score

Two plans of 2026-12-11. The pass marks were fixed before running anything.

## Part 1: Freesound alone (`freesound.ipynb`)

Suggested by the professor: get more scraping sounds from Freesound.

### Data (fixed before looking)

- Freesound API text search, tags: an action (scrape, scraping, scratch, scratching, rub, rubbing, friction,
  sliding, dragging) AND a material word of one family AND no material word of another family; 0.5-30 s; no music
  tags. Families: wood, metal, textile (fabric, cloth, carpet, denim, velvet, felt...), polymer (plastic, rubber,
  vinyl, acrylic, silicone...). At most 400 per family, sorted by rating. HQ mp3 previews.
  **Changed the same day, before any score: every sound we can label (tags, or name and description), 0.5-120 s.**
- Each sound: mono, 16 kHz, 0.5 s windows, same loudness, at most 8 windows (the loudest), windows with no sound
  removed. One vector per sound = mean of its windows. Each Freesound sound counts as its own surface.
- Label noise is expected (tags are written by uploaders). We report a hand check of 40 random sounds (names and
  descriptions) but do not change the labels after scoring.

### Test 1: Freesound as a new setup, no label of it

- Main method: CLAP with text prompts, centred, exactly as in `new_setup.ipynb` (our best k = 0 method, 0.43).
- Also reported: a logistic probe on frozen CLAP trained on all our sound datasets; the fine-tuned CLAP
  `all_public.pt`.
- Score: balanced accuracy on the four families, 95 % interval from 2000 draws of the sounds.
- **Pass mark (main method): 0.50 or more, interval above 0.25.**

### Test 2: Freesound as training data

- For each of our sound datasets D (Cluster, LMT108, LMT69, SENS3, TUM, Greatest Hits): logistic probe on frozen
  CLAP vectors (C = 0.1, balanced classes), trained on
  (a) the other datasets, (b) the other datasets + Freesound, (c) Freesound alone. Scored on D with the
  surface-balanced score of `new_setup.ipynb`.
- **Pass mark: (b) - (a) of at least +0.05 on the mean over the six datasets, and positive for at least 4 of 6.**
- If it passes, next step: fine-tune CLAP with Freesound on the hub and test again on our datasets.

## Part 2: big models on every source

Test set for everything below: **our phone recordings only** (our pilot, the colleague's phone, and the teammates'
recordings when they arrive). Never used for training or for any choice. Balanced accuracy over the four families,
95 % interval from drawing the recordings again.

Training mix: the six public datasets with sound (Cluster, LMT108, LMT69, SENS3, TUM, Greatest Hits) + **all** the
Freesound scrapes found with the tag search (about 3500: about 1170 wood, 1620 metal, 560 polymer, 133 textile;
`data/freesound/sounds_all.csv`), not only the 400 per family of `freesound.ipynb`. Every batch draws the same
number of windows from every source x family pair, so the imbalance between families does not matter. Training steps are chosen on held-out surfaces (15 %) of the training sources.

### A. BEATs fully fine-tuned (`shared_beats.ipynb`)

Plain (cross-entropy) and shared (+ contrastive across sources + source adversary), 3 seeds each.
Pass mark: shared, mean of seeds, **>= 0.55** on the phones **and >= frozen BEATs + logistic + 0.05**.

### B. Big model + 2 labeled recordings per family of the phone (same notebook)

For each phone dataset separately: 2 labeled recordings per family (all draws of 2, at most 50 draws), logistic
regression on the vectors of the model, scored on the other recordings of that phone.
Compared: vectors of the fine-tuned BEATs (shared, plain) vs frozen BEATs.
Pass mark: fine-tuned shared **>= frozen BEATs + 0.05** on the mean over the phone datasets.
Caveat written before: in our pilot there is one object per family (two for polymer), so the labeled recordings
come from the same objects as the tested ones (other tool, other take). Where the phone data has several objects
per family (teammates), the labeled recordings are taken from other objects than the tested ones.

### C. CLAP fully fine-tuned on the same mix (`shared_clap.ipynb`)

Whole CLAP audio encoder trained, read with the text prompts of `new_setup.ipynb` (as in `fine_tuning.ipynb`,
but with Freesound in the mix and the same augmentations as A). 3 seeds.
Pass mark: **>= 0.55** on the phones **and >= the fine-tuned CLAP of `fine_tuning.ipynb` (no Freesound) + 0.05**.

### D. CLAP trained with the Freesound descriptions (`clap_descriptions.ipynb`)

All Freesound scraping-like sounds (about 6800, with or without a material tag), each paired with its name, tags
and description. Contrastive audio-text training of the audio encoder (text side frozen), then reading with the
same text prompts. No family label used in training.
Pass mark: **>= 0.50** on the phones **and >= original CLAP + text + 0.05**.

### E. Cleaner Freesound labels with the similarity search (`freesound.ipynb`, added test)

Seeds: Freesound sounds whose tags, name and description all name the same family and no other. Each seed's
similar sounds (API) get its family if their own tags name no other family. Test 2 of `freesound.ipynb`
(Freesound added to the training of a probe) is run again with this set instead of the tag set.
Pass mark: mean gain over the six datasets **>= +0.03** compared with the tag set.

Order of the runs: freesound -> A + B -> C -> E -> D (D needs the largest download).
