# Plan: every dataset becomes the unknown one (leave-one-domain-out)

Written on 2026-12-12, before any run. **Approved by Léo on 2026-12-12; this commit is the registration.** Nothing below changes after a score is seen.

Why: so far "the new setup" was mostly our phones (79 recordings). The best result without labels (D, 0.62 against
0.58) comes from one phone only: colleague 0.45 → 0.60, F 0.59 → 0.55, pilot 0.81 → 0.79 (recomputed from
`results/clap_descriptions_answers.csv`). To claim that a model recognizes a material whatever the sensor, every
dataset must be the unknown one in turn, including the hard ones (Cluster, SENS3, TUM).

## 1. Benchmark

**Targets (10).** Cluster, LMT108, LMT69, SENS3, TUM, Greatest Hits, Freesound, Phone pilot, Phone colleague (G),
Phone F. For each target, training uses **every other source** (public datasets, Freesound, the other phones); the
target is excluded entirely: no window, no label, no statistic used for any choice.

**Strict variant.** LMT69 and LMT108 share textures: when one of them is the target, the other is also removed.
The main tables report the strict variant for these two rows.

**Two readings at k = 0, reported separately.**
- *Inductive*: one recording at a time, no statistic of the target (vectors centred by the mean of the training
  sources).
- *Transductive*: the mean of the target's unlabeled recordings is removed (what CLAP + text has done since
  `new_setup.ipynb`). Legitimate at k = 0, but it uses the target's recordings.

**Metrics** (balanced accuracy over the families present in the target).
- **Macro**: mean over the 10 targets (each counts the same).
- **Hard**: mean over Cluster, SENS3, TUM.
- **Worst**: the lowest target.
- **Public-6**: mean over the 6 public datasets.
- As in `new_setup.ipynb`, the reading only chooses among the families present in the target (TUM has three).
- Intervals: 95 %, 2000 draws of the **physical objects** (surfaces) of the target, **paired** with the reference
  (same draws for both models). With 25-28 recordings per phone, a phone alone moves by about ±0.2: the decisions
  use Macro, Hard and Public-6, not one phone.

**Reference = CLAP + text** (`laion/clap-htsat-unfused`, prompts of `new_setup.ipynb`, no training), same reading.
Current transductive numbers: Cluster 0.24, LMT108 0.53, LMT69 0.65, SENS3 0.32, TUM 0.34, Greatest Hits 0.48,
Freesound 0.61, pilot 0.81, colleague 0.45, F 0.58 → Public-6 0.43, Hard 0.30, Macro 0.50.

## 2. Rules

1. No label of the target, even to pick a checkpoint or a hyperparameter.
2. Hyperparameters are **fixed in this file** (values from the papers or from our earlier notebooks). The only
   choice made during training is the checkpoint, on held-out surfaces (15 %) of the training sources.
3. Three seeds per (method, target). Same windows, same splits, same preprocessing for every method
   (`mixed_sources.py`: 0.5 s, 16 kHz, same loudness).
4. Each method is first tested alone, then in combination; combinations are only those listed below.
5. Every run is resumable (finished trainings and caches kept); results go to `results/lodo/`.

## 3. Experiments

All fine-tuning uses the recipe of `shared_clap.ipynb` (whole audio encoder, AdamW, lr 2e-5, OneCycle, 3000 steps,
24 windows per step drawn evenly over source × family, the augmentations of `mixed_sources.augment`) unless said
otherwise. Read with the text prompts.

| # | Method | Fixed settings | Question |
|---|---|---|---|
| L0 | CLAP + text, no training | - | reference |
| L1 | CLAP fine-tuned, plain (as test C) | - | does plain fine-tuning help on each target? |
| L2 | **GroupDRO** over training sources | group = source; η = 0.01 (Sagawa et al. 2020), loss weights updated every step | does optimizing the worst source help the hard targets? |
| L3 | **Distillation to the frozen CLAP** | loss = CE + λ(1 − cos(z_student, z_teacher)), λ = 1 | does keeping CLAP's representation stop the forgetting (0.43 → 0.31)? |
| L4 | L2 + L3 | as above | combination |
| L5 | **Descriptions + families** | audio-text contrastive on Freesound descriptions (D) + supervised contrastive with positives = same family, different source (α = 0.5, τ = 0.1) + distillation (β = 1) | do words and families together beat D? |
| L6 | D alone in LODO (test D, unchanged) | - | is D's gain more than one phone? |
| L7 | **Frozen encoders, same probe** | logistic C = 0.1 balanced on mean vectors; CLAP, BEATs, **M2D**, **M2D-CLAP** (also read with its text), **Audio-JEPA** | does another pretraining transfer better? |
| L8 | Best of L7 adapted with the best recipe of L1-L5 | - | only if an L7 encoder beats CLAP on Public-6 by 0.05 |
| L9 | **Sound + vibration, modality dropout** | CLAP for sound, BEATs for vibration, shared head, each modality dropped with p = 0.5; HaTT (vibration only) added | does training with vibration improve the **sound-only** reading of the targets? Targets with sound only. |

L9 needs the raw vibration windows of Cluster, LMT108, LMT69, SENS3, TUM and HaTT (not on the hub today).

Order: L0, L1, L6 (baselines, ~1 day of GPU), then L2, L3, L4, L5, then L7, then L8 / L9.
Cost: about 10 min per fine-tuning on the A100, 30 runs per method (10 targets × 3 seeds), so about 5 h per method.

## 4. Pass marks

A method **works** if, against L0 on the same reading (transductive table first, inductive reported too):

| Criterion | Mark |
|---|---|
| Public-6 | ≥ 0.50 |
| Hard (Cluster, SENS3, TUM) | ≥ 0.40 |
| Worst target | ≥ 0.35 |
| Macro gain over L0 | ≥ +0.05, paired interval above 0 |
| Targets improved | ≥ 7 of 10 |

Per-target goals, for reading only (not decisions): Cluster ≥ 0.40, SENS3 ≥ 0.40, TUM ≥ 0.45, LMT108 ≥ 0.60,
LMT69 ≥ 0.65, Greatest Hits ≥ 0.55, Freesound ≥ 0.65, pilot ≥ 0.80, colleague ≥ 0.55, F ≥ 0.60.

## 5. Known limits, written before

- Three phones of 25-28 recordings: a per-phone change below about 0.2 is noise.
- The pilot is near its ceiling (0.81): "not worse" is the realistic goal there.
- Freesound labels are noisy (about half of 40 checked by hand are clean scrapes of the right family).
- The exploration of 2026-12-12 (16 variants on the 79 phone recordings, best 0.65) is not reused for any choice
  here; its notes are outside the repository.
