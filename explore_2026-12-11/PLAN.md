# Autonomous exploration on the new mixed dataset (asked by Léo, 2026-12-11)

Léo: "réveille-toi toutes les 30 min, checke, et essaie de nouvelles pistes à partir du nouveau dataset
(dropout, nouvelles architectures / mécanismes...)".

## Priority order at each wake-up
1. Main chain (freesound/run_all.sh, branch big-models). If a notebook ended: read outputs, report to Léo in French
   (score on phones + 95 % interval + pass/fail vs freesound/plan.md). Never change thresholds/data/settings.
2. Exploration jobs: check the running one, record its result in JOURNAL.md, launch the next pre-registered one.

## Rules for exploration (do not break)
- Separate from the branch: code + outputs in ~/hys-explore/ on the hub, mirrored in this folder on the VPS.
  Never write into ~/hear-you-scrape on the hub while the chain runs (only read its caches/data).
- Before anything: `kb search` (KB-first rule) and check H0–H80 / N1–N38 / RESULTS.md so we don't redo a tested idea.
- Pre-register each idea in JOURNAL.md BEFORE running: what, why, the reference it is compared with, pass mark.
- Choices (epochs, dropout rate, lr, architecture variant) are made ONLY on held-out surfaces (15 %) of the
  training sources. Phones (79 recordings) are scored once per pre-registered idea, at the end, never to pick.
- Default pass mark for an idea: >= reference + 0.05 on the phones (mean of 3 seeds) AND not worse than the
  reference on held-out surfaces. Report intervals (~±0.15 with 79 recordings) and say plainly pass/fail.
- GPU: the main chain has priority. While it runs, only light jobs (heads/probes on cached frozen vectors, small
  adapters), one at a time, and only if nvidia-smi shows < 20 GB used. Hub job RAM is 16 GB, /dev/shm counts:
  temp data in /tmp. Full fine-tunes only after the chain ends.
- No Freesound API calls (daily quota shared with the chain). No deletion on the hub or Drive without asking.
- Disk: keep the hub home under 40 GB.

## Candidate ideas (to be checked against the KB / past work first, then ordered)
- Dropout / stochastic depth / SpecAugment strength on the fine-tuned encoders (chosen on held-out surfaces).
- Attention pooling over windows instead of mean pooling.
- Source-balanced mixup across sources of the same family.
- Prototype / cosine-classifier head (less biased toward the big sources).
- Partial fine-tuning (last N blocks, LoRA) vs full fine-tuning.
- Ensembling BEATs + CLAP vectors (late fusion of probabilities).

## Consigne de Léo (2026-12-12 02:50)
"Si tu finis avant, tu continues avec de nouvelles idées." → Ne jamais laisser le GPU vide : quand la chaîne est
finie (et le commit/push fait), continuer les pistes d'exploration, y compris les fine-tunes complets, une à la fois,
toujours pré-enregistrées. Une piste finie = la suivante est lancée dans le même réveil.
Barre à battre sans étiquette : CLAP + texte sans entraînement, centré par téléphone = 0.58 (shared_clap).

## Pause (2026-12-12 10:30)
Plateau atteint (voir bilan dans JOURNAL.md). Ne plus lancer de nouvelle variante de score sur les 79 téléphones tant
que Léo n'a pas répondu ; les réveils se contentent de vérifier qu'aucun job ne tourne et restent brefs.

## Suite (2026-12-12)
Léo lance un benchmark leave-one-domain-out : plan dans ~/hear-you-scrape/big-models/lodo/plan.md (branche locale `lodo`).
Rien ne se lance avant (1) l'approbation du plan par Léo, (2) le redémarrage du serveur Jupyter (arrêté).
