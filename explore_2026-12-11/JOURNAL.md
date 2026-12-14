# Journal d'exploration (pré-enregistrement avant chaque run)

Contexte vérifié (KB + RESULTS.md) : déjà testés sans succès sur setup jamais vu : mixup, bruit, AdaBN, DANN, CORAL,
contrastif, model soup, augmentations + dégel progressif, arrêt précoce, lr bas, adaptation légère sur vecteurs gelés.
Jamais testés : pooling par attention sur les fenêtres (MIL), perte robuste au bruit d'étiquettes (les tags Freesound
sont bruités), fusion tardive texte CLAP + sonde. Le nouveau jeu = Freesound (4413 sons étiquetés, ~4x plus de
« surfaces » que tout le reste réuni).

## X1 — tête MIL à attention + dropout sur fenêtres CLAP gelées (pré-enregistré 2026-12-12 00:00)
- Quoi : vecteurs CLAP (laion/clap-htsat-unfused, gelé) par fenêtre de 0.5 s ; tête par fenêtre (512→256, GELU,
  dropout p) + attention à porte (gated attention MIL) sur les fenêtres d'un enregistrement → 4 familles.
  Entraînée sur les 6 jeux publics + Freesound (mêmes surfaces d'entraînement que la chaîne, split seed 0),
  chaque lot tire autant d'enregistrements de chaque paire source × famille.
- Choix (p ∈ {0.1, 0.3, 0.5}, pas parmi 250…3000) UNIQUEMENT sur les surfaces tenues à part (moyenne par source
  de la balanced accuracy). 3 graines.
- Référence : régression logistique C=0.1 class_weight=balanced sur la moyenne des vecteurs CLAP gelés, même
  données (comme la référence « frozen + logistic » de shared_beats).
- Seuil : X1 (moyenne des 3 graines) ≥ référence + 0.05 sur les téléphones ET pas pire sur les surfaces tenues à part.
- Téléphones lus une seule fois, à la fin.

## Incident chaîne principale (2026-12-12 00:10)
freesound.ipynb a planté (cellule 9, avant tout score) : cache/clap_vectors.npy absent du bundle. run_all.sh affiche
« exit 0 » quand même (le $? lit celui de `date`). Reconstruit à l'identique avec le code de new_setup.ipynb
(make_clap_vectors_cache.py). freesound.ipynb sera rejoué en fin de chaîne par run_all.sh. Aucun score vu.

### X1 résultat (2026-12-12 00:45) — ÉCHEC
Choisi sur surfaces tenues à part : dropout 0.5, 3000 pas. Tenues à part : X1 0.62 (0.60-0.64 selon graine) vs
référence logistique 0.39 → gros gain sur les sources connues.
Téléphones (79 enr.) : X1 0.44 (graines 0.40/0.45/0.45), intervalle [0.33-0.54] ; référence 0.46 [0.36-0.55].
Seuil (≥ réf + 0.05) : NON. Par téléphone : collègue 0.62 vs 0.42, F 0.54 vs 0.50, pilote 0.28 vs 0.50.
Lecture : encore le même motif — mieux sur les sources vues, rien sur un appareil jamais vu.

## X2 — centrage par appareil des vecteurs CLAP avant la sonde (pré-enregistré 2026-12-12 00:50)
- Pourquoi : le seul geste qui a aidé sans étiquette est le centrage des vecteurs CLAP sur le nouveau setup (texte
  CLAP 0.43). Jamais testé avec une sonde apprise sur toutes les sources + Freesound.
- Quoi : moyenne des vecteurs CLAP gelés par enregistrement ; on retire la moyenne de chaque source (calculée sur
  tous ses enregistrements, sans étiquette) ; chaque téléphone est centré par sa propre moyenne ; normalisation L2 ;
  régression logistique class_weight=balanced. C ∈ {0.01, 0.1, 1, 10} choisi sur les surfaces tenues à part
  (centrées par la moyenne de leur source).
- Référence : même sonde sans centrage, C=0.1 (= référence X1 : téléphones 0.46, tenues à part 0.39).
- Seuil : ≥ 0.46 + 0.05 = 0.51 sur les téléphones ET tenues à part ≥ 0.39.

### X2 résultat (2026-12-12 01:10) — PASSE (de justesse, intervalle large)
C choisi sur tenues à part = 1 (0.50/0.53/0.54/0.53 pour C=0.01/0.1/1/10). Tenues à part 0.54 vs réf 0.39.
Téléphones : X2 0.56 [0.46-0.67] vs réf 0.46 [0.36-0.55] → +0.11, seuil 0.51 passé.
Par téléphone : collègue (G) 0.60, pilote 0.74, F 0.29 (F échoue). Intervalles qui se chevauchent : à confirmer.

## X3 — ablation : X2 sans Freesound à l'entraînement (pré-enregistré 2026-12-12 01:12)
- Question : le gain de X2 vient-il de Freesound ou du centrage seul ?
- Même code que X2, sources d'entraînement = 6 jeux publics seulement ; C choisi de la même façon sur les surfaces
  tenues à part des 6 jeux publics (sans les sons Freesound tenus à part).
- Lecture pré-écrite : Freesound « compte » si X2 − X3 ≥ +0.05 sur les téléphones. Sinon le gain vient du centrage.

### X3 résultat (2026-12-12 01:40)
Sans Freesound, centré : C=10 choisi ; tenues à part 0.52 ; téléphones 0.51 [0.41-0.61] (G 0.63, F 0.48, pilote 0.54).
Sonde non centrée sans Freesound : 0.50 [0.42-0.58] (contre 0.46 avec Freesound !).
X2 − X3 = +0.052 → selon la règle écrite, Freesound « compte », mais tout juste au seuil, et seulement une fois centré :
sans centrage, ajouter Freesound fait baisser (0.50 → 0.46). Le centrage seul n'apporte presque rien sans Freesound
(0.50 → 0.51). C'est la combinaison qui aide. Intervalles larges.

## X4 — tête MIL à attention (X1) sur fenêtres CLAP centrées par appareil (pré-enregistré 2026-12-12 01:45)
- Quoi : code de X1, mais chaque vecteur de fenêtre est centré par la moyenne des fenêtres de son appareil/source
  (sans étiquette) puis renormalisé L2. Entraînement 6 publics + Freesound. Dropout et pas choisis sur tenues à part.
- Référence : X2 (téléphones 0.56, tenues à part 0.54).
- Seuil : ≥ 0.61 sur les téléphones (moyenne 3 graines) ET tenues à part ≥ 0.54.

### X4 résultat (2026-12-12 02:10) — ÉCHEC
Choisi : dropout 0.5, 1250 pas. Tenues à part 0.61 (≥ 0.54). Téléphones 0.56 (graines 0.53/0.56/0.58) [0.44-0.66].
Seuil 0.61 : NON. La tête à attention n'ajoute rien au centrage. (Sa référence interne, logistique C=0.1 sur
moyennes de fenêtres centrées, fait 0.58 [0.48-0.69] : non pré-enregistré, juste noté ; même famille que X2.)

## X5 — fusion texte CLAP centré (sans entraînement) + sonde X2 (pré-enregistré 2026-12-12 02:12)
- Quoi : probabilités = w · softmax(cos(vecteur centré, prompts texte de new_setup)/0.05) + (1−w) · sonde X2.
  w ∈ {0, 0.25, 0.5, 0.75, 1} choisi sur les surfaces tenues à part (centrées par leur source).
- Référence : X2 (0.56). Seuil : ≥ 0.61 sur téléphones ET tenues à part ≥ 0.54.

### X5 résultat (2026-12-12 02:40) — ÉCHEC
w choisi = 0 (le texte n'aide pas sur les tenues à part : 0.54/0.54/0.51/0.47/0.42) → identique à X2, 0.56.

### Chaîne principale (lu 2026-12-12 02:40)
- A (shared_beats) : shared 0.45 [0.33-0.55], plain 0.45 ; frozen BEATs + logistique 0.40 → NON (≥ 0.55 requis).
- B : 2 enr./famille, fine-tuné shared 0.81 vs frozen 0.76 → OUI (+0.05).
- C (shared_clap) : 0.56 (graines 0.55/0.55/0.59) [0.45-0.65 graine 0] vs all_public 0.39 → OUI. MAIS CLAP + texte
  sans entraînement, centré par téléphone, fait 0.58 [0.48-0.68] dans ce même notebook.
- Incohérence repérée : shared_beats lit « CLAP + texte » en centrant les 3 téléphones ENSEMBLE (0.39) ;
  shared_clap centre CHAQUE téléphone (0.58), comme new_setup. Le centrage par appareil est ce qui compte (cf. X2).
- Conséquence pour l'exploration : X2 (0.56) n'est PAS meilleur que CLAP + texte sans entraînement centré par
  téléphone (0.58). La vraie barre à battre sans étiquette est 0.58.

## X6 — sonde centrée par appareil sur les vecteurs du CLAP fine-tuné shared_clap (pré-enregistré 02:45)
- Quoi : pour chaque graine (seed_0/1/2.pt de shared_clap), vecteurs de fenêtres, moyenne par enregistrement,
  centrage par appareil/source, L2, logistique balanced ; C ∈ {0.01,0.1,1,10} choisi sur tenues à part.
- Référence : CLAP + texte sans entraînement centré par téléphone = 0.58 (meilleur chiffre sans étiquette).
- Seuil : moyenne des 3 graines ≥ 0.63 sur les téléphones.

### Chaîne principale (lu 2026-12-12 03:40)
- D (clap_descriptions) : CLAP entraîné avec les mots Freesound (9083 sons, aucune étiquette de famille) :
  0.62 (graines 0.61/0.62/0.63) [0.50-0.70 graine 0] vs CLAP avant 0.58 [0.48-0.68] → gain +0.04 < +0.05 → NON.
  Meilleur chiffre sans étiquette à ce jour, mais pas significatif. Nouvelle barre sans étiquette : 0.62.
- freesound.ipynb relancé à 22:20 (heure du hub).

### Chaîne principale finie (2026-12-12 04:10) — commit f0af1b8 poussé sur big-models
Test 1 0.61 [0.59-0.63] OUI ; test 2 +0.04 NON ; E −0.02 NON ; A 0.45 NON ; B 0.81 vs 0.76 OUI ; C 0.56 OUI
(< CLAP sans entraînement 0.58) ; D 0.62 [0.50-0.70] NON (+0.04).

## X7 — sonde centrée par appareil sur les vecteurs du CLAP « mots Freesound » (D) (pré-enregistré 04:15)
- Quoi : recette X6 (moyenne par enregistrement, centrage par appareil/source, L2, logistique, C choisi sur
  tenues à part) sur les vecteurs des 3 graines de models/clap_descriptions.
- Référence : D lu avec le texte = 0.62. Seuil : moyenne des 3 graines ≥ 0.67 sur les téléphones.
- Lancé automatiquement à la fin de X6.

### X6 résultat (2026-12-12 04:40) — ÉCHEC
CLAP fine-tuné (C) + sonde centrée : graines 0.57 [0.46-0.67] / 0.60 [0.51-0.70] / 0.60 [0.49-0.70], moyenne 0.59 < 0.63.
Tenues à part 0.69-0.72. Mieux que la lecture texte de C (0.56) mais pas que D (0.62).

## X8 — test D avec des lots contrastifs de 64 au lieu de 16 (pré-enregistré 2026-12-12 04:50)
- Pourquoi : D (0.62) est le meilleur sans étiquette ; un apprentissage contrastif à 16 paires par lot est très
  pauvre en négatifs (KB : CLIP/CLAP utilisent des lots de centaines). Seul changement : batch 16 → 64.
- Tout le reste identique à clap_descriptions.ipynb : 3000 pas, lr 1e-5, checkpoint choisi sur les surfaces tenues
  à part des 6 jeux publics (lecture texte), 3 graines, lecture texte centrée par téléphone.
- Référence : D = 0.62. Seuil : moyenne des 3 graines ≥ 0.67 sur les téléphones.
- Lancé automatiquement après X7.

### X7 résultat (2026-12-12 05:10) — ÉCHEC, mais meilleur chiffre sans étiquette
CLAP « mots Freesound » (D) + sonde centrée par appareil (C=10 choisi) : graines 0.62 [0.52-0.73] / 0.67 [0.57-0.76] /
0.65 [0.55-0.75] ; moyenne 0.646 < 0.67. Tenues à part 0.57. Par téléphone (moy.) : collègue ~0.70, pilote ~0.82, F ~0.46.
+0.03 sur D lu avec le texte (0.62), +0.07 sur CLAP sans entraînement (0.58). F reste le téléphone difficile.

## X9 — D + perte famille de C, à poids égal (pré-enregistré 2026-12-12 06:45)
- Pourquoi : D (mots Freesound) protège CLAP ; C (familles sur le mélange) lui apprend la tâche mais seul fait 0.56.
  Les deux ensemble : chaque pas = contrastif son↔description (16 sons Freesound) + entropie croisée famille avec les
  prompts texte et biais par source (16 fenêtres du mélange, autant par source × famille). Tout le reste comme D
  (lr 1e-5, 3000 pas, checkpoint choisi sur tenues à part, 3 graines, lecture texte centrée par téléphone).
- Référence : D = 0.62. Seuil : moyenne des 3 graines ≥ 0.67.
- Lancé automatiquement après X8.

### X8 résultat (2026-12-12 07:10) — ÉCHEC
Lots de 64 : graines 0.61 / 0.63 / 0.65, moyenne 0.63 [0.51-0.70 graine 0] < 0.67. Identique à D (0.62) : la taille
du lot n'est pas le frein. Tenues à part inchangées (~0.45).

### X9 résultat (2026-12-12 07:40) — ÉCHEC
D + perte famille : graines 0.62 / 0.64 / 0.59, moyenne 0.61 [0.53-0.71 graine 0] < 0.67. Tenues à part ~0.63
(contre 0.45 pour D) : encore le motif « mieux sur le connu, pas sur les téléphones ».
Bilan sans étiquette : tout plafonne entre 0.58 et 0.65 (X7 meilleur, 0.65).

## X10 — protocole B (2 enr. étiquetés par famille de chaque téléphone) avec des vecteurs CLAP (pré-enregistré 07:45)
- Quoi : exactement two_per_family() de shared_beats.ipynb (même tirage, graine 0, 50 tirages, logistique C=1,
  objets différents quand ≥ 3 objets par famille), sur les moyennes par enregistrement de :
  (i) CLAP gelé, (ii) CLAP « mots Freesound » (D), 3 graines, (iii) CLAP fine-tuné C, 3 graines. Aucun choix de réglage.
- Référence : B = BEATs fine-tuné shared 0.81 (BEATs gelé 0.76).
- Seuil : D (moyenne des graines, moyenne des 3 téléphones) ≥ 0.86.

### X10 résultat (2026-12-12 07:50) — ÉCHEC
Protocole B : CLAP gelé 0.66, CLAP D 0.72 (graines 0.73/0.72/0.72), CLAP C 0.75 ; BEATs fine-tuné 0.81, gelé 0.76.
Avec quelques étiquettes, BEATs reste meilleur que CLAP. Par téléphone, D : collègue 0.76, F 0.54, pilote 0.86.

## X11 — protocole B sur [BEATs fine-tuné shared ⊕ CLAP fine-tuné C] (pré-enregistré 07:55)
- Quoi : vecteurs par enregistrement des deux modèles (même graine s ∈ {0,1,2}), chacun standardisé (moyenne 0,
  écart-type 1 par dimension, calculé sur toutes les fenêtres du téléphone, sans étiquette) puis concaténés ;
  two_per_family() identique (C=1, 50 tirages, graine 0). Aucun réglage choisi.
- Référence : BEATs fine-tuné shared seul = 0.81. Seuil : moyenne des graines ≥ 0.86.

### X11 résultat (2026-12-12 08:10) — ÉCHEC
[BEATs shared ⊕ CLAP C] : 0.82 (collègue 0.80, F 0.68, pilote 0.98) vs BEATs seul 0.81 (contrôle reproduit).
Seuil 0.86 : NON. Seul effet : F 0.62 → 0.68.

## X12 — BEATs entraîné sur les mots Freesound (D avec BEATs comme encodeur) (pré-enregistré 2026-12-12 08:20)
- Pourquoi : avec quelques étiquettes BEATs > CLAP (0.81 vs 0.75) ; sans étiquette, les mots Freesound sont ce qui
  marche le mieux (D). BEATs n'a pas de côté texte : on l'entraîne (tout BEATs + projection linéaire 768→512) à
  rapprocher chaque son Freesound du vecteur texte CLAP (gelé) de sa propre description. Même boucle que D
  (16 sons/lot, 3000 pas, lr 1e-5 encodeur, 1e-3 projection, checkpoint choisi sur tenues à part lues avec les prompts).
- Deux lectures, 3 graines : (a) sans étiquette, prompts texte, centré par téléphone ; seuil ≥ 0.67 (D 0.62, X7 0.65) ;
  (b) protocole B sur les vecteurs BEATs (768) ; seuil ≥ 0.86 (B 0.81).

### X12 résultat (2026-12-12 08:40) — ÉCHEC des deux lectures
Sans étiquette : 0.57 [0.46-0.67] / 0.55 / 0.54, moyenne 0.55 < 0.67. Protocole B : 0.78 / 0.79 / 0.78, moyenne 0.78 < 0.86
(moins que BEATs fine-tuné shared 0.81, un peu plus que BEATs gelé 0.76). Tenues à part ≤ 0.45.

## X13 — D avec LoRA au lieu d'un fine-tune complet (pré-enregistré 08:45)
- Pourquoi : tout fine-tune complet abîme une partie de ce que CLAP sait (KB : LoRA oublie moins). Jamais essayé
  avec les mots Freesound.
- Quoi : code de D, mais encodeur audio CLAP gelé + LoRA (r=8, alpha=16, dropout 0.1) sur query/key/value de
  l'encodeur audio + projection audio entraînable ; lr 1e-4 (fixé d'avance), 16 sons/lot, 3000 pas, checkpoint
  choisi sur tenues à part, 3 graines, lecture texte centrée par téléphone.
- Référence : D = 0.62. Seuil : moyenne des 3 graines ≥ 0.67.

### X13 résultat (2026-12-12 09:10) — ÉCHEC
D avec LoRA : graines 0.65 [0.56-0.74] / 0.62 / 0.65, moyenne 0.64 < 0.67 (D complet 0.62, avant 0.58).
LoRA ≈ fine-tune complet. Tenues à part ~0.43-0.47.

## X14 — « prompts » appris des descriptions Freesound étiquetées (sans entraînement) (pré-enregistré 09:15)
- Quoi : vecteur texte de chaque famille = moyenne normalisée des vecteurs texte CLAP (gelé) des 4413 sons Freesound
  étiquetés de cette famille (nom + tags + description, même format que D), au lieu des phrases écrites à la main.
  Lecture comme d'habitude : moyenne par enregistrement, centrage par téléphone, cosinus centré, argmax.
  Appliqué aux vecteurs audio de (i) CLAP d'origine, (ii) D (3 graines). Aucun réglage.
- Référence : D lu avec les phrases à la main = 0.62 ; CLAP d'origine = 0.58.
- Seuil : D + prompts appris (moyenne des 3 graines) ≥ 0.67. Rapporté aussi sur tenues à part (6 jeux publics).

### X14 résultat (2026-12-12 09:40) — ÉCHEC
Prompts appris des descriptions : sur D 0.64 / 0.61 / 0.66, moyenne 0.64 [0.54-0.73 graine 0] < 0.67. Sur CLAP d'origine
0.49 (pire que les phrases à la main, 0.58). Effet notable : F monte à 0.59-0.69 avec D (0.46 avec X7), le pilote baisse.

## X15 — recette D avec un CLAP plus gros (laion/larger_clap_general) (pré-enregistré 09:45)
- Pourquoi : toutes les variantes sur clap-htsat-unfused plafonnent à 0.62-0.65 ; changer d'encodeur est un axe neuf
  pour la recette D (les autres encodeurs n'ont été testés qu'en sonde gelée, sans Freesound).
- Quoi : clap_descriptions.ipynb à l'identique, seul le nom du modèle change. Rapporte aussi ce modèle sans entraînement.
- Référence : D = 0.62. Seuil : moyenne des 3 graines ≥ 0.67.
- Note : retélécharge larger_clap_general (~1.5 Go, cache HF supprimé hier ; le hub est à ~20 Go / 50).

### X15 résultat (2026-12-12 10:10) — ÉCHEC
larger_clap_general : sans entraînement 0.53 [0.43-0.64] ; avec la recette D 0.62 / 0.63 / 0.62, moyenne 0.62 [0.53-0.71]
< 0.67. Gain de l'entraînement +0.09 mais même plafond que D (0.62).

## X16 — plus proches voisins parmi les sons Freesound étiquetés, dans l'espace de D (pré-enregistré 10:15)
- Quoi : vecteurs D (3 graines, cache) moyennés par enregistrement, centrés par appareil (Freesound centré par sa propre
  moyenne), L2. Chaque enregistrement prend le vote (pondéré par le cosinus) de ses k plus proches sons Freesound
  étiquetés, chaque famille pesée par 1/effectif (familles déséquilibrées). k ∈ {5, 15, 50, 150} choisi sur les
  surfaces tenues à part des 6 jeux publics.
- Référence : X7 = 0.65 (meilleur sans étiquette). Seuil : moyenne des 3 graines ≥ 0.67.

### X16 résultat (2026-12-12 10:25) — ÉCHEC
kNN sur Freesound étiqueté (espace D) : moyenne 0.64 (graine 2 : 0.63 [0.54-0.72], k=150 choisi) < 0.67.

## Bilan après 16 pistes (2026-12-12 10:30)
Sans étiquette, TOUT plafonne à 0.62-0.65 sur les téléphones (D 0.62, X7 0.65, X8 0.63, X9 0.61, X13 0.64, X14 0.64,
X15 0.62, X16 0.64), contre 0.58 sans entraînement. Avec 2 étiquettes/famille : 0.81-0.82 (BEATs), CLAP moins bon.
Avec 79 enregistrements (±0.10) et 16 lectures, continuer les variantes revient à chercher dans le bruit (le meilleur
de 16 est gonflé). Je m'arrête sur les variantes de score et je demande à Léo la suite (nouveaux enregistrements pour
un test verrouillé de X7/D, ou autre axe).
