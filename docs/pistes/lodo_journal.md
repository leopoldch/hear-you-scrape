# Journal LODO (plan : big-models/lodo/plan.md, enregistré commit d26b1b9, branche lodo)

- 2026-12-12 15:00 (UTC) : hub redémarré (H100 NVL). Dépôt du hub passé sur `lodo` ; les sorties du run big-models
  sont gardées dans `git stash@{0}` (identiques au commit f0af1b8). Code : lodo/lodo.py (L0-L5). Smoke test lancé
  (40 pas, SENS3, results/lodo_smoke — pas un résultat).
- À écrire ensuite : L6 (D en LODO), L7 (encodeurs gelés : CLAP, BEATs, M2D, M2D-CLAP, Audio-JEPA), L8, L9 (données de
  vibration à obtenir).
- 15:20 : smoke OK pour L0-L5 (L0 SENS3 transductif 0.31 = ancien 0.316 : la référence se reproduit). Commit e8db5fc
  poussé, hub synchronisé (copie uploadée rangée dans ~/hys-explore/lodo_uploaded_copy.py). Run principal lancé :
  `lodo/lodo.py L0 L1 L2 L3 L4 L5` (pid dans logs/lodo_main.pid, log logs/lodo_main.log).
- Encodeurs L7 : M2D (v0.1.0 m2d_vit_base-80x608p16x16-221006-mr7) et M2D-CLAP 2025
  (v0.5.0 m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025, texte via encode_clap_text, BERT téléchargé de HF) via
  examples/portable_m2d.py, 16 kHz ; 0.5 s non documenté (à vérifier). Audio-JEPA : poids annoncés sur
  huggingface.co/ltuncay/Audio-JEPA, pas d'API d'inférence documentée → à vérifier, peut être abandonné (le dire).
- 16:15 : L0 fini (référence). Transductif : Macro 0.502, Hard 0.294, Public-6 0.426, Worst 0.234 (Cluster).
  Inductif : Macro 0.423, Hard 0.295, Public-6 0.392, Worst 0.225 ; pilote inductif 0.25 (tout dans une famille :
  le centrage par les sources d'entraînement ne convient pas à ce téléphone). lodo/summary.py ajouté (commit poussé).
  L1 en cours (~10 min par run, ~5 h par méthode).
- 16:45 : L6 écrit (D entraîné une fois par graine, checkpoint choisi par cible ; Freesound cible = L0, noté), smoke
  OK, commit poussé, lancé EN PARALLÈLE de la file L1-L5 (logs/lodo_l6.log). Reste à écrire : L7 (encodeurs gelés).
- 17:50 : poids M2D / M2D-CLAP / Audio-JEPA téléchargés dans ~/hys-models (3,7 Go, zips inclus). lodo/frozen.py
  (L7) écrit, pas encore commité. Smoke L7 → OOM : le GPU n'a que 10,75 Go (L1 + L6 en prennent ~9). L7 mis en
  file (logs/queue_l7.sh) : attend la fin de L6, smoke, puis run complet si smoke OK.
- 18:45 : L6 fini → NON PASSÉ. Transductif : Macro 0.523 (+0.022 [-0.014, 0.052]), Hard 0.314, Public-6 0.435,
  Worst 0.231 (SENS3), 5/10 améliorées. Inductif : Macro 0.474 (+0.050 [0.014, 0.080]), Hard 0.312, Public-6 0.423,
  Worst 0.26, 7/10 améliorées — le gain Macro et le compte passent, mais Public-6/Hard/Worst très loin.
  Gains : Cluster +0.15 (trans), collègue +0.14, F +0.06/+0.11, pilote inductif 0.25→0.43 ; SENS3 baisse (trans −0.08).
  Smoke L7 : 2e échec (M2D-CLAP audio_proj veut flat_features=True ; Config par défaut partagé) → corrigé, relancé.
- 19:15 : Audio-JEPA : le JEPA.ckpt cloné n'était qu'un pointeur LFS (renommé .lfs_pointer), vrai fichier (728 Mo)
  téléchargé. Smoke L7 OK pour les 5 encodeurs (+ M2D-CLAP texte). frozen.py commité/poussé ; run L7 complet lancé
  (logs/lodo_l7.log). L1 : 15/30.
- 20:20 : L7 partiel (sonde logistique sur encodeurs gelés) : CLAP Macro 0.438 trans / 0.381 ind, BEATs 0.394/0.353,
  M2D 0.417/0.383. Tous < L0 (texte, 0.502/0.423) ; Public-6 0.32-0.35. La sonde apprise sur les autres sources
  généralise moins bien que la lecture par le texte. M2D ne bat pas CLAP sur Public-6 (0.325 vs 0.352) : pas de L8
  pour M2D. Restent M2D-CLAP (probe + texte) et Audio-JEPA.
- 22:45 : L1 fini → NON PASSÉ. Trans : Macro 0.477 (−0.024 [−0.065, 0.014]), Hard 0.301, Public-6 0.393, Worst 0.225,
  3/10 améliorées. Ind : Macro 0.428 (+0.004 [−0.032, 0.048]), Hard 0.313, Public-6 0.368, 4/10.
  Le fine-tune sans la cible fait perdre sur LMT/GH/Freesound/F, gagne sur TUM (+0.07), pilote (0.81→0.89 ; ind 0.25→0.52),
  collègue (+0.08). L2 (GroupDRO) démarré automatiquement dans la file.
- 23:50 : L7 fini → aucun encodeur ne passe. Trans Macro/Public-6 : CLAP probe 0.438/0.352, BEATs 0.394/0.323,
  M2D 0.417/0.325, M2D-CLAP probe 0.430/0.380, M2D-CLAP texte 0.502/0.415 (= L0 en Macro, gain 0.000 [−0.04, 0.04] ;
  ind 0.444, +0.021), Audio-JEPA 0.366/0.314. Seuil L8 (battre CLAP sur Public-6 de 0.05 → ≥ 0.402 avec la sonde,
  comparaison sonde-à-sonde) : M2D-CLAP probe 0.380 → NON ; aucun encodeur → L8 n'est pas lancé.
  NB : comparaison sonde-à-sonde (CLAP probe 0.352) ; contre L0 (0.426) aucun ne passe non plus.
- 00:10 : GPU libre après L7 → L5 lancé en parallèle de la file (logs/lodo_l5.log) ; la file sautera les cibles L5 déjà faites.
- 00:40 : L5 parallèle → OOM (le professeur gelé + l'élève ≈ 6 Go, la file en prend 4.5 ; GPU 10.75 Go). Rien écrit ; la file principale est intacte (L2 12/30). Je ne le relance pas en parallèle : L5 tournera dans la file. Méthodes avec distillation (L3-L5) = à lancer seules.
- 04:15 : L2 (GroupDRO) fini → NON PASSÉ. Trans : Macro 0.502 (0.000 [−0.041, 0.043]), Hard 0.324, Public-6 0.418,
  Worst 0.231, 4/10. Ind : Macro 0.439 (+0.016 [−0.03, 0.068]), Hard 0.328, Public-6 0.379, 5/10.
  Mieux que L1 partout (Macro +0.025) : TUM 0.46 (+0.12 vs L0), pilote 0.93 (ind 0.68), LMT108 récupéré ;
  Freesound/GH/LMT69 toujours sous L0. L3 en cours.
- 10:45 : L3 (distillation λ=1) fini → NON PASSÉ. Trans : Macro 0.481 (−0.021 [−0.057, 0.015]), Hard 0.315,
  Public-6 0.400, Worst 0.235, 4/10. Ind : Macro 0.450 (+0.026 [−0.012, 0.074]), Hard 0.342, Public-6 0.393, 5/10.
  Meilleur inductif jusqu'ici (avec L6 0.474) mais pas au-dessus du seuil. L4 en cours.
- 15:40 : hub injoignable (403 sur l'API kernels, comme le 11/12 : serveur Jupyter arrêté — limite de durée de session probable). L4 était à 20/30. À la reprise : relancer 'lodo/lodo.py L4 L5' (reprenable), vérifier GPU.
- 17:30 : hub relancé par Léo, H100 NVL complète (95 Go). L4 22/30 → relancé (logs/lodo_l4.log), L5 lancé en parallèle (logs/lodo_l5.log).
- 17:40 : L9 bloqué sur les données : ni les jeux bruts ni les caches de vibration ne sont sur le hub, et le Drive
  (rclone drive.file) ne voit que snoopy_up. data.ipynb écrit sur le PC de Léo : cache/windows_two_setups.npz,
  cache/windows_sens3.npz, cache/windows_{tum,lmt69,hatt...}.npz (fenêtres son + vibration) et
  cache/vibration_vectors.npz (BEATs des vibrations, HaTT compris). Demandé à Léo de les envoyer (to_hub.py).
- 17:45 : erreur de ma part : la H100 est en MIG, notre tranche = 11 Go (nvidia-smi affiche 95 Go au total). L5 parallèle → OOM à nouveau (rien écrit). L5 mis en file après L4 (logs/queue_l5.sh). Une méthode à la fois.
- 19:55 : L4 (GroupDRO + distillation) fini → NON PASSÉ. Trans : Macro 0.483 (−0.019 [−0.059, 0.020]), Hard 0.308,
  Public-6 0.424, Worst 0.213, 4/10. Ind : Macro 0.447 (+0.024 [−0.019, 0.070]), Hard 0.341, Public-6 0.399, 5/10.
  Pas mieux que L2 ou L3 seuls. L5 en cours (lancé 13:21 heure hub).
- 05:20 (14/12) : L5 (descriptions + SupCon + distillation) fini → NON PASSÉ, mais meilleur transductif du banc :
  Macro 0.528 (+0.026 [−0.006, 0.057]), Hard 0.333, Public-6 0.447, Worst 0.279 (SENS3), 4/10 améliorées.
  Ind : Macro 0.443 (+0.020 [−0.003, 0.041]), Hard 0.308, Public-6 0.409, 5/10.
  Cluster 0.38 (comme L6), LMT108 0.59 (meilleur), collègue 0.61. File L0-L7 terminée ; L8 non déclenché ;
  L9 attend les caches vibration. GPU libre.
- 11:10 (14/12, heure Paris) — PRÉ-ENREGISTREMENT T1-T4 (astuces sans entraînement, demandées par Léo : « astuces pour
  généraliser sans autre entraînement »). Code : lodo/tricks.py. Aucun réglage sur la cible.
  Vecteurs : ceux en cache du banc (L0 = CLAP d'origine ; L5 = meilleur modèle, 3 graines). Lecture = celle de L0
  (cosinus aux phrases, moins le cosinus moyen, familles présentes).
  - T1 : centrage par la cible + retrait des k premières composantes principales de la cible (k ∈ {0,1,2,4,8,16}).
  - T2 : EM gaussien ancré au texte (version simple TransCLIP/StatA) : départ = softmax(cos centré / τ),
    20 itérations, moyennes par famille, variance commune, prior uniforme, poids du texte λ. τ ∈ {0.01,0.03,0.1},
    λ ∈ {0.5,1,2}.
  - T3 : LEACE « montage » : blanchiment sur les 9 sources, retrait de l'espace des moyennes par source, appliqué à la
    cible, puis lecture transductive. Seulement sur L0 (vecteurs des sources de L5 non gardés).
  - T4 : T1 puis T2.
  - Réglages : pour chaque cible, ceux qui maximisent la moyenne sur les 9 autres jeux (chacun lu comme une cible,
    vecteurs L0), puis appliqués tels quels à la cible (et à L5).
  - Diagnostic D1 (pas de seuil) : angles principaux entre les sous-espaces LDA famille de chaque jeu.
  - Lecture inductive non concernée (copie de la base) ; on ne rapporte que le transductif.
  - Seuils = ceux du plan (summary.py, « passed ») ; seuil « utile » secondaire : gain Macro ≥ +0.03 avec borne
    basse > 0 contre la base (L0 pour T*_L0, L5 pour T*_L5).
- 11:25 (14/12) — T1-T4 finis → AUCUN NE PASSE, aucun « utile ». (results/lodo/summary_tricks.csv, log logs/lodo_tricks.log)
  Vérif : T1 k=0 reproduit L0 exactement (assert OK).
  - T1 : k = 0 choisi pour les 10 cibles (retirer des composantes fait perdre sur les autres jeux) → = base.
  - T2 (EM) : L0 0.502 → 0.479 (−0.022 [−0.055, 0.008]) ; L5 0.528 → 0.526. Monte collègue (0.45→0.56 / 0.61→0.66),
    pilote L5 0.96, F L5 0.64, mais casse LMT108 (L0 0.53→0.34), TUM, Cluster. Hard L0 0.29→0.25.
  - T3 (LEACE source) : 0.467 (−0.035 [−0.073, 0.002]) ; seul TUM monte (0.34→0.42).
  - T4 = T2 (k = 0 choisi).
  - D1 : cos du 1er angle principal entre sous-espaces LDA famille (32 d) : 0.19-0.74, moyenne ≈ 0.45, hasard 0.44.
    → les directions famille ne sont PAS partagées (sauf Greatest Hits–Freesound 0.74, LMT108–Freesound 0.65).
    C'est la preuve directe du plafond : sans direction commune, aucune astuce post-hoc ne peut aligner.
- 12:20 (14/12, heure Paris) — file de Léo : ~/hear-you-scrape/PISTES_LEO_2026-12-14.md (ordre B → P/2 → 3 → 1 → 6 → 4 → 5).
  Vérifications dans le code (toutes VRAIES) : fenêtre de 0,5 s répétée ×20 (lodo.py sound_vectors, repeat(1, 20)) ;
  chaque fenêtre normalisée (data.ipynb add() et same_level) ; .head(12) par surface pour LMT108, Cluster, SENS3
  (from_selected) ; coupe Cluster touchdown + 0.2 / end − 0.15 ; read() limité aux familles présentes.
  B1 VRAI et plus fort qu'annoncé : split_for met en validation 100 % des fenêtres de Phone F (1 surface / famille)
  et ~85 % de Phone pilot (3 familles sur 4) dès qu'ils sont sources → ces téléphones n'ont presque jamais servi à
  l'entraînement de L1-L5.
  Commits : 7b14811 (résultats L0-L7, T1-T4, D1 + tricks.py, sans les vecteurs), aebc607 (option B1). Hub synchronisé.
- 12:25 — PRÉ-ENREGISTREMENT B.
  - B1 → L5b : L5 à l'identique (réglages du plan), split qui ne met en validation que les cases (source × famille)
    à ≥ 2 surfaces. 10 cibles × 3 graines. Seuils du plan contre L0 ; on rapporte aussi L5b − L5 (apparié).
  - B2 → lecture « 4 sorties » (argmax sur les 4 familles même si la cible n'en a que 3) :
    transductive pour toutes les méthodes qui ont gardé les vecteurs de la cible (L0-L6, à partir des
    *_vectors.csv.gz) ; inductive pour L0 seulement (les sources des runs entraînés ne sont pas gardées) ;
    L7 sondes : on refait la sonde (CPU, vecteurs en cache) avec 4 sorties. Seule TUM a 3 familles, donc seule TUM
    peut changer. Aucun seuil changé ; publié comme lecture stricte k = 0.
- 13:10 (14/12) — B2 fini (lodo/read4.py, commit 974c993). Vérif : notre lecture reproduit les réponses enregistrées
  (≥ 99,5 % partout), et la référence inductive de L0 reconstruite redonne 100 % des réponses TUM.
  TUM à 4 sorties (le textile devient possible) baisse partout :
  L0 trans 0.339 → 0.296, ind 0.403 → 0.112 (presque tout part en textile) ; L1-L4 trans ~0.41-0.46 → ~0.31-0.32 ;
  L5 0.338 → 0.234 ; L6 0.329 → 0.279 ; L7_m2d_clap sonde 0.495 → 0.400.
  Lecture stricte k = 0, Macro trans : L0 0.498, L5 0.517, L6 0.518 ; aucun ne passe (seuils inchangés).
  À partir de maintenant, on publie les deux lectures (familles présentes, puis 4 sorties).
- 13:15 — L5b : smoke OK, run complet lancé (logs/lodo_l5b.log, ~10 h).
- 13:20 — Données brutes pour P, 2, 1 et 3 : absentes du hub. /tmp du hub = 4 Go seulement.
  LMT108 (3,3 Go, lecture à distance possible), SENS3 (~30 Go de glissement, lecture à distance par plages),
  TUM et LMT69 (lecture à distance) : scripts existants dans ~/ift7030-lacha/auto_2026-11-11/scripts/prep_*.py.
  Cluster : figshare renvoie 403 au hub comme au VPS → il faut le PC de Léo (data/cluster).
- 13:30 — prep_tum.py relancé (lecture FTP à distance → /tmp/hys/prep/tum, sons + taps + physique, instances 1-2) pour les pistes 1 et 3 (CPU). Log logs/prep_tum.log.
- 14:10 (14/12) — PRÉ-ENREGISTREMENT piste 3 (bicohérence), code lodo/bicoherence.py (CPU, en parallèle de L5b).
  Entrée : les fenêtres de 0,5 s à 16 kHz en cache (les mêmes que tout le banc). Segments de 512, 50 %, Hann.
  f1, f2 parmi 32 bins FFT log-espacés de 62,5 Hz à 4 kHz, f1 ≤ f2 (528 paires : le triangle réduit à 32 × 32
  bandes log, un bin par bande). b² = |Σ X1X2X3*|² / (Σ|X1X2|² Σ|X3|²), sommes sur tous les segments de
  l'enregistrement. Caractéristique = log(b² + 1e-12).
  Contrôles d'abord (200 enregistrements sources hors Freesound, graine 0) :
  (1) 20 filtres linéaires connus = la partie linéaire de capture() de synthetic.ipynb (filtres de capteur + courbe
      d'égalisation à 12 points ; ni gain automatique, ni porte, ni bruit, ni rééchantillonnage, qui ne sont pas
      linéaires) : corrélation moyenne de log b² filtré / original > 0,95, sinon l'implémentation est fausse → stop ;
  (2) phases randomisées (même spectre d'amplitude par fenêtre) : b² moyen < 0,2 × l'original, sinon stop.
  Lecture si les deux contrôles passent : (a) sonde commune (logistique C = 0,1, équilibrée, standardisée) ET SVM
  linéaire C = 1 équilibré (section 3a), inductif + transductif (centrage par jeu), familles présentes + 4 sorties.
  Seuils du plan contre L0 ; comparaison sonde à sonde contre L7_clap. (b) CNN, (c) fusion avec L0 et (d) vibration
  seulement si (a) est « utile » (gain Macro ≥ +0,03, borne basse > 0) ; leurs réglages seront fixés avant.
- 14:40 (14/12) — Piste 3, contrôles : (1) PASSE, corrélation moyenne de log b² filtré / original 0,961 (5e centile
  0,888, 4000 paires) : l'implémentation respecte l'invariance au filtre linéaire. (2) ÉCHOUE : b² avec phases
  randomisées = 0,385 × l'original en moyenne (médiane 0,296), seuil < 0,2. → ARRÊT, comme pré-enregistré, pas de
  classification. Lecture : sur nos fenêtres, la bicohérence mesurée n'est qu'environ 2,6 fois le plancher de biais
  de l'estimateur (≈ 1 / nombre de segments). Le couplage de phase réel est faible, ou noyé par des enregistrements
  trop courts (Freesound : 8 fenêtres, soit ~240 segments). Une variante (enregistrements continus longs depuis les
  données brutes, b² corrigé du biais) serait une NOUVELLE piste à pré-enregistrer ; elle n'est pas lancée.
  Résultats : results/lodo/P3_control_filters.csv, P3_control_phase.csv.
- 14:45 — prep_sound.py sens3 lancé (tapotements audio de SENS3, lecture à distance 4TU → /tmp/hys/prep/sound/sens3_tap) pour le test de validité de la piste 1.
- 15:05 (14/12) — PRÉ-ENREGISTREMENT piste 1 (résonances par Random Decrement), code lodo/resonance.py (CPU).
  Représentation (docstring du fichier) : 16 kHz ; enveloppe |x| lissée 1 ms ; pics > médiane + 4 MAD, ≥ 5 ms
  d'écart ; RDT = moyenne des 50 ms après chaque pic (chaque segment divisé par son RMS), < 100 événements →
  exclu et compté ; ESPRIT 12 pôles (Hankel 400 lignes), pôles |z| < 1, 50 Hz < f < 7,9 kHz, amplitudes par
  moindres carrés ; vecteur = histogramme 16 log-fréquence × 8 log-amortissement (10-5000 s⁻¹) pondéré par les
  amplitudes relatives + pente de décroissance de 8 bandes log → 136 nombres. Même traitement pour frottement et tap.
  Test de validité : TUM (frottement soundSteelTooltip, tap soundTapSteelTooltip, instances 1 et 2) et SENS3
  (frottement = fenêtres en cache du matériau, tap = audio Tapping_Hardness des 2 participants). Un vecteur par
  surface et par type, z-score par jeu, cosinus. Rang du vrai tap parmi les taps des surfaces du jeu.
  PASSE si top-1 ≥ 3 × hasard dans LES DEUX jeux ; sinon la piste s'arrête. Contrôle (sans seuil) : cosinus
  frottement même surface vs surfaces différentes. Si VALIDE : lecture LODO avec la sonde commune (réglages à
  pré-enregistrer avant), puis fusion tardive avec L0.
- 15:40 (14/12) — Piste 1, test de validité → NON VALIDE, la piste s'arrête (règle : les DEUX jeux doivent passer).
  Bug corrigé avant le verdict (pas un réglage) : les surfaces SENS3 du cache s'appellent « SENS3 | n ».
  - TUM : test impossible. Les 372 frottements (soundSteelTooltip, 1 s) donnent 7-44 micro-impacts (médiane 24),
    tous sous le minimum pré-enregistré de 100 → tous exclus. Les taps passent (147-208 événements).
  - SENS3 : 29 surfaces (2 frottements et 11 taps exclus). top-1 = 3/29 = 0,103, soit exactement 3 × le hasard (seuil
    atteint de justesse), MAIS rang moyen 13,9 contre 15 au hasard, et contrôle : cosinus frottement même surface
    0,018 contre −0,019 entre surfaces → le vecteur de résonance du frottement n'est presque pas propre à la surface.
    3 réussites sur 29 restent compatibles avec le hasard (p ≈ 0,06 pour ≥ 3 sous p = 1/29).
  Lecture : sur nos frottements, la réponse moyenne après les micro-impacts ne ressemble pas au tapotement de la
  même surface. Une variante TUM (seuil d'événements plus bas, enregistrements plus longs) serait une nouvelle piste
  à pré-enregistrer ; elle n'est pas lancée. Résultat : results/lodo/P1_validity.csv.
- 15:55 (14/12) — PRÉ-ENREGISTREMENT piste 6 (Set Transformer par épisodes), code lodo/set_transformer.py (CPU).
  Entrée : les vecteurs d'enregistrement de L0 (CLAP d'origine, en cache), un ensemble = des enregistrements d'un
  même jeu, plus 4 jetons = les vecteurs texte des familles (mêmes phrases que L0). Projection linéaire 512 → 64
  partagée, puis 2 blocs d'auto-attention (dim 64, 4 têtes, dropout 0,1, pré-normalisation). Score de la famille f
  pour l'enregistrement i = produit scalaire entre la sortie de i et celle du jeton texte f.
  Épisodes : un jeu source tiré au hasard (uniforme), puis n ∈ [16, 64] enregistrements de ses parties
  d'entraînement, tirés équilibrés par famille. Perte = entropie croisée sur toutes les familles du jeu. 2000 épisodes,
  AdamW lr 1e-3, weight decay 0,01, 3 graines. Point de contrôle tous les 250 épisodes, choisi sur les surfaces
  tenues à part (15 %, split enregistré) des sources : balanced accuracy moyenne par source, ensembles de 64.
  Cible : ses enregistrements coupés en ensembles de 64 au hasard (5 permutations, graine 0), scores moyennés.
  Lecture : transductive par nature (on ne rapporte que celle-là) ; familles présentes + 4 sorties.
  Seuils du plan contre L0 (même lecture transductive).
- 16:15 (14/12) — Piste 6 (Set Transformer) finie → NON PASSÉ, et nettement sous L0. Transductif (seule lecture
  valable, la colonne « inductive » de summary.py n'est qu'une copie) : Macro 0.439 (−0.063 [−0.120, −0.022]),
  Hard 0.273, Public-6 0.346, Worst 0.212 (Cluster), 1/10 améliorée (collègue 0.63). 4 sorties : TUM 0.196.
  Bugs de code corrigés avant tout score (index vides quand une source n'a pas d'entraînement, ex. Phone F).
  Lecture : avec 8-9 jeux sources, le modèle apprend les jeux vus (comme L1) et perd sur les jeux publics
  (LMT108 0.39, GH 0.33). Le recentrage simple de L0 reste meilleur que la comparaison apprise.
- 16:30 (14/12) — Vérifications des pistes 4 et 5 (sans run) :
  - 4 (JEPA du geste) : le cache n'a que 864 enregistrements Cluster (72 surfaces × 12, .head(12)), sans vitesse,
    force ni direction (elles sont dans les noms des fichiers bruts). → il faut Cluster brut (PC de Léo).
  - 5 (images) : SENS3 publie une photo par matériau (MaterialN/materialN.tiff) et des vidéos mp4 ; TUM a des
    photos dans chaque enregistrement (archive de 87 Go). Greatest Hits : vidéos, pas sur le hub. Cluster : non
    vérifiable (figshare 403). Il en faut ≥ 3 sources : 2 confirmées (SENS3, TUM). → faisable avec Greatest Hits ou Cluster.
- 11:40 (14/12, heure du hub) — Le serveur Jupyter s'était arrêté (HTTP 424 « server no longer running ») ; L5b tué à
  15/30 (Greatest Hits graine 1 en cours). Serveur relancé par l'API du hub (POST /hub/api/users/…/server, 201),
  L5b relancé tel quel (reprise : les 15 runs finis sont sautés). Ancien log : logs/lodo_l5b_part1.log. /tmp du hub
  vidé (prep TUM et SENS3, servaient aux pistes 1 et 3, déjà finies).
