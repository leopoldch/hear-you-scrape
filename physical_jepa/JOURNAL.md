# Journal de recherche : Physical JEPA (référence : PHYSICAL_JEPA_MISSION.md)

Les essais antérieurs (J0-J5, T-J2, contrôle de la 20e jumelle) sont consignés dans `PHYSICAL_LEJEPA_2026-12-15.md`.
Ce journal commence avec la mission du 15/12 ; il garde aussi les résultats négatifs.

## 15/12 : étape 1, audit et inventaire (§4.1) ; `physical_jepa/inventory.py`

- `results/physical_jepa/inventory/material_inventory.csv` : 5 515 surfaces dans 12 jeux, dont 5 333 avec du son sur le hub. Les champs inconnus restent « unknown ».
- Les noms d'origine viennent de `families.csv` (Cluster, LMT108, SENS3, HaTT), de `materialNameEnglish` des enregistrements (TUM), des codes LMT (LMT69), des noms de fichiers (téléphones) et de `labels.csv` (Phone F).
- **A1 (Cluster) :** `families.csv` liste 118 surfaces Cluster. Le banc n'en garde que 72 : les 46 autres sont hors des 4 familles (pierre, verre, etc.), et le banc prend 12 enregistrements par surface (864 au total). Les 18 880 acquisitions dont parle Léo sont dans les données brutes, qui ne sont pas encore sur le hub.
- **Noms génériques :** SENS3 (« Fabric material 1 » et autres), les téléphones, Greatest Hits et Freesound n'ont pas de nom de matériau précis. Ils ne peuvent donc pas entrer au niveau C.
- **Pas sur le hub :** HaTT (43 surfaces nommées, sans signal), Devillard (zip partiel) et Cluster brut.

## 15/12 : étapes 2-3, graphe de correspondances (§4.2-4.3) ; `physical_jepa/correspondence_graph.py`

- **Arêtes utilisables aujourd'hui :**
  - A = 20 : les jumelles LMT69 ↔ LMT108 vérifiées à l'accéléromètre ;
  - B = 8 : objet nommé frotté avec deux outils ou plus, dans le téléphone pilote (5 objets) et Phone F (3 objets) ;
  - C = 61 : même nom précis, objets différents ;
  - D = 0 : aucune propriété n'est mesurée avec un protocole comparable dans deux jeux ;
  - E : environ 10⁶ paires de surfaces de même famille.
- **Entre jeux, il n'y a que 70 arêtes A ou C, entre 4 jeux seulement :** LMT108 ↔ LMT69 (20 A + 6 C), Cluster ↔ TUM (21 C), LMT108 ↔ TUM (7), Cluster ↔ LMT108 (6), Cluster ↔ LMT69 (5), LMT69 ↔ TUM (5).
- **SENS3** (doigt), **les 3 téléphones**, **Greatest Hits** et **Freesound** n'ont aucune correspondance précise avec un autre jeu. Les correspondances « éloignées » que la mission demande n'existent donc pas dans les métadonnées : doigt ↔ pointe, machine ↔ humain, instrument ↔ téléphone. Les seules qui existent relient des outils tenus à la main (LMT, TUM) à Cluster, dont le type de contact est inconnu tant que les données brutes manquent.
- **Par pli :**
  - quand la cible est LMT108 ou LMT69, il ne reste qu'une paire de jeux reliée (Cluster ↔ TUM, 21 arêtes C) ;
  - quand la cible est Cluster ou TUM, il reste 3 paires de jeux (37-38 arêtes) ;
  - les autres plis gardent les 70 arêtes.
- **Le niveau B** n'existe qu'à l'intérieur d'un même téléphone : l'outil change, le micro non. Le téléphone du collègue n'est pas compté, parce que ses noms désignent un matériau et non un objet.
- **Conséquence (§14) :** on ne fabrique pas de correspondances. J7a-J7c ne peuvent relier que des dispositifs à outil rigide. Les transferts vers le doigt (SENS3) et vers les téléphones devront venir des objectifs indépendants du graphe (J9-J11), ou de nouvelles acquisitions (même objet, plusieurs téléphones et outils). Il faudra aussi revoir le graphe quand Cluster brut, Devillard et HaTT arriveront.

## 15/12, après-midi : plan verrouillé, puis lancement de J6 et J7

- **Phase 1 close.** La règle d'arrêt s'applique à J5 : il ne bat pas J0-apparié avec le CNN à 20 jumelles (+0,047 [−0,008 ; 0,108]), et la part du jeu ne baisse pas. Détails dans `PHYSICAL_LEJEPA_2026-12-15.md` (14:50), commit 02eb2d2.
- **`physical_jepa/plan.md` verrouillé** au commit ff9f702, avant tout résultat : J6 (P1, P2 contre J0m-P1), J7a, J7b, J7b-w, J7d, contrôles C1 et C2, et une référence supervisée. J7c n'est pas calculable, car le niveau D est vide.
- **`physical_jepa/train.py`** au commit 1f3fd6d. Test de forme de 20 pas : les 10 bras passent.
  - Arêtes par pli : 20 A, 8 B et entre 23 et 59 C. Les plis LMT n'ont plus d'arête A.
  - Bug corrigé pendant le test, avant tout résultat : le contexte FiLM de P2 piochait dans les surfaces retenues, ce qui faisait aussi un tirage vide. Il se limite désormais aux fenêtres autorisées du run, conformément au plan.
- **Lancé à 07:30 EST sur le hub** (pid de la chaîne : 1939006) : J6, puis J7 (C2, J7b, C1, J7a, J7d, J7b-w, SUP), puis les mesures. Journaux : `logs/pj_{j6,j7,measures}.log`.

## 15/12 09:40 EST : résultat de J6 (apport du prédicteur), `results/physical_jepa/alignment/J6_*`

| | J0m-P1 (contrôle) | J6-P1 (MLP résiduel) | J6-P2 (FiLM, dispositif) |
|---|---|---|---|
| Retrouvaille des jumelles tenues à l'écart (5 plis × 3 graines) | 0,692 | 0,683 | 0,692 |
| Différence appariée contre le contrôle [IC 95 %, 2 000 tirages] | — | −0,008 [−0,069 ; 0,056] | 0,000 [−0,072 ; 0,069] |
| Part de variance du jeu | 0,208 | 0,195 | 0,215 |
| Part de variance de la famille | 0,047 | 0,047 | 0,047 |
| Sonde « jeu » | 0,955 | 0,950 | 0,955 |
| Retrouvaille des jumelles VUES à l'entraînement | 0,710 | 0,842 | 0,831 |
| CKA LMT69-LMT108 sur les jumelles | 0,75 | 0,84 | 0,81 |

**Verdict pré-enregistré : ni P1 ni P2 ne bat le contrôle.**
- **Retrouvaille :** l'amélioration sur les jumelles tenues à l'écart est nulle.
- **Ce que les vraies paires apportent :** elles améliorent nettement la retrouvaille des jumelles vues (0,84 contre 0,71) et le CKA. Le modèle apprend donc à rapprocher les surfaces qu'on lui montre, et ça ne se généralise pas à de nouvelles surfaces. Avec 16 paires d'entraînement par pli, c'est de la mémorisation de paires, pas un alignement entre dispositifs.
- **Part de la famille :** elle est très basse partout (0,047). Le CNN appris depuis zéro sur ces paires code peu la famille de matériau, ce qui est cohérent avec la classification LODO faible déjà observée.
- **Conséquence (plan §5, point 3) :** J7b-P1 et J7b-P2 ne sont pas pré-enregistrés. J7 reste en P0.

## 15/12 16:10 EST : résultats de J7 (LODO, 10 cibles × 3 graines) et de J6-Dev

### J7 : première lecture provisoire, avant le graphe complet (Léo : « attends d'avoir toutes les données »)
Fichiers : `results/physical_jepa/lodo/{summary,comparisons}_J7a_J7b_J7bw_J7d_C1_C2_SUP.csv` et `results/physical_jepa/measures/`.

- **Seuils LODO** : aucun bras ne passe, dans aucune des 4 lectures. Tous les bras sont sous L0.

  | Bras | Macro strict transductif | Gain contre L0 [IC 95 %] | Macro strict inductif | Gain contre L0 [IC 95 %] |
  |---|---|---|---|---|
  | J7a | 0,410 | −0,088 [−0,133 ; −0,041] | 0,358 | −0,036 [−0,076 ; −0,003] |
  | J7b | 0,400 | −0,097 [−0,148 ; −0,048] | 0,347 | −0,047 [−0,071 ; −0,025] |
  | J7b-w | 0,401 | −0,097 | 0,336 | −0,058 |
  | J7d | 0,379 | −0,118 | 0,346 | −0,049 |
  | C1 | 0,405 | −0,093 | 0,352 | −0,043 |
  | C2 | 0,387 | −0,111 | 0,321 | −0,073 |
  | SUP | 0,412 | −0,086 | 0,352 | −0,043 |

- **H1 (lecture principale stricte transductive)** :
  - J7b contre C1 : −0,004 [−0,031 ; 0,021] ;
  - J7b contre C2 : +0,014 [−0,011 ; 0,042].
  - **H1 n'est pas soutenue.** En inductif, J7b bat C2 (+0,026 [0,001 ; 0,051]) mais pas C1 (−0,004) : le critère exige les deux.
- **Ce que disent les mesures** :
  - J7a aligne presque parfaitement les jumelles vues (0,97) et J7b-w aussi (0,95), sans gain de classement.
  - J7d (même famille) baisse le plus la part du jeu (0,10 contre 0,18 à 0,21) et monte un peu la part de la famille (0,061 contre 0,038). C'est pourtant le pire en classement.
  - SUP (supervisé, mêmes données) a la part de famille la plus haute (0,103) et fait comme J7b en classement (−0,012 [−0,041 ; 0,016]).
  - Avec ce CNN de 390 000 paramètres appris depuis zéro sur ~40 000 fenêtres, aucune forme de paires ni la supervision directe n'atteint CLAP (L0).
- **J7c** : la file d'attente est restée bloquée (le processus J7 attendu était un zombie, que `kill -0` voit toujours vivant). Je l'ai arrêtée et j'ai lancé J7c directement à 16:12.

### J6-Dev : même texture, autre doigt (Devillard, 5 plis de personnes × 3 graines), `results/physical_jepa/devillard/`

| Bras | Texture reconnue chez de nouvelles personnes (bacc, hasard 0,10) | Part de la personne | Sonde « personne » | Rang effectif |
|---|---|---|---|---|
| Dev-J0m (même essai) | 0,622 | 0,344 | 0,92 | 130 |
| **Dev-J5 (même texture, autre personne)** | **0,689** | **0,075** | 0,72 | 134 |
| Dev-C1 (texture au hasard, autre personne) | 0,505 | 0,152 | 0,74 | 91 |
| Dev-SUP (supervisé, 10 textures) | 0,711 | 0,009 | 0,21 | 54 |

- **Critère pré-enregistré PASSÉ** :
  - Dev-J5 − Dev-J0m = +0,067 [0,027 ; 0,107] ;
  - Dev-J5 − Dev-C1 = +0,184 [0,144 ; 0,228].
  - Dev-J5 fait aussi bien que la supervision directe : −0,023 [−0,055 ; 0,011].
- **Information sur la personne** : sa part de variance baisse fortement (0,344 → 0,075), et le gain sur la texture va avec. C'est la combinaison que le plan considère comme un succès.
  - Contrairement à SUP, Dev-J5 garde un rang effectif élevé (134 contre 54) : une représentation plus riche, moins réduite à la seule étiquette.
- **Lecture** : quand les bonnes vues sont nombreuses (10 personnes sur la même surface), l'alignement LeJEPA apprend une représentation qui se généralise à de nouveaux doigts. C'est le cas que la théorie prévoit et que nos 20 jumelles n'offraient pas.
  - **Limite** : les paires utilisent l'identité de la texture, donc c'est une supervision faible. Le test se fait dans un seul jeu (un seul micro, un seul labo), pas entre dispositifs.

## 15/12 17:40 EST : J7c (niveau D, frottement LMT69 ↔ SENS3), `results/physical_jepa/lodo/*_J7b_J7c.csv`
- **Contre L0** : Macro strict transductif 0,402, soit −0,096 [−0,147 ; −0,044]. **Ne passe pas.**
- **Contre J7b (effet de D)** :
  - strict transductif : +0,001 [−0,020 ; 0,024] ;
  - strict inductif : +0,016 [−0,008 ; 0,046].
- **D n'apporte rien de mesurable.** Ce n'est pas surprenant avec seulement 10 arêtes D, présentes dans 7 plis sur 10.
- **En cours** : J8a et J8a-C1, lancés à 17:30 EST.
- 15/12 18:25 EST : J8b et J8c (Devillard) lancés **en parallèle** de J8a, et non après comme l'indiquait l'ajout. Le H100 a la place pour les deux, et l'ordre d'exécution ne change aucun réglage ni aucun résultat : c'était une indication d'ordonnancement, pas un critère. Coefficients sur Devillard : mat 5, action 1, decorr 0,1 (règle d'amplitude).
- 15/12 18:50 EST : **deux bugs de code corrigés dans `factorized.py`**, avant tout résultat de J8 :
  1. **Lenteur** : le contexte du dispositif était calculé en boucle Python, à environ 30 min par run quand les deux jobs tournaient ensemble. Il est maintenant vectorisé, avec les mêmes tirages aléatoires.
  2. **Devillard seulement** : le contexte de la personne B tirait les fenêtres d'une texture chez n'importe quelle personne, alors que le plan exige des fenêtres de B seule. C'est corrigé en indexant par (dispositif, surface).
     - Sur le banc, une surface n'appartient qu'à un seul jeu : les 10 runs J8a déjà faits restent valides, avec des tirages identiques.
     - Le seul run Devillard fait avant la correction (Dev-J8a graine 0 pli 0) est mis de côté dans `results/physical_jepa/devillard/invalid_context_bug/`, sans être supprimé, et refait.
  - Les deux jobs sont relancés (reprise).

## 15/12 21:10 EST : J8a (factorisation matière / dispositif sur le banc, sonde sur z_mat), `results/physical_jepa/lodo/*_J7b_J8a.csv`
- **Contre L0** : Macro strict transductif 0,413, soit −0,084 [−0,136 ; −0,038]. Strict inductif 0,343, soit −0,051. **Ne passe pas.**
- **Contre J7b** : +0,013 [−0,016 ; 0,039] en strict transductif, −0,004 [−0,032 ; 0,025] en strict inductif.
- **J8a ne bat pas J7b, donc le critère pré-enregistré échoue**, quel que soit le résultat contre J8a-C1 (encore en cours, 12 runs sur 30). Les mesures de z_mat suivront.

## 15/12 23:10 EST : J8a complet (contrôle J8a-C1 et mesures de z_mat)
- **J8a contre J8a-C1 (paires au hasard, même architecture)** :
  - strict transductif : +0,023 [0,001 ; 0,046] ;
  - strict inductif : +0,027 [−0,004 ; 0,055].
- **Verdict inchangé : le critère échoue**, puisque J8a ne bat pas J7b (+0,013 [−0,016 ; 0,039]). La factorisation profite des vraies correspondances face au hasard, mais elle n'apporte rien par rapport à l'alignement simple.
- **Mesures** (z_mat de J8a, comparé à la sortie 256 de J7b) :
  - part de la famille : 0,075 contre 0,038, presque deux fois plus ;
  - part du jeu : 0,212 contre 0,176, **plus haute** ;
  - sonde « jeu » : 0,925 contre 0,962 ;
  - rang effectif : 65 contre 175 ;
  - retrouvaille des jumelles vues : 0,96.
- **La séparation n'est pas atteinte** : la branche matière garde plus de variance « jeu » que J7b. La condition « part du jeu plus basse » échoue aussi.
- J8a-C1 a une part du jeu de 0,374 : sans vraies paires, z_mat devient surtout un code du dispositif.

## 15/12 23:40 EST : J8b et J8c (Devillard, 5 plis de personnes × 3 graines), `results/physical_jepa/devillard/J8dev_*`

| Bras | Texture reconnue chez de nouvelles personnes (z_mat) | Rang effectif de z_mat | R² log F depuis z_mat | R² log v depuis z_setup |
|---|---|---|---|---|
| Dev-J5 (J6-Dev, alignement simple) | 0,689 | 134 | — | — |
| Dev-J8a (matière / personne) | 0,475 | 23 | 0,20 | 0,07 |
| Dev-J8b (+ geste) | 0,510 | 27 | 0,75 | 0,93 |
| Dev-J8c (+ décorrélation) | 0,447 | 31 | 0,72 | 0,93 |

- **Apport du geste** (J8b − J8a) : +0,035 [−0,016 ; 0,088]. Non significatif.
- **Apport de la décorrélation** (J8c − J8b) : −0,063 [−0,090 ; −0,035]. Elle **nuit**.
- **Factorisation contre alignement simple** : les trois bras sont nettement sous Dev-J5, de −0,18 à −0,24, avec des bornes hautes ≤ −0,13.
- **Lecture** :
  - z_mat s'effondre en un petit sous-espace (rang 23 à 31 contre 134). C'est très probablement l'effet de L_mat ×5, issu de la règle d'amplitude : l'alignement direct de z_mat avec ce poids écrase la représentation. **Pas de relance avec d'autres coefficients : la règle était pré-enregistrée.**
  - La part de la personne dans z_mat est quasi nulle (0,002), sans gain sur la texture. C'est exactement le cas « baisse de l'information sur le dispositif sans gain sur la matière » que le plan ne compte pas comme un succès.
  - **Raccourci détecté** : avec le geste, z_mat code la force (R² 0,75), alors qu'il devrait la laisser à z_setup. La décorrélation n'y change rien (0,72).
- **Conclusion J8** (banc et Devillard) : la factorisation telle que spécifiée ne bat pas l'alignement simple, ni sur le banc ni sur Devillard. La ligne J8 est close.

## 16/12 01:10 EST : J9-Dev (son ↔ vibration du même contact, Devillard, 5 plis de personnes × 3 graines), `results/physical_jepa/devillard/J9dev_*`

| Bras | Texture reconnue depuis le son seul, nouvelles personnes | Vibration synchrone retrouvée parmi 64 (hasard 0,016) |
|---|---|---|
| AV-sync (même fenêtre) | 0,568 | **0,204** |
| AV-surface (même personne et texture, autre essai) | **0,622** | 0,037 |
| AV-random (contrôle) | 0,431 | 0,016 |

- **Critère pré-enregistré : ÉCHEC.**
  - AV-sync bat AV-random : +0,137 [0,081 ; 0,189].
  - Mais AV-sync perd contre AV-surface : −0,054 [−0,095 ; −0,010].
- AV-sync est aussi sous Dev-J5, l'alignement son-son entre personnes : −0,121 [−0,175 ; −0,064].
- **Lecture** :
  - les paires synchrones apprennent bien le lien instantané entre son et vibration (retrouvaille ×13 le hasard) ;
  - mais ce qu'elles partagent est surtout le geste du moment (vitesse, force, transitoires), pas la matière ;
  - les paires « même surface, autre essai » obligent à garder ce qui est stable pour une texture, et c'est ce qui aide la reconnaissance.
  - C'est le même enseignement que J6-Dev : ce qui marche, ce sont les vues qui varient tout sauf la surface.

## 16/12 03:10 EST : J10-TUM (frottement ↔ tapotement, 5 plis de surfaces × 3 graines), `results/physical_jepa/tum_cross_action/`

| Bras | Classe TUM reconnue au frottement, surfaces tenues à l'écart (bacc, 8 classes, hasard 0,125) |
|---|---|
| CA-tap (frottement ↔ tapotement, même enregistrement) | 0,330 |
| CA-slide (frottement ↔ frottement, autre instance de la surface) | **0,360** |
| CA-random (contrôle) | 0,184 |

- **Critère pré-enregistré : ÉCHEC.**
  - CA-tap bat CA-random : +0,147 [0,079 ; 0,212].
  - Mais CA-tap ne bat pas CA-slide : −0,030 [−0,078 ; 0,014].
- **Lecture** : le tapotement aide autant qu'une autre vue de frottement de la même surface, pas plus. Ce qui compte, c'est que la paire porte sur la même surface, pas le type d'action.
- C'est le même enseignement que J6-Dev et J9-Dev.

## 16/12 05:40 EST : J11 (têtes de propriétés physiques, frottement et densité), `results/physical_jepa/lodo/*_J7b_J11_J11-shuf.csv`
- **Contre L0** : Macro strict transductif 0,399, soit −0,099 [−0,146 ; −0,053]. **Ne passe pas.**
- **Contre J7b** : −0,002 [−0,024 ; 0,023]. **Contre J11-shuf** : −0,000 [−0,025 ; 0,024]. En strict inductif, J11 est même sous J11-shuf : −0,032 [−0,055 ; −0,013].
- **Critère pré-enregistré : ÉCHEC.**
- **Secondaire** : le frottement prédit sur les surfaces de la cible suit un peu le frottement mesuré.
  - Spearman moyen 0,20 contre −0,04 pour J11-shuf.
  - Par cible : LMT69 0,39 (shuf −0,18) ; TUM 0,11 (−0,22) ; SENS3 0,09 (−0,05) ; Cluster 0,19 (shuf 0,30).
- **Lecture** : la tête de frottement apprend un peu de frottement transférable, ce qui rejoint l'ancien résultat HaTT/LMT69 → SENS3. Mais cette information n'aide pas à reconnaître la famille de matériau.

## 16/12 11:40 EST : J12 (double généralisation sur Devillard : nouvelles personnes ET nouvelles textures), `results/physical_jepa/j12/`

Retrieval à 3 candidats (hasard 0,333). 10 rotations × 3 graines, 60 cellules (rotation × personne requête × texture).

| Bras | Top-1 | Rang effectif (essais de test) |
|---|---|---|
| J12-SUP (supervision sur 7 textures) | **0,653** | 14,9 |
| J12-J6 (même texture, autre personne) | 0,642 | 21,5 |
| J12-J0 (même essai) | 0,620 | 22,0 |
| J12-RAND (CNN aléatoire, non entraîné) | 0,556 | 14,2 |
| J12-E2 (paires J6, CNN 1D + Transformer) | 0,454 | 13,7 |

- **Critère « apprentissage » (J6 bat J0 ET RAND) : NON.**
  - J6 bat RAND : +0,086 [0,022 ; 0,149].
  - J6 ne bat pas J0 : +0,022 [−0,016 ; 0,061].
- **Question principale de Léo (J6 contre la supervision)** : −0,012 [−0,074 ; 0,048]. J6 fait aussi bien que la supervision, mais ne la bat pas.
- **E2** : très en dessous, −0,188 [−0,261 ; −0,111] contre J6, et même sous le CNN aléatoire (−0,102). Avec le même budget (3 000 pas), le Transformer depuis zéro n'apprend pas ici. J6-Dev n'est donc pas confirmé avec E2.
- **Règle d'arrêt** (J6 ne bat pas RAND) : non déclenchée.
- **Lecture** :
  - sur des textures jamais vues, tout ce qui est appris (J6, J0, la supervision) gagne de 6 à 10 points sur un CNN aléatoire ;
  - l'avantage de « même texture, autre personne » sur « même essai », net sur les textures connues (J6-Dev : +0,067), devient faible et non significatif sur les textures nouvelles ;
  - J6 garde un rang plus élevé (21,5 contre 14,9 pour la supervision).

## 16/12 14:40 EST : J14 (LeJEPA multi-vues sur Devillard, K personnes par texture, 256 fenêtres par pas), `results/physical_jepa/j14/`

| K | Protocole J12, top-1 [IC 95 %] (nouvelles personnes et textures, hasard 0,333) | Rang | Protocole J6-Dev, bacc (textures connues) |
|---|---|---|---|
| 2 | **0,651** [0,575 ; 0,720] | 21,6 | **0,700** |
| 4 | 0,621 [0,545 ; 0,695] | 20,4 | 0,686 |
| 6 | 0,622 [0,549 ; 0,695] | 20,1 | 0,689 |
| 8 | 0,629 [0,553 ; 0,706] | 20,3 | 0,675 |
| SUP (J12) | 0,653 [0,594 ; 0,711] | 14,9 | (Dev-SUP 0,711) |

- **Critère pré-enregistré (K = 8 bat K = 2) : ÉCHEC.** −0,021 [−0,046 ; 0,002].
- **Courbe plate** : Spearman entre K et le top-1 par cellule −0,017. Aucun K ne bat la supervision (de −0,003 à −0,033, tous les intervalles contiennent 0).
- **Effondrement** : aucun (rang ≥ 20 pour tout K).
- **Lecture** :
  - à budget d'observations constant, tirer chaque texture vers la moyenne de 8 personnes au lieu de 2 n'aide pas ;
  - la diversité utile est déjà captée par les paires (K = 2 reproduit J6, 0,651 et 0,700) ;
  - avec seulement 7 à 10 textures, le facteur limitant est le nombre de surfaces, pas le nombre de vues par surface.
- **Suite** : les autres jeux annoncés dans l'ajout J14 (LMT69, Cluster, téléphones, TUM) ne sont pas lancés. Le résultat Devillard est négatif, et J15 teste déjà les identités multi-vues sur tous ces jeux.

## 16/12 17:10 EST : J15 (identités physiques fiables seulement, toutes les surfaces disponibles), `results/physical_jepa/lodo/*J15*`

**Lecture principale (Macro strict transductif, 10 cibles × 3 graines)** :

| Bras | Macro | Hard | Worst | Contre L0 |
|---|---|---|---|---|
| J15 | 0,400 | 0,307 | 0,246 | −0,097 [−0,145 ; −0,048] |
| J15-C2 (même enregistrement) | 0,414 | 0,270 | 0,220 | −0,084 |
| J15-bench (sans surfaces en plus) | 0,436 | 0,278 | 0,224 | −0,062 [−0,108 ; −0,011] |

- **Critère principal (J15 bat J15-C2 ET J7b) : ÉCHEC.**
  - Contre J15-C2 : −0,013 [−0,036 ; 0,012].
  - Contre J7b : −0,000 [−0,022 ; 0,024].
- **Règle d'arrêt déclenchée** : les identités fiables n'aident pas le banc.
- **Secondaire** :
  - en transductif, J15 est **sous** J15-bench : −0,036 [−0,055 ; −0,015]. Les surfaces en plus (Devillard, TUM et Cluster hors banc) nuisent ;
  - en inductif, l'écart s'inverse sans être significatif : +0,020 [−0,007 ; 0,054] ;
  - aucun bras ne passe les seuils contre L0.
- **Mesures** (encodeur sans pli, 3 graines) :
  - part du jeu : J15 0,174, C2 0,192, bench 0,160 (J7b 0,176) ;
  - part de la famille : environ 0,047 pour les trois (J7b 0,038) ;
  - rang : environ 170 ;
  - retrouvailles des jumelles : J15 0,90 contre C2 0,69.
- **Lecture** :
  - les paires « même surface, autre prise » apprennent bien l'identité des surfaces (jumelles à 0,90 contre 0,69) ;
  - mais l'accumulation d'invariances locales, à l'intérieur de chaque jeu, ne fait pas émerger d'invariance globale entre jeux. La part du jeu reste à 0,17, comme pour J7b ;
  - c'est la réserve de Léo : « ce n'est pas garanti si les domaines restent déconnectés ».

### 16/12 17:40 EST : correction de la lecture de J15 (relecture de Léo, `context/j15_review_leo_2026-12-16.txt`, chiffres revérifiés)

**J15 moins J15-bench, en points de bacc strict, moyenne de 3 graines** :

| Cible | Transductif | Inductif |
|---|---|---|
| TUM | +8,1 | +7,6 |
| SENS3 | +3,3 | +4,3 |
| Freesound | +0,7 | +1,2 |
| Greatest Hits | −1,5 | −0,1 |
| LMT108 | −1,9 | −0,1 |
| Cluster | −2,7 | −3,0 |
| LMT69 | −6,3 | +2,4 |
| **Moyenne des 7 cibles hors téléphones** | **≈ 0,0** | **+1,8** |
| Phone F | −22,0 | −8,3 |
| Phone pilot | −8,0 | +23,3 |
| Colleague phone | −5,3 | −6,9 |

- **Ma phrase « les surfaces en plus nuisent » était trop générale. Corrigé** :
  - en transductif, la baisse de −0,036 vient presque entièrement des téléphones (−22 sur Phone F). Hors téléphones, l'effet est nul en moyenne : gain sur TUM et SENS3, perte sur LMT69 et Cluster ;
  - en inductif, J15 gagne +2 de Macro (non significatif) et +2,9 sur Hard [0,1 ; 5,8] ;
  - les téléphones (25 à 28 surfaces, peu d'enregistrements) donnent les écarts les plus instables, dans les deux sens.
- **Jumelles** : le 0,90 porte sur des jumelles **vues à l'entraînement**. Ce n'est pas une preuve de généralisation. Le jeu reste identifiable à 97 % depuis les représentations (sonde du jeu 0,971).
- **Avis de Léo, noté** : il y a une preuve d'invariance entre personnes (J6-Dev), mais aucune preuve convaincante qu'elle se transmette entre dispositifs. La prochaine expérience doit caractériser cette frontière.
- 16/12 17:50 EST : TR pré-enregistré dans plan.md (transfert entre dispositifs d'encodeurs gelés, RAND, DEVSUP, DEVJ6, J15 et CLAP), avant tout run.

## 17/12 00:15 UTC : TR (transfert entre dispositifs, encodeurs gelés, sonde LODO stricte), `results/physical_jepa/lodo/TR-*`

**Bacc strict transductif par cible, moyenne de 3 graines** :

| Cible | RAND | DEVSUP | DEVJ6 | J15 | CLAP gelé |
|---|---|---|---|---|---|
| Cluster | 26,9 | 34,0 | 31,5 | 27,2 | 27,6 |
| Freesound | 38,0 | 39,7 | 42,8 | 44,7 | 47,4 |
| Greatest Hits | 28,7 | 32,9 | 33,9 | 33,9 | 32,5 |
| LMT108 | 47,5 | 38,9 | 43,1 | 52,9 | 41,4 |
| LMT69 | 44,1 | 36,2 | 40,4 | 39,3 | 44,5 |
| SENS3 | 13,7 | 23,8 | 25,8 | 25,7 | 23,8 |
| TUM | 25,3 | 25,6 | 33,4 | 39,2 | 29,8 |
| **Moyenne des 7 non-téléphones** | 32,0 | 33,0 | **35,8** | **37,5** | 35,3 |
| Phone pilot | 55,2 | 59,4 | 47,9 | 67,4 | 69,8 |
| Phone F | 48,5 | 30,4 | 43,3 | 24,6 | 38,4 |
| Colleague phone | 55,1 | 58,3 | 37,5 | 45,6 | 71,5 |
| **Moyenne des téléphones** | 52,9 | 49,4 | 42,9 | 45,8 | **59,9** |
| **Macro (10)** | 0,383 | 0,379 | 0,380 | 0,400 | 0,427 |

- **Critère pré-enregistré (DEVJ6 bat RAND ET DEVSUP, Macro 10 cibles) : ÉCHEC.**
  - Contre RAND : −0,004 [−0,043 ; 0,033].
  - Contre DEVSUP : 0,000 [−0,026 ; 0,025].
- **Rapportés** :
  - CLAP gelé bat DEVJ6 : +0,047 [0,018 ; 0,080] ;
  - J15 contre DEVJ6 : +0,021 (non significatif) ;
  - aucun bras n'atteint L0 (zéro-shot texte, 0,50).
- **Séparation téléphones / autres** (demandée par Léo pour la lecture, pas un critère).
  - Bootstrap par surface de chaque cible, 300 tirages seulement, donc des intervalles indicatifs.
  - **7 non-téléphones** :
    - DEVJ6 − RAND : +3,8 [1,4 ; 6,4] ;
    - DEVJ6 − DEVSUP : +2,8 [0,8 ; 5,0] ;
    - J15 − DEVJ6 : +1,7 [−0,4 ; 4,2] ;
    - CLAP − DEVJ6 : −0,5 [−3,4 ; 2,6].
  - **Téléphones** :
    - DEVJ6 − RAND : −10,0 [−22,4 ; 1,9] ;
    - CLAP − DEVJ6 : +17,0 [9,8 ; 26,1].
- **Lecture** :
  - sur les dispositifs de laboratoire et Freesound, l'invariance entre personnes apprise sur Devillard transfère un peu (+3 à +4 points sur un CNN aléatoire et sur la supervision Devillard). Elle atteint le niveau de CLAP gelé ;
  - sur les téléphones, elle ne transfère pas : elle fait pire que l'aléatoire, et CLAP domine ;
  - le résultat global est nul parce que les téléphones annulent le gain.
  - Comme la séparation n'est pas le critère pré-enregistré, c'est une **piste**, pas une preuve.

## 17/12 03:10 UTC : J13 (paires selon la distance des conditions, Devillard), `results/physical_jepa/j13/`

| Bras | Protocole J12, top-1 (nouvelles personnes et textures, hasard 0,333) | Rang | Protocole J6-Dev, bacc |
|---|---|---|---|
| J13a proches (25 % les plus proches, 65 % d'autres personnes) | **0,675** | 21,2 | 0,686 |
| J13b aléatoires | 0,630 | 21,2 | 0,675 |
| J13c très différentes (25 % les plus éloignées, 98 % d'autres personnes) | 0,629 | 21,9 | 0,691 |
| J13d difficulté croissante | 0,661 | 22,0 | **0,699** |
| SUP (J12) | 0,653 | 14,9 | (0,711) |

- **Hypothèse de Léo (J13c bat J13a) : ÉCHEC, et l'effet va dans le sens inverse.** J13c − J13a : −0,046 [−0,074 ; −0,020]. Les paires proches généralisent **mieux** aux nouvelles textures.
- **Rapportés** :
  - J13c contre J13b : −0,001 [−0,018 ; 0,015] ;
  - **J13d contre J13b : +0,031 [0,015 ; 0,047]**, la difficulté croissante bat le tirage aléatoire ;
  - contre la supervision : J13a +0,022 [−0,033 ; 0,080], J13d +0,007, tous deux non significatifs.
- **Lecture** :
  - sur des textures nouvelles, des paires faciles (conditions proches, y compris de la même personne) donnent la meilleure représentation (0,675). C'est la meilleure valeur du protocole J12 jusqu'ici, mais elle ne bat pas la supervision de façon significative ;
  - des paires trop différentes n'aident pas ;
  - un programme du facile au difficile est meilleur que le hasard ;
  - sur les textures connues (J6-Dev), tous les bras se valent (0,68 à 0,70).

## 17/12 04:10 UTC : J16 (JEPA hiérarchique : 8 fenêtres, CNN partagé, puis Transformer temporel contre moyenne), `results/physical_jepa/j16/`

| Bras | Protocole J12, top-1 | Rang | Protocole J6-Dev, bacc |
|---|---|---|---|
| J16 (Transformer temporel) | 0,644 | 11,3 | **0,741** |
| J16-mean (moyenne des 8) | **0,704** | 21,0 | 0,717 |
| J12-J6 (fenêtre seule) | 0,642 | 21,5 | (Dev-J5 0,689) |
| J12-SUP | 0,653 | 14,9 | (Dev-SUP 0,711) |

- **Critère pré-enregistré (J16 bat J16-mean) : ÉCHEC.** −0,060 [−0,131 ; 0,011]. Le Transformer temporel réduit le rang (11 contre 21) et généralise moins bien aux nouvelles textures.
- **Rapportés** :
  - J16 contre J12-J6 : +0,003 (non significatif) ;
  - J16 contre SUP : −0,009 ;
  - **J16-mean contre J12-J6 : +0,063 [0,039 ; 0,086]**.
- **Lecture** :
  - entraîner sur des séquences de 8 fenêtres, moyennées avant la perte, améliore nettement la généralisation aux nouvelles personnes et nouvelles textures (0,704, le meilleur score du protocole J12). À l'évaluation, le vecteur d'essai est le même (moyenne des 16 fenêtres) que pour J12-J6 ;
  - **confusion déclarée** : J16-mean voit 512 fenêtres par pas, contre 256 pour J12-J6. Une part du gain peut venir du budget ;
  - le Transformer temporel n'apporte rien sur les textures nouvelles, mais il est le meilleur sur les textures connues (0,741). Il apprend donc la dynamique propre aux textures vues, sans la transférer ;
  - **non pré-enregistré** : J16-mean contre la supervision (0,704 contre 0,653), sans test.

## 17/12 05:10 UTC : AJ2 (Action-JEPA sur Cluster brut), vérifications 1 à 3, `results/physical_jepa/aj2/AJ2_checks.csv`

Test doublement nouveau : 5 plis de textures × 16 combinaisons (θ, v, F) tenues à l'écart, 3 graines, 118 textures. Erreur normalisée par la variance des cibles.

| AJ2 | e | Rapport | Différence [IC 95 %] |
|---|---|---|---|
| modèle | **0,157** | | |
| actions mélangées | 1,893 | × 12,1 | +1,74 [1,64 ; 1,83] |
| surfaces mélangées, même geste | 0,704 | × 4,5 | +0,55 [0,50 ; 0,60] |
| identité ẑ = z_a | 1,796 | × 11,5 | +1,64 [1,54 ; 1,74] |
| additive (surface + geste linéaire) | 1,619 | × 10,3 | +1,46 [1,38 ; 1,54] |

- **Vérification 1** (actions utilisées) : **réussie**.
- **Vérification 2** (matière utilisée) : **réussie**.
- **Vérification 3** (bat l'identité et l'additif sur des textures ET des actions nouvelles) : **réussie**.
- Le test secondaire (combinaisons vues) donne le même tableau : 0,138, puis × 12,9, × 5,1, × 12,6, × 11,0.
- **AJ2-noact** (sans action) : e = 0,809, à peine mieux que l'identité (× 1,05). Sans l'action, la représentation de la seconde exploration est peu prévisible.
- **Réserves** (écrites avant la vérification 4) :
  - l'additif pré-enregistré est **linéaire** en (v, F, sin θ, cos θ). Une partie de l'« interaction » peut donc être un effet non linéaire du geste seul. Un additif non paramétrique (moyenne par combinaison) n'est pas défini pour les combinaisons tenues à l'écart, et il n'a pas été pré-enregistré ;
  - les erreurs sont mesurées dans l'espace de chaque modèle. L'encodeur d'AJ2 peut coder fortement le geste lui-même, ce qui rend ẑ_b facile à prédire à partir de u_b.
- **La vérification 4** (transfert vers les autres dispositifs, la seule qui dit si c'est utile pour la reconnaissance des matériaux) est en cours de lecture.

## 17/12 06:10 UTC : AJ2, vérification 4 (transfert gelé, sonde LODO stricte, 9 cibles hors Cluster)

| Bras | Macro 9 | 6 non-téléphones | Téléphones |
|---|---|---|---|
| TR-RAND | 0,396 | 32,9 | 52,9 |
| AJ2-noact | 0,427 | 37,4 | 53,5 |
| AJ2 | 0,421 | 37,6 | 51,0 |
| J7b | 0,415 | 37,6 | 49,3 |

- **Vérification 4 (AJ2 bat AJ2-noact) : ÉCHEC.**
  - Transductif : −0,006 [−0,028 ; 0,024].
  - Inductif : −0,000 [−0,017 ; 0,023].
- **Rapportés** :
  - contre TR-RAND : +0,025 [−0,012 ; 0,068] ;
  - contre J7b : +0,006 ;
  - contre L0 : −0,106 [−0,163 ; −0,052].
- **Bilan d'AJ2** :
  - le modèle apprend très bien à prédire l'effet du geste sur la représentation, en combinant geste et matière (vérifications 1 à 3 réussies avec de grandes marges) ;
  - mais ce conditionnement physique n'améliore pas la représentation des matériaux sur les autres dispositifs. Le même CNN sans action transfère autant ;
  - c'est conforme à la règle de Léo : le budget restant va au mécanisme qui démontre un gain de **généralisation**, et AJ2 n'en démontre pas.
- **Fin du budget AJ2** : 36 entraînements, environ 1 h 45 de GPU. Rien d'autre n'est lancé.

## 17/12 09:10 UTC : J6-512 (J6 à budget égal à J16-mean), `results/physical_jepa/j12/J6_512_summary.csv`

| Bras (protocole J12, nouvelles personnes et textures) | Top-1 | Rang |
|---|---|---|
| J16-mean (séquences de 8, 512 fenêtres par pas) | **0,704** | 21,0 |
| J12-J6 (256 fenêtres par pas) | 0,642 | 21,5 |
| J12-J6-512 (512 fenêtres par pas) | 0,623 | 22,8 |

- **Critère (J16-mean bat J6-512) : RÉUSSI.** +0,081 [0,051 ; 0,112].
- J6-512 contre J6 : −0,019 [−0,036 ; −0,002]. Doubler le budget seul n'aide pas, il nuit même légèrement.
- **Conclusion** : le gain de J16-mean sur Devillard vient de **l'agrégation de 8 fenêtres avant la perte**, pas du budget. L'hypothèse de Léo (la matière est une propriété statistique, la moyenne réduit le bruit du geste) est soutenue **sur Devillard**.

## 17/12 09:10 UTC : TR16 (transfert de J16-mean sur les 10 dispositifs), `results/physical_jepa/lodo/TR-J16M*`

| Encodeur gelé | Macro 10 | 7 non-téléphones | Téléphones |
|---|---|---|---|
| TR-RAND | 0,383 | 32,0 | 52,9 |
| TR-DEVJ6 | 0,380 | 35,8 | 42,9 |
| TR-J16M | 0,379 | 35,8 | 42,9 |
| TR-CLAP | 0,427 | 35,3 | 59,9 |

- **Critère (TR-J16M bat TR-DEVJ6) : ÉCHEC.** −0,001 [−0,021 ; 0,021].
- **Rapportés** :
  - contre RAND : −0,004 [−0,035 ; 0,029] ;
  - contre CLAP : −0,048 [−0,079 ; −0,017].
- **Par cible** : LMT69 +5,6, Phone pilot +4,5, SENS3 −5,4, Phone F −3,7 contre DEVJ6. Ailleurs, moins de 2 points.
- **Nombre de fenêtres à l'inférence** (Macro brut sur les cibles comptées ; bootstrap dans `comparisons_*K*`) :

| K | Cibles comptées | RAND | DEVJ6 | J16M |
|---|---|---|---|---|
| 1 | les 10 | 32,1 | 32,8 | 32,1 |
| 2 | 7 (sans Cluster, Freesound, Greatest Hits) | 37,8 | 35,9 | 37,4 |
| 4 | 6 (sans TUM non plus) | 42,8 | 41,1 | 39,6 |
| 8 | les mêmes 6 | 44,5 | 40,4 | 40,6 |

- Agréger plus de fenêtres à l'inférence aide tous les encodeurs de façon égale. J16-mean n'en profite pas plus.
- **Lecture** :
  - l'agrégation à l'entraînement améliore nettement la généralisation **à l'intérieur de Devillard** (nouvelles personnes et nouvelles textures, +8 points à budget égal) ;
  - elle ne change rien au transfert vers d'autres dispositifs.
  - La frontière décrite par Léo est confirmée : l'invariance apprise sur un dispositif ne passe pas à un autre, quelle que soit la façon de l'apprendre.

## 17/12 10:40 UTC : TR16, analyse par nombre de fenêtres corrigée (population constante, plan a3e2f0c), `results/physical_jepa/lodo/*-P8K*`

- **Population** : enregistrements d'au moins 8 fenêtres, mêmes sources et mêmes cibles pour tous les K, fenêtres emboîtées (`tr16_P8_population.csv`).
- **8 cibles comptées** :
  - complètes : LMT108, LMT69, SENS3 et les 3 téléphones ;
  - partielles : Cluster (213 enregistrements sur 864) et Freesound (2 088 sur 4 413).
  - TUM et Greatest Hits sont exclues : aucun enregistrement n'a 8 fenêtres.
- Elle remplace l'analyse de 08:00, où la population changeait avec K.

| K | RAND | DEVJ6 | J16M | J16M − DEVJ6 [IC 95 %] |
|---|---|---|---|---|
| 1 | 36,0 | 36,9 | 37,3 | +0,005 [−0,028 ; 0,032] |
| 2 | 38,6 | 38,9 | 36,3 | −0,026 [−0,051 ; 0,002] |
| 4 | 38,4 | 37,8 | 38,3 | +0,005 [−0,025 ; 0,043] |
| 8 | 40,2 | 39,7 | 39,8 | 0,000 [−0,032 ; 0,035] |

- **Pente K = 8 − K = 1** :
  - J16M : +0,025 [−0,004 ; 0,053] ;
  - DEVJ6 : +0,029 [−0,030 ; 0,076] ;
  - RAND : +0,042 [0,011 ; 0,070]. C'est la seule significative, surtout portée par les téléphones (39 → 48).
- **Lecture** :
  - à nombre de fenêtres égal, J16-mean ne se distingue jamais de J6-Dev ;
  - moyenner plus de fenêtres à l'inférence aide de 2 à 4 points, et au moins autant le CNN aléatoire que les encodeurs entraînés ;
  - l'avantage de J16-mean ne vient donc pas d'une meilleure exploitation de l'agrégation à l'inférence. Il reste propre à Devillard (J6-512).

## 17/12 11:40 UTC : J17a (μ + σ contre μ à capacité égale, protocole J12), `results/physical_jepa/j17/`

| Bras | Top-1 (nouvelles personnes et textures) | Rang |
|---|---|---|
| J16-mean (moyenne, sans MLP) | **0,704** | 21,0 |
| J17a (MLP([μ, σ])) | 0,691 | 11,2 |
| J17-mu (MLP([μ, μ]), mêmes paramètres) | 0,666 | 9,5 |

- **Critère principal (J17a bat J17-mu) : RÉUSSI, de justesse.** +0,025 [0,0002 ; 0,050].
- **Drapeau du geste : LEVÉ.**
  - R² de F depuis z : J17a 0,326 contre J17-mu 0,270, soit un écart de 0,056, au-dessus du seuil de 0,05.
  - R² de v : négatif partout (−0,15 contre −0,19).
  - Selon la règle pré-enregistrée, le gain est **signalé comme possiblement dû au geste**.
- **Sonde du geste** sur l'E1 de J17a :
  - σ seul : R² v −0,09, R² F 0,15 ;
  - μ seul : R² v −0,37, R² F 0,22.
  - σ ne code pas plus la force que μ, mais la sortie z de J17a en code plus que celle de J17-mu.
- **Rapportés** :
  - J17a contre J16-mean : −0,013 [−0,066 ; 0,040] ;
  - J17-mu contre J16-mean : −0,038 [−0,088 ; 0,011].
  - La tête MLP coûte de 1 à 4 points (non significatif) et divise le rang par 2.
- **Lecture** :
  - à capacité égale, ajouter σ aide un peu, avec une borne basse à peine au-dessus de 0 ;
  - mais une partie de ce gain peut venir d'un meilleur codage de la force ;
  - et aucune version « distribution » ne fait mieux que la simple moyenne sans tête ;
  - la réponse à « une texture est-elle mieux décrite par la distribution de ses fenêtres que par leur moyenne ? » est donc : **pas démontré**. La moyenne seule reste le meilleur modèle.

## 17/12 13:30 UTC : RX (tâche J12 sur les autres jeux, encodeurs gelés, sans entraînement ; plan 410b7ce), `results/physical_jepa/rx/`

Retrieval à 3 candidats (hasard 0,333) entre enregistrements différents d'une même surface. 3 000 épisodes par jeu, les mêmes pour tous les encodeurs, 3 graines.

| Jeu (surfaces) | RAND | DEVJ6 | J16M | DEVSUP | J17a (rot. 0) | CLAP |
|---|---|---|---|---|---|---|
| Cluster (72) | 0,494 | 0,489 | 0,479 | 0,433 | 0,449 | **0,528** |
| LMT108 (36) | 0,708 | 0,724 | 0,717 | 0,698 | 0,681 | **0,755** |
| LMT69 (20) | 0,804 | **0,892** | 0,890 | 0,830 | 0,745 | 0,842 |
| SENS3 (30) | 0,700 | **0,812** | 0,794 | 0,773 | 0,724 | 0,744 |
| TUM (117) | 0,781 | **0,955** | 0,943 | 0,876 | 0,774 | 0,898 |
| Greatest Hits (287) | 0,581 | 0,756 | 0,758 | 0,634 | 0,689 | **0,784** |
| Phone F (4) | 0,518 | 0,645 | 0,623 | 0,622 | 0,522 | **0,670** |
| Phone pilot (5) | 0,682 | **0,911** | 0,888 | 0,748 | 0,798 | 0,732 |
| **Moyenne des 8** | 0,658 | **0,773** | 0,762 | 0,702 | 0,673 | 0,744 |
| Jumelles LMT69 → LMT108 | 0,398 | 0,384 | 0,359 | 0,367 | 0,340 | 0,412 |
| Jumelles LMT108 → LMT69 | 0,386 | 0,385 | 0,378 | 0,402 | 0,349 | 0,483 |

- **Critère pré-enregistré : (a) SOUTENUE.**
  - DEVJ6 − RAND sur la moyenne des 8 : **+0,114 [0,092 ; 0,138]** ;
  - J16M − RAND : **+0,103 [0,089 ; 0,118]**.
- **Par jeu** (contre RAND) :
  - DEVJ6 gagne sur LMT69 (+0,088), SENS3 (+0,113), TUM (+0,174), Greatest Hits (+0,174), Phone F (+0,127) et Phone pilot (+0,228) ;
  - il est égal sur LMT108 (+0,016 [−0,000 ; 0,034]) et sur Cluster (−0,005).
- **Hors téléphones** : +0,093 [0,082 ; 0,105].
- **Téléphones** : +0,178 [0,098 ; 0,267], à lire avec prudence, puisque ces jeux n'ont que 4 et 5 surfaces.
- **Rapportés** :
  - DEVSUP +0,043 [0,012 ; 0,081] ; CLAP +0,086 [0,052 ; 0,120] ; J17a +0,014 [−0,008 ; 0,036] ;
  - J16M − DEVJ6 : −0,011 [−0,026 ; −0,000] ;
  - DEVJ6 est au-dessus de CLAP en moyenne (0,773 contre 0,744), mais ce n'est pas un test pré-enregistré.
- **Jumelles entre LMT69 et LMT108** (même matériau, deux dispositifs) : tous les encodeurs sont proches du hasard (0,34 à 0,48), aucun écart significatif contre RAND. Même CLAP n'y arrive pas nettement.
- **Lecture** :
  - l'invariance apprise sur Devillard (même texture, autre personne) **se transfère** comme représentation d'**identité de surface** à d'autres dispositifs : +10 points sur un CNN aléatoire en moyenne, et elle bat la supervision Devillard ;
  - l'échec du LODO vient donc surtout de la **tâche** : la famille de matériau est une catégorie plus abstraite que l'identité de surface ;
  - mais le transfert reste **à l'intérieur de chaque dispositif** : apparier la même matière entre deux dispositifs (jumelles) ne marche pas ;
  - c'est cohérent avec la part « jeu » qui domine les représentations.
- **J17a** (modèle de rotation 0, tête MLP) se transfère mal : sa tête MLP spécialise la représentation sur Devillard.

## 17/12 13:50 UTC : RX-Hard et RX-Family (plan cbd706d, représentations RX sauvegardées, cosinus seul), `results/physical_jepa/rx/RX2_*`

- **Exclusions** :
  - **RX-Hard** : Phone F et Phone pilot entièrement, car aucune famille n'a 3 surfaces à 2 enregistrements ou plus (Phone pilot : polymère 2, autres 1). Toutes les familles des 6 autres jeux sont éligibles.
  - **RX-Family** : Phone F, dont chaque famille n'a qu'une surface. Phone pilot n'est éligible que par le polymère (2 surfaces).

**RX-Hard** (3 candidats de la même famille, hasard 0,333), moyenne des 6 jeux :

| RAND | DEVJ6 | J16M | DEVSUP | J17a | CLAP |
|---|---|---|---|---|---|
| 0,633 | **0,724** | 0,719 | 0,664 | 0,632 | 0,704 |

- **Critère : RÉUSSI.**
  - DEVJ6 − RAND : **+0,091 [0,077 ; 0,106]** ;
  - J16M − RAND : +0,086 [0,072 ; 0,100].
- **Par jeu**, DEVJ6 contre RAND :
  - TUM : +0,207 ;
  - Greatest Hits : +0,159 ;
  - SENS3 : +0,099 ;
  - LMT69 : +0,076 ;
  - LMT108 : +0,015, non significatif ;
  - Cluster : −0,008, non significatif.
- **Conclusion** : l'encodeur distingue vraiment les surfaces à l'intérieur d'une même famille. Le gain de RX ne venait pas de la famille.

**RX-Family** (retrouver une autre surface de la même famille parmi 3 familles, hasard 0,333) :

| Jeu | RAND | DEVJ6 | J16M | CLAP |
|---|---|---|---|---|
| Cluster | 0,423 | 0,413 | 0,413 | 0,440 |
| LMT108 | 0,517 | 0,510 | 0,494 | 0,495 |
| LMT69 | 0,564 | 0,586 | 0,567 | 0,621 |
| SENS3 | 0,391 | 0,394 | 0,390 | 0,361 |
| TUM | 0,333 | 0,360 | 0,360 | 0,365 |
| Greatest Hits | 0,366 | 0,392 | 0,402 | 0,458 |
| Phone pilot (polymère seul) | 0,997 | 1,000 | 0,997 | 0,756 |
| **Moyenne des 7** | 0,513 | 0,522 | 0,517 | 0,499 |
| *Supplémentaire : Colleague phone* | 0,660 | 0,716 | 0,720 | 0,732 |
| *Supplémentaire : Freesound* | 0,364 | 0,435 | 0,422 | 0,487 |

- **Critère : ÉCHEC.**
  - DEVJ6 − RAND : +0,009 [−0,004 ; 0,022] ;
  - J16M − RAND : +0,004 [−0,010 ; 0,019].
  - Hors téléphones : +0,010 [−0,006 ; 0,025].
- **Gains par jeu, petits** : TUM +0,027, Greatest Hits +0,026 à +0,036, Freesound +0,071 (supplémentaire). Tous restent à 0,36 à 0,44 en absolu.
- **Phone pilot** est saturé (RAND 0,997), donc non informatif.
- **CLAP** :
  - meilleur sur la famille hors téléphones : +0,024 [0,007 ; 0,040] sur RAND ;
  - Greatest Hits : +0,092 ; Freesound : +0,123.
- **Niveau absolu** : tous les encodeurs sont au-dessus du hasard en moyenne, RAND compris (0,43 hors téléphones). La similarité acoustique brute porte un peu de famille, et le JEPA n'y ajoute rien de significatif.
- **Lecture** :
  - même à l'intérieur d'un dispositif, la représentation JEPA ne regroupe pas les surfaces d'une même famille mieux qu'un CNN aléatoire ;
  - **l'hypothèse « la famille est trop abstraite » est renforcée** : l'encodeur apprend l'identité des surfaces (RX, RX-Hard), pas leur catégorie.
