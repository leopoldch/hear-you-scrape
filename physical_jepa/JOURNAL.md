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
