# Physical JEPA : plan verrouillé, partie 1 (J6, J7, référence supervisée)

**Verrouillé le 15/12/2026, avant tout résultat de J6 ou de J7.** Référence : `PHYSICAL_JEPA_MISSION.md`. Ce qui
s'y oppose ici est une erreur de ma part, et c'est la mission qui l'emporte. Toute modification après un résultat sera
datée et justifiée dans `physical_jepa/JOURNAL.md`, et ne touchera jamais un seuil.

Ce qui est déjà acquis et ne sera pas refait :
- J0, J0-apparié et J5 (têtes CLAP et CNN, 19 et 20 jumelles). La ligne J5 est fermée par la règle d'arrêt (`PHYSICAL_LEJEPA_2026-12-15.md`, 15/12 14:50).
- L'inventaire et le graphe (`results/physical_jepa/{inventory,graph}`).

Statut : **étude comparative exploratoire**. Les résultats LODO du banc sont déjà connus. Une validation confirmatoire demandera de nouvelles acquisitions (§13 de la mission).

## 1. Encodeur, prédicteur, perte (communs)

- **Encodeur E1** = le CNN de `lodo/lejepa_cnn.py` : log-mel 64 bandes, 4 blocs conv, sortie de 256 dimensions. C'est la représentation évaluée.
- **Projecteur** : MLP 256 → 1 024 → 1 024 → 128, avec BatchNorm et ReLU.
- **Fenêtres** : celles du banc (0,5 s, 16 kHz, `cache/sound_windows.npz` et autres, via `mixed_sources.load_everything`). On n'utilise que les surfaces du banc : les arêtes vers des surfaces hors banc sont retirées et comptées.
- **Prédicteurs (§5.2)** :
  - P0 = identité. C'est l'alignement direct, comme LeJEPA.
  - P1 = MLP résiduel à deux couches, z + W2·GELU(W1·z), cachée 512, sur l'espace projeté (128).
  - P2 = P1 modulé par FiLM, avec le contexte du dispositif de la vue prédite. **Contexte du dispositif d = la moyenne des projections d'un tirage de 32 fenêtres d'AUTRES surfaces de d** (sans gradient), tiré à chaque pas.
- **Perte (§5.3)** :
  - L_pred = ½ [‖P(z_A, c_B) − z_B‖² + ‖P(z_B, c_A) − z_A‖²] / 128, pondérée par les poids des arêtes : Σ w_i L_i / Σ w_i.
  - Plus λ · SIGReg sur z_A et z_B (avant le prédicteur), avec λ = 0,02.
  - SIGReg est recopié de `stable_pretraining` (`lodo/lejepa_heads.py`). Avec P0, c'est la perte J5 : la moyenne des deux vues comme centre, au facteur ½ près.
- **Entraînement (§9)** :
  - AdamW, lr 1e-3, weight decay 0,05 ;
  - lr en cosinus avec 5 % de warmup ;
  - lots de 128 paires, 3 000 pas, clipping 1,0 ;
  - bf16 en autocast sur le GPU ;
  - graines 0, 1, 2 ;
  - on garde le dernier état (aucune sélection sur une cible).
- **Reprise** : chaque run (bras, cible, graine) écrit son fichier ; un fichier existant est sauté.
- **Test de forme de 20 pas** avant chaque bras.

## 2. Expériences

| ID | Paires positives | Prédicteur | Données |
|---|---|---|---|
| J0m-P1 | contrôle C2 de J6 : deux fenêtres d'un même enregistrement, mêmes surfaces jumelles | P1 | jumelles LMT69 et LMT108 (20) |
| J6-P1 | même surface jumelle, LMT69 ↔ LMT108 | P1 | idem |
| J6-P2 | idem | P2 | idem |
| J7a | arêtes A + B du graphe du pli (même surface physique entre dispositifs ; même objet nommé, outils différents dans un téléphone) | P0 | graphe du pli |
| J7b | A + B + C (plus « même matériau précis, objets différents ») | P0 | graphe du pli |
| J7b-w | J7b, tirage pondéré par la confiance (au lieu d'uniforme par paire de dispositifs) | P0 | graphe du pli |
| J7c | J7b + D | P0 | **non calculable** : D est vide (aucune propriété comparable entre jeux). On l'écrit, on ne le lance pas. |
| J7d | E seulement (même famille, deux jeux différents) : contrôle faiblement supervisé | P0 | sources du pli |
| C1 | paires aléatoires : pour J7b, le partenaire de chaque surface est remplacé par une surface au hasard du même dispositif partenaire (mêmes paires de dispositifs, même budget) | P0 | graphe du pli |
| C2 | contrôle apparié de J7b : mêmes surfaces, paires intra-enregistrement | P0 | surfaces touchées par J7b |
| SUP | référence supervisée (§8) : même encodeur, mêmes fenêtres sources que C2, même budget, entropie croisée sur la famille (tête linéaire 256 → 4), équilibrée par famille | — | surfaces touchées par J7b |

- **Tirage hiérarchique (§4.4)**, pour J7a, J7b, C1 et C2 : une paire de dispositifs (uniforme), puis un niveau présent pour cette paire (uniforme), puis une arête, puis un enregistrement de chaque surface, puis une fenêtre de chaque.
- **J7b-w** : tirage d'une arête avec une probabilité proportionnelle à son poids (A 1,0, B 1,0, C 0,6), puis enregistrement et fenêtre.
- **J7d** : une paire de jeux, une famille commune, une surface de chaque, puis enregistrement et fenêtre.
- **Arêtes B** : les deux vues sont deux enregistrements du même objet faits avec deux outils différents. Les « dispositifs » de B sont les couples (téléphone, outil).

## 3. Évaluation (identique pour toutes les expériences)

- **Pour chaque cible des 10** (Cluster, LMT108, LMT69, SENS3, TUM, Greatest Hits, Freesound, téléphone pilote, téléphone du collègue, Phone F) :
  - le graphe est reconstruit sans la cible et sans son partenaire (LMT69 ↔ LMT108) ;
  - l'encodeur est appris sur les sources seules.
  - Un pli sans paire valide est écrit « non calculable ». Les comparaisons se font alors sur l'intersection exacte des cibles, avec la couverture indiquée.
- **Lecture** : encodeur gelé, puis un vecteur par enregistrement (moyenne des fenêtres), puis la sonde de L7 (logistique C = 0,1, équilibrée, StandardScaler) apprise sur les enregistrements d'entraînement de `lodo.split_for(cible)`.
  - **Inductif** : aucune statistique de la cible ; le StandardScaler est ajusté sur les sources.
  - **Transductif** : chaque jeu, cible comprise, est centré sur sa propre moyenne avant la sonde. Aucune étiquette n'est utilisée.
  - Les deux sont rapportés séparément, jamais mélangés.
  - **Sortie stricte à 4 familles (lecture principale)** ; la convention historique (familles présentes) est rapportée à côté.
- **Mesures** :
  - balanced accuracy matériau ;
  - précision de la sonde « jeu » (5 plis groupés par surface) ;
  - part de variance du jeu et part de variance de la famille (sur les vecteurs par enregistrement de tout le banc, avec un encodeur appris sans pli) ;
  - retrouvaille des jumelles (percentile, sur les 20 jumelles, 5 plis, comme pour J5) ;
  - rang effectif (exponentielle de l'entropie des valeurs singulières normalisées) ;
  - CKA linéaire LMT69 ↔ LMT108 sur les jumelles.
- **Intervalles** : bootstrap apparié par objet physique (la surface ; pour Greatest Hits, la vidéo), 2 000 tirages, moyenne des 3 graines.

## 4. Critères

**Classement (seuils inchangés du plan LODO)**, contre L0, en lecture stricte à 4 sorties et séparément en inductif et en transductif :
- Public-6 ≥ 0,50 ;
- Hard (Cluster, SENS3, TUM) ≥ 0,40 ;
- Worst ≥ 0,35 ;
- gain Macro ≥ +0,05 avec une borne basse > 0 ;
- au moins 7 cibles sur 10 améliorées.

On rapporte aussi le gain contre la meilleure référence qui utilise exactement les mêmes données (C2 et SUP).

**Scientifique :**
- **J6** (apport du prédicteur) : J6-P1 ou J6-P2 bat J0m-P1 si la retrouvaille des jumelles s'améliore (borne basse de la différence appariée > 0), si la part du jeu baisse et si la part de la famille ne baisse pas.
- **J7 (H1)** : J7b bat C1 **et** C2 en balanced accuracy LODO (Macro strict, borne basse > 0, sur l'intersection des cibles calculables), sans baisse de la part de la famille.
  - J7a et J7d permettent de séparer l'apport des correspondances exactes de celui de la famille seule.
  - Si J7d fait aussi bien que J7b, le gain vient de la supervision faible, pas des correspondances physiques.
- **Une baisse de l'information sur le dispositif sans gain sur la matière n'est pas un succès.**

## 5. Ordre et budget

1. **J6 et J0m-P1** : alignement des jumelles (5 plis × 3 graines × 3 bras) et information sur le capteur. Pas de lecture LODO, car les jumelles disparaissent dans les plis LMT et le prédicteur n'est pas évalué en classification.
2. **J7a, J7b, J7b-w, J7d, C1, C2, SUP** : LODO, 10 cibles × 3 graines (environ 3 min par run sur la tranche MIG), puis les mesures de représentation.
3. Si J6 montre un apport du prédicteur, J7b-P1 ou J7b-P2 sera pré-enregistré à part.
4. E2 (CNN 1D + Transformer) seulement pour confirmer un résultat intéressant, pré-enregistré à part.

## Ajout daté du 15/12/2026, 11:00 EST : J7c (niveau D), EN ATTENTE DE LA CONFIRMATION DE LÉO

Cet ajout est écrit avant tout résultat de J7c, alors que J7 est en cours. Il ne change rien aux bras J7a, J7b, J7b-w, J7d, C1, C2 et SUP, ni aux seuils. **Il ne sera lancé que sur le « oui » de Léo.**

- **Source** : `cache/measured_friction.csv` (un coefficient de frottement par surface).
- **Groupe D** : seuls les jeux entre lesquels le frottement se transfère d'après RESULTS.md §7 (proposition relayée par la session de Léo, 15/12).
  - Inclus : HaTT, LMT69, SENS3, et Devillard s'il arrive.
  - Exclus : TUM et Cluster, dont le transfert est inversé (TUM→SENS3 −0,55, Cluster −0,52). Ils restent hors de D.
  - Sur le hub, seuls LMT69 et SENS3 ont du son dans le banc, donc D ne relie aujourd'hui que LMT69 ↔ SENS3.
- **Règle d'arête D**, fixée avant de regarder les paires :
  - deux surfaces de deux jeux différents du groupe D, de la même famille du banc ;
  - le frottement est converti en rang centile à l'intérieur de chaque jeu (les échelles absolues diffèrent selon le protocole) ;
  - |Δ rang centile| ≤ 0,05 ;
  - poids 0,3, celui de la mission.
- **J7c** = le tirage hiérarchique de J7b (A + B + C) plus le niveau D, avec P0, 10 cibles × 3 graines, et la même lecture et les mêmes critères que J7b.
  - D disparaît dans les plis LMT108, LMT69 et SENS3, où il ne reste au plus qu'un jeu du groupe.
  - **Comparaison principale** : J7c contre J7b sur l'intersection des cibles où D existe (ne contient pas 0 → effet de D). Les contrôles C1 et C2 restent ceux de J7.
- **Test de forme** avant le run : nombre d'arêtes D, appariement des noms de `measured_friction.csv` avec les surfaces du banc (les noms non appariés sont comptés et écrits).

### Confirmation et précisions de J7c (15/12, 12:30 EST, avant tout résultat de J7c)

- **Confirmé par Léo le 15/12 à 17:15 UTC** (« oui go on continues et le but c'est de respecter les plans au mieux », relayé par sa session). Groupe D : HaTT, LMT69, SENS3, Devillard ; TUM et Cluster exclus.
- **Ce qui entre réellement dans J7c**, sur les fenêtres du banc, mêmes 10 cibles que J7b :
  - HaTT n'a pas de son (accélération, force et position seulement) : aucune arête audio.
  - Devillard n'est pas dans les fenêtres du banc : l'ajouter changerait le jeu d'entraînement de J7c par rapport à J7b et casserait la comparaison. Il sera traité dans un ajout séparé.
  - Les arêtes D de J7c sont donc LMT69 ↔ SENS3. Les noms de `measured_friction.csv` correspondent aux identifiants du banc : 20 sur 20 pour LMT69, 30 sur 30 pour SENS3.
- **Calcul du rang centile** : sur toutes les surfaces du jeu dans `measured_friction.csv` (69 pour LMT69, 50 pour SENS3), pas seulement celles du banc.
- **Tirage** : le tirage hiérarchique de J7b, où D devient un niveau de plus pour la paire de dispositifs LMT69–SENS3.
- **Lancement** après la fin de J7 et des mesures. Test de forme sur Cluster, avec comptage des arêtes D par pli.

## Ajout daté du 15/12/2026, 13:15 EST : Devillard (J6-Dev maintenant, J9-Dev après J8)

Cet ajout est écrit avant tout run qui utilise Devillard. Il ne change aucun bras de J6 ni de J7.

**Données** : `~/hys-prep/devillard/windows.npz`, produit par `physical_jepa/prep_devillard.py`.
- 10 personnes × 10 textures × 5 essais × 16 fenêtres de 0,5 s, soit 8 000 fenêtres.
- Canal son 0 (micro dirigé vers la texture) et canal de vibration 2, à 16 kHz, chaque fenêtre divisée par son RMS.
- Les noms des textures viennent de Fig. 2 de Sci Data 2025.

### J6-Dev : même surface, autre doigt (question de J6 avec de vraies correspondances nombreuses)

- **Encodeur** : E1 appris depuis zéro sur le son de Devillard seul, avec le même projecteur, la même SIGReg (λ = 0,02), le même optimiseur et le même budget que J6 (3 000 pas, 128 paires). P0, car J6 n'a montré aucun apport du prédicteur.
- **Bras** :
  - Dev-J0m : deux fenêtres du même essai (contrôle apparié) ;
  - Dev-J5 : même texture, deux personnes différentes ;
  - Dev-C1 : texture au hasard, personne différente (mêmes marges) ;
  - Dev-SUP : entropie croisée sur les 10 textures, même encodeur et même budget, pour situer l'apport des paires par rapport à la supervision directe.
- **Plis** : 5 plis de personnes (2 personnes tenues à l'écart), graines 0, 1 et 2. Les personnes tenues à l'écart ne servent jamais à l'entraînement.
- **Mesure principale** : reconnaissance de la texture pour les personnes tenues à l'écart.
  - Un vecteur moyen par essai ; plus proche centroïde (cosinus) parmi les 10 textures, centroïdes calculés sur les essais des personnes d'entraînement ; hasard 0,10.
  - Balanced accuracy, intervalle par bootstrap apparié sur les cellules (texture, personne), 2 000 tirages, moyenne des 3 graines.
- **Mesures secondaires** :
  - part de variance de la personne (l'équivalent du « dispositif » ici) ;
  - sonde « personne » (5 plis groupés par texture) ;
  - rang effectif.
- **Critère** : Dev-J5 bat Dev-J0m ET Dev-C1 si la différence appariée a une borne basse > 0. Il est rapporté à côté de Dev-SUP.
  - Une baisse de l'information sur la personne sans gain sur la texture n'est pas un succès.
- **Limite connue** : Dev-J5 utilise l'identité de la texture pour former ses paires, donc c'est une supervision faible. La question est de savoir si l'alignement de vues se généralise à de nouveaux doigts aussi bien que la supervision, pas s'il bat le hasard.

### J9-Dev : son ↔ vibration du même contact (après J8, ordre §14 de la mission)

- **Deux encodeurs E1 appris depuis zéro**, un pour le son (canal 0) et un pour la vibration (canal 2), chacun avec son projecteur.
- **Perte** : L_AV = ½ [‖P_a→v(z_a) − z_v‖² + ‖P_v→a(z_v) − z_a‖²] / 128, avec P = P1 (MLP résiduel), plus SIGReg sur z_a et z_v.
- **Bras** :
  - synchrones (même fenêtre temporelle) ;
  - même surface, autre essai de la même personne ;
  - paires au hasard (contrôle).
- **Plis et mesure** : les mêmes que J6-Dev, appliqués à l'encodeur du son seul. Le son est la seule entrée à l'inférence.
- **Mesure secondaire** : retrouver la vibration synchrone parmi 64 fenêtres, chez les personnes tenues à l'écart.
- **Critère** : les paires synchrones battent les paires au hasard et les paires « même surface », avec une borne basse > 0.

## Ajout daté du 15/12/2026, 16:50 EST : J8 (représentation factorisée, mission §6), avant tout run de J8

État de départ, connu au moment d'écrire : H1 n'est pas soutenue sur le banc (J7b ne bat ni C1 ni C2), et J6-Dev passe sur Devillard. La mission (§6.6) demande d'ajouter les pertes une à une : J8a, puis J8b, puis J8c.

**Contrainte de données** : les fenêtres Cluster du banc (« Cluster 0 k ») ne portent ni vitesse, ni force, ni direction : la correspondance avec les fichiers bruts n'est pas connue.
- Le geste u n'est donc mesuré que pour Devillard (force normale et vitesse du doigt par fenêtre ; pas d'angle) et pour les données brutes de Cluster (hors banc).
- J8a se fait sur le banc, sans geste. J8b et J8c se font sur Devillard. Un J8b sur Cluster brut demandera un ajout séparé.

### J8a : matière et dispositif, banc LODO (10 cibles × 3 graines)
- **Encodeur E1** (sortie 256), avec deux têtes linéaires :
  - z_mat de 128 dimensions ;
  - z_setup de 64 dimensions.
  - Le projecteur JEPA (256 → 1 024 → 1 024 → 128) donne z, la représentation de l'observation complète.
- **Contexte du dispositif B** : moyenne des z_setup de K = 8 fenêtres de 8 surfaces différentes de B. Ces surfaces sont toujours autres que celle à prédire (§6.2), et jamais prises dans la cible du pli. Le contexte est calculé avec gradient (c'est la branche dispositif qui apprend).
  - Dispositif = le jeu ; pour Phone pilot et Phone F, le jeu aussi.
- **Prédicteur** : MLP 192 → 512 → 128 (GELU), qui prend [z_mat^A, c_B] et prédit z_B (et réciproquement).
- **Perte** = L_pred + 0,5 L_mat + 0,02 SIGReg(z_A, z_B) :
  - L_pred = ½ [‖P(z_mat^A, c_B) − z_B‖² + ‖P(z_mat^B, c_A) − z_A‖²] / 128 ;
  - L_mat = ‖z_mat^A − z_mat^B‖² / 128.
  - Pas de décorrélation, pas de perte « dispositif », pas de perte « geste ».
- **Paires** : le tirage de J7b (A + B + C, même budget : 3 000 pas, 128 paires).
- **Lecture** : celle du plan §3, mais la sonde ne voit **que z_mat**.
- **Bras** :
  - J8a ;
  - J8a-C1 (paires au hasard de C1, même architecture et même perte).
- **Critère** : J8a bat J7b ET J8a-C1 en Macro strict transductif (borne basse > 0, intervalle apparié), avec une part du jeu dans z_mat plus basse que dans J7b et une part de la famille qui ne baisse pas.
- **Vérification des amplitudes (§6.6)** avant le run, sur les sources du pli Cluster, 200 pas :
  - normes des gradients de chaque terme sur l'encodeur ;
  - si un terme pondéré dépasse 10 fois L_pred, ou reste sous un dixième de L_pred, son coefficient est divisé ou multiplié par 10 une seule fois, et c'est noté ici avant le run.
  - Aucun score n'est regardé à cette étape.

### J8b et J8c : avec le geste, sur Devillard (même découpage et même mesure que J6-Dev)
- **Geste** : u = [log(v + ε), log(F + ε), masque], avec v la vitesse et F la force mesurées sur la fenêtre cible. Il n'y a pas d'angle mesuré.
  - Le geste entre dans le prédicteur, jamais dans l'encodeur, et il vient de la fenêtre cible (§6.3 : pas extrait du signal cible).
- **Contexte** : K = 8 fenêtres de la même personne que B, sur d'autres textures que celle à prédire.
- **Paires** : les mêmes que Dev-J5 (même texture, autre personne).
- **Bras** :
  - Dev-J8a : J8a sur Devillard, sans geste ;
  - Dev-J8b : Dev-J8a avec u dans le prédicteur, plus 0,1 L_action (Huber de û, prédit depuis z_setup, contre u ; métadonnée source déclarée) ;
  - Dev-J8c : Dev-J8b plus 0,01 L_decorr (covariance entre z_mat et z_setup).
- **Critère** : comparaisons appariées sur la texture reconnue chez de nouvelles personnes, à partir de z_mat :
  - Dev-J8b contre Dev-J8a (apport du geste) ;
  - Dev-J8c contre Dev-J8b (apport de la décorrélation) ;
  - chaque bras contre Dev-J5 (J6-Dev, déjà mesuré).
  - Un gain doit avoir une borne basse > 0.
  - On rapporte aussi la part de la personne dans z_mat, et la prédiction de v et F depuis z_mat comparée à z_setup : un z_mat qui code le geste est un raccourci.

### J8a : vérification des amplitudes (15/12, 17:30 EST, avant le run, aucun score regardé)
- Pli Cluster, 200 pas. Norme moyenne du gradient de chaque terme pondéré sur l'encodeur :
  - L_pred : 0,577 ;
  - 0,5 L_mat : 0,066, soit 0,115 fois L_pred ;
  - 0,02 SIGReg : 0,754, soit 1,3 fois L_pred.
- Tous les termes sont dans la bande [0,1 ; 10] × L_pred : **les coefficients de la mission sont gardés** (1 ; 0,5 ; 0,02).
- Lignes autorisées pour le contexte et l'entraînement : celles de J7, c'est-à-dire tous les jeux sauf la cible et son partenaire. C'était `lodo.split_for` dans la première version, corrigé au test de forme.
- Fichier : `results/physical_jepa/J8a_amplitudes.csv`.

### J8b et J8c (Devillard) : vérification des amplitudes (15/12, 18:20 EST, avant le run, aucun score regardé)
- Pli de personnes 0, bras Dev-J8c (tous les termes), 200 pas. Norme du gradient de chaque terme pondéré sur l'encodeur :
  - L_pred : 0,622 ;
  - 0,5 L_mat : 0,032, soit 0,051 fois L_pred ;
  - 0,02 SIGReg : 0,804, soit 1,29 fois L_pred ;
  - 0,1 L_action : 0,027, soit 0,044 fois L_pred ;
  - 0,01 L_decorr : 0,041, soit 0,065 fois L_pred.
- Le geste est mesuré dans 7 522 fenêtres sur 8 000 ; les autres sont masquées.
- **Règle appliquée, une seule fois** : les termes sous 0,1 × L_pred ont leur coefficient multiplié par 10.
  - Sur Devillard : **L_mat 5, L_action 1, L_decorr 0,1** ; SIGReg reste à 0,02.
  - Le banc (J8a) garde 0,5 pour L_mat, puisque sa vérification était dans la bande.
- Fichier : `results/physical_jepa/J8dev_amplitudes.csv`.
- Lancement : après J8a et ses mesures (même GPU).

## Ajout daté du 16/12/2026, 01:45 EST : J10-TUM (cross-action, frottement ↔ tapotement), avant tout run de J10

État de départ connu : J6-Dev passe ; J8 et J9-Dev échouent (les paires synchrones son ↔ vibration apprennent surtout le geste).

**Données** : TUM, `~/hys-prep/tum/*.npz`.
- 372 enregistrements, soit 187 surfaces × 2 instances, avec le son de frottement (`sound`, 1 s à 44,1 kHz) ET le son de tapotement à la pointe acier (`soundTapSteelTooltip`, 5 s).
- Classe de matériau TUM (`class`, 8 valeurs) : 1 177, 6 56, 2 48, 3 39, 7 24, 8 12, 4 8, 5 8. C'est la seule étiquette de matière disponible pour toutes ces surfaces (les familles du banc manquent pour 105 surfaces TUM).
- Fenêtres de 0,5 s à 16 kHz, chacune divisée par son RMS :
  - frottement : 3 fenêtres par enregistrement (départs à 0, 0,25 et 0,5 s) ;
  - tapotement : les 4 fenêtres les plus énergétiques parmi 10 fenêtres consécutives.

**Encodeurs** : deux E1 appris depuis zéro (frottement, tapotement), avec leurs projecteurs. Prédicteurs P1 dans les deux sens, plus 0,02 SIGReg sur chaque côté. Mêmes optimiseur, budget et graines que J9-Dev.

**Bras** :
- CA-tap : fenêtre de frottement ↔ fenêtre de tapotement du même enregistrement (§7.2) ;
- CA-slide : frottement ↔ frottement de l'autre instance de la même surface, un seul encodeur, perte LeJEPA de J5. C'est le même type de vue sans tapotement ;
- CA-random : frottement ↔ tapotement d'un enregistrement au hasard (contrôle).

**Plis et mesure** :
- 5 plis de surfaces (graine 0) ; les surfaces tenues à l'écart ne servent jamais à l'entraînement.
- Seul l'encodeur de frottement est évalué : aucun tapotement à l'inférence.
- Un vecteur moyen par enregistrement ; plus proche centroïde (cosinus) des 8 classes, centroïdes sur les surfaces d'entraînement ; balanced accuracy sur les surfaces tenues à l'écart.
- Bootstrap apparié par surface, 2 000 tirages, moyenne des 3 graines.

**Critère** : CA-tap bat CA-random ET CA-slide (borne basse > 0). Il faut battre CA-slide pour conclure que le tapotement apporte plus qu'une autre vue de frottement.

**Limite** : TUM seul, une seule pointe, et des classes déséquilibrées (la balanced accuracy compense). C'est un diagnostic hors banc, comme J6-Dev et J9-Dev.

## Ajout daté du 16/12/2026, 03:45 EST : J11 (têtes de propriétés physiques, mission §7.3), avant tout run de J11

**Propriétés mesurées sur les surfaces du banc** :
- frottement (`cache/measured_friction.csv`) : Cluster 72/72, LMT69 20/20, SENS3 30/30, TUM 116/117 ; aucun pour LMT108, Greatest Hits, Freesound et les téléphones ;
- densité : TUM 117/117 (`measured_density` de l'inventaire).
- Cibles de régression : log de la propriété, **centré-réduit à l'intérieur de chaque jeu**, parce que les protocoles diffèrent (même logique que le niveau D). Le jeu ne peut donc pas servir de raccourci : sa moyenne est nulle par construction.
- Une mesure absente est masquée, jamais remplacée par 0 (§7.3).

**J11** = J7b (mêmes paires, même perte LeJEPA, même budget) + 0,1 × Huber masqué(frottement) + 0,1 × Huber masqué(densité).
- Têtes linéaires 256 → 1 sur la sortie de l'encodeur. La propriété d'une fenêtre est celle de sa surface.
- Le pli retire la cible, donc ses propriétés aussi.
- Vérification des amplitudes avant le run, avec la même règle que J8 (bande [0,1 ; 10] × la perte LeJEPA, correction ×10 ou ÷10 une seule fois), sur le pli Cluster, 200 pas, sans regarder aucun score.

**J11-shuf** (contrôle) : comme J11, mais les valeurs de propriété sont permutées entre les surfaces de chaque jeu (graine fixe 0). Les marges sont les mêmes, la physique est cassée.

**Lecture** : celle du plan §3, 10 cibles × 3 graines, sur la sortie 256.

**Critère** :
- J11 bat J7b ET J11-shuf en Macro strict transductif (borne basse > 0), sans baisse de la part de la famille.
- **Secondaire** : Spearman entre le frottement prédit par la tête et le frottement mesuré, sur les surfaces de la cible (cibles Cluster, LMT69, SENS3 et TUM), comparé à J11-shuf.
- **Variables parasites (§7.3)** : le niveau RMS est retiré par la normalisation des fenêtres, et la moyenne du jeu par le centrage des cibles. La vitesse et la pression ne sont pas mesurées sur le banc, ce qui est une limite déclarée.

### J11 : vérification des amplitudes (16/12, 04:00 EST, avant le run, aucun score regardé)
- Pli Cluster, 200 pas. Norme moyenne du gradient de chaque terme pondéré sur l'encodeur :
  - LeJEPA (invariance + SIGReg) : 0,588 ;
  - 0,1 × frottement : 0,098, soit 0,17 × ;
  - 0,1 × densité : 0,160, soit 0,27 ×.
- Les deux termes sont dans la bande : **les coefficients restent à 0,1**.
- Couverture dans le pli Cluster : 6 144 fenêtres avec frottement et 468 avec densité.

## Ajout daté du 16/12/2026, 12:00 EST : suite J12 à J16 de Léo (`physical_jepa/jepa_suite_J12_J16_leo_2026-12-16.txt`)

Elle remplace l'ancien J12 (« combinaison »), qui n'est pas lancé. Ordre : J12, J14, J15, J13, J16. Chaque essai est pré-enregistré ici avant son run. Tout est appris depuis zéro, sans CLAP en entrée.

### J12 : double généralisation sur Devillard (nouvelle personne ET nouvelle texture), avant tout run

- **Partitions** : 10 rotations, chacune tenant à l'écart 2 personnes × 3 textures.
  - La rotation r prend le pli de personnes r mod 5 (les plis de J6-Dev).
  - Les triplets de textures sont tirés une fois avec la graine 0, de sorte que chaque texture soit tenue à l'écart 3 fois sur les 10 rotations.
  - **Entraînement** sur les 8 autres personnes × les 7 autres textures uniquement. Encodeur gelé ensuite.
- **Tâche (retrieval à 3 candidats)** : pour chaque essai d'une personne tenue à l'écart (A) sur une texture tenue à l'écart, les candidats sont 3 essais de l'autre personne tenue à l'écart (B), un par texture tenue à l'écart.
  - Pour chaque indice d'essai k = 0 à 4, le candidat de chaque texture est l'essai k de B.
  - Dans les deux sens (A → B et B → A).
  - Vecteur moyen par essai, cosinus, top-1. Hasard 1/3.
- **Bras** (même budget de 3 000 pas × 128 paires, graines 0 à 2) :
  - J12-J6 : même texture, autre personne (paires de Dev-J5) ;
  - J12-J0 : deux fenêtres du même essai ;
  - J12-SUP : entropie croisée sur les 7 textures d'entraînement ;
  - J12-RAND : CNN E1 initialisé au hasard, non entraîné (graines 0 à 2) ;
  - J12-E2 : les paires de J12-J6 avec l'encodeur E2 de la mission (§5.1) :
    - tokenizer CNN 1D multirésolution, noyaux 15, 63 et 255, pas de 64, soit 125 tokens de 128 ;
    - Transformer de 4 couches, 4 têtes, feed-forward 512, dropout 0,1, encodage positionnel appris ;
    - pooling moyen, sortie 256.
- **Mesure** : top-1 moyen. Bootstrap apparié sur les cellules (rotation, personne requête, texture), 2 000 tirages, moyenne des 3 graines.
- **Critères** :
  - **Apprentissage** : J12-J6 bat J12-J0 ET J12-RAND (borne basse > 0).
  - **Question principale de Léo** : J12-J6 contre J12-SUP. « J6 bat la supervision » si la borne basse est > 0.
  - **E2** : J12-E2 contre J12-J6 (confirmation par la seconde architecture), différence et intervalle rapportés.
- **Rang** : rang effectif des vecteurs d'essai de test rapporté pour chaque bras.
- **Règle d'arrêt** : si J12-J6 ne bat pas J12-RAND, la représentation n'apprend rien de transférable à de nouvelles textures. On l'écrit et on passe à J14 sans retoucher J12.

### J14 : LeJEPA multi-vues sur Devillard (K personnes par texture), avant tout run de J14 (écrit pendant J12, sans en avoir lu de résultat agrégé)

- **Perte** : pour chaque groupe g de K fenêtres de la même texture, chacune d'une personne différente (personnes d'entraînement), (1/K) Σ ‖z_i − z̄_g‖² + 0,02 SIGReg sur toutes les vues du lot. Projecteur et E1 comme J6-Dev.
- **Budget d'observations constant** : 256 fenêtres par pas (soit 256/K groupes), 3 000 pas, graines 0 à 2.
  - K = 2 reproduit Dev-J5 et J12-J6 au facteur ½ de la perte près.
  - K ∈ {2, 4, 6, 8}. Avec 8 personnes d'entraînement par texture, K = 8 prend toutes les personnes disponibles.
  - Dans un groupe, chaque personne fournit une fenêtre d'un essai pris au hasard.
- **Évaluations** :
  - **Principale** : le protocole J12 (10 rotations, retrieval à 3 candidats, nouvelles personnes ET nouvelles textures) ;
  - **Secondaire** : le protocole J6-Dev (5 plis de personnes, textures connues, plus proche centroïde).
- **Critères** :
  - **« Plus de vues aident »** : K = 8 − K = 2 a une borne basse > 0 (bootstrap apparié, 2 000 tirages) sur le protocole J12.
  - On rapporte aussi la courbe (moyenne et intervalle pour chaque K), le Spearman entre K et le score par cellule, et chaque K contre J12-SUP.
  - **Effondrement** : le rang effectif des vecteurs d'essai de test est rapporté pour chaque K. Un rang < 10 est signalé comme effondrement, et ce K n'est pas compté comme un succès.
- **Puis** : un ajout séparé pour les autres jeux (LMT69 opérateurs, Cluster conditions, téléphones outils, TUM instances), après lecture du résultat Devillard.

### J15 : identités physiques fiables seulement, toutes les surfaces disponibles, un encodeur, une perte LeJEPA (avant tout run de J15, sans résultat agrégé de J12 ni de J14 lu)

**Paires positives** (jamais entre jeux, sauf les jumelles vérifiées). Liste de Léo :

| Groupe | Paire |
|---|---|
| Cluster | Même surface, autre enregistrement (direction, vitesse et force différentes) |
| LMT69 | Même texture, autre enregistrement (autre opérateur) |
| LMT108 | Même surface, autre enregistrement |
| SENS3 | Même surface, autre enregistrement |
| TUM | Même surface, autre instance |
| Phone pilot et Phone F | Même objet, autre outil (logique des arêtes B) |
| Devillard | Même texture, autre personne |
| Jumelles | LMT69 ↔ LMT108, les 20 vérifiées |

- **Exclus** : Freesound et Colleague phone (une seule prise par surface) et Greatest Hits, qui n'est pas dans la liste de Léo.

**Fenêtres** : celles du banc, plus des surfaces hors banc qui ne servent qu'à l'entraînement, jamais à la sonde.
- **Devillard** : micro, canal 0, 8 000 fenêtres de J6-Dev.
- **TUM hors des 4 familles** : toutes les surfaces TUM absentes du banc, `soundSteelTooltip`, préparées comme le banc (0,5 s à 16 kHz, RMS normalisé).
- **Cluster hors banc** : les 46 textures absentes du banc.
  - Audio débruité, 12 acquisitions par texture tirées avec la graine 0 parmi les 160 (direction, vitesse, force, répétition) ;
  - fenêtres de 0,5 s à 16 kHz, RMS normalisé.
- **Limite déclarée** : les sons hors banc de LMT69, LMT108 et SENS3 n'existent pas sur le hub (seulement leurs accéléromètres). Ils ne sont pas ajoutés.

**Pli LODO** : la cible et sa partenaire sont retirées de tout, surfaces hors banc comprises. Devillard n'est jamais une cible.

**Échantillonnage** :
- groupe uniforme parmi ceux du pli, puis surface uniforme, puis deux enregistrements différents de cette surface, puis une fenêtre de chacun ;
- 128 paires par pas, 3 000 pas, perte de J7b (centre + 0,02 SIGReg), graines 0 à 2.

**Bras** :
- **J15** : ci-dessus.
- **J15-C2** (contrôle) : mêmes groupes et surfaces, mais les deux fenêtres viennent du même enregistrement.
- **J15-bench** : J15 sans les fenêtres hors banc (Devillard, TUM et Cluster supplémentaires), pour mesurer l'apport des surfaces en plus.

**Lecture** : plan §3, 10 cibles × 3 graines, Macro strict transductif.

**Critères** :
- **Principal** : J15 bat J15-C2 ET J7b (borne basse > 0).
- **Contre L0** : seuils du plan.
- **Secondaire** : J15 contre J15-bench, puis les mesures (part du jeu, part de la famille, rang).

**Règle d'arrêt** : si J15 ne bat pas J15-C2, les identités fiables n'aident pas le banc. On l'écrit, sans retoucher J15.

### J13 : paires de conditions proches, aléatoires, très différentes, puis difficulté croissante (Devillard), avant tout run de J13 (sans résultat agrégé de J14 ni de J15 lu)

- **Conditions de chaque fenêtre** : vitesse et force de Devillard (`speed`, `force` dans windows.npz), standardisées à l'intérieur de chaque personne (la « source »).
- **Qualité** : les fenêtres avec |vitesse z| > 3 ou |force z| > 3 sont écartées de l'entraînement (acquisitions extrêmes). Le nombre écarté est rapporté.
- **Distance entre l'ancre i et un candidat j** (même texture, autre essai, fenêtres autorisées) : d = |Δv| + |ΔF| + 1[personne différente], soit α = β = γ = 1.
- **Bras** (perte de J6-Dev, 128 paires par pas, 3 000 pas, graines 0 à 2) :
  - **J13a, proches** : j uniforme parmi les candidats de l'ancre avec d ≤ son 25e centile ;
  - **J13b, aléatoires** : j uniforme parmi tous les candidats ;
  - **J13c, très différentes** : j uniforme parmi les candidats avec d ≥ leur 75e centile ;
  - **J13d, difficulté croissante** : au pas s, j uniforme dans la tranche de centiles [q ; q + 0,25] avec q = 0,75 × s / 3 000.
- **Évaluations** : protocole J12 (principal : nouvelles personnes et nouvelles textures, 10 rotations) et protocole J6-Dev (secondaire, 5 plis de personnes).
- **Critères** :
  - **Hypothèse de Léo** (« plus les conditions diffèrent, mieux c'est ») : J13c bat J13a (borne basse > 0, bootstrap apparié, 2 000 tirages) en protocole J12.
  - On rapporte aussi J13c contre J13b, J13d contre J13b, et chaque bras contre J12-SUP.

### J16 : JEPA hiérarchique à deux échelles (Devillard), avant tout run de J16 (sans résultat agrégé de J13 ni de J15 lu)

- **Séquence** : 8 fenêtres de 0,5 s d'un même essai, dans l'ordre du temps.
  - **Limite déclarée** : la préparation Devillard garde 16 fenêtres réparties sur l'essai, pas 4 s contiguës. La séquence couvre donc l'essai avec des trous.
  - En entraînement, une suite de 8 fenêtres consécutives parmi les 16, avec un début tiré au hasard.
  - En évaluation, les fenêtres 0 à 7 et 8 à 15 donnent deux séquences, dont on fait la moyenne par essai.
- **Encodeurs** (même durée observée) :
  - **J16** : E1 partagé sur chaque fenêtre (8 × 256), puis un Transformer temporel (2 couches, 4 têtes, d 256, feed-forward 512, dropout 0,1, 8 positions apprises), puis la moyenne, soit une sortie de 256 ;
  - **J16-mean** : le même E1, avec la moyenne des 8 vecteurs locaux (pas de Transformer).
- **Paires** : séquences de la même texture, d'une autre personne (J6 au niveau de la séquence).
  - Perte LeJEPA (centre + 0,02 SIGReg), projecteur 256 → 128.
  - 32 paires de séquences par pas (512 fenêtres), 3 000 pas, graines 0 à 2, les mêmes pour les deux bras.
- **Évaluations** : protocole J12 (principal) et protocole J6-Dev. Le vecteur d'essai est la moyenne de ses deux séquences.
- **Critères** :
  - J16 bat J16-mean (borne basse > 0, bootstrap apparié, 2 000 tirages) en protocole J12 ;
  - rapportés aussi : J16 contre J12-J6 (fenêtre seule) et contre J12-SUP.

### TR : transfert entre dispositifs d'encodeurs gelés (demande de Léo, 16/12 22:19 et 22:20 UTC), avant tout run de TR

**Question** : ce que J6 apprend entre doigts (Devillard) est-il une connaissance physique réutilisable sur d'autres dispositifs ?

**Encodeurs gelés, sortie 256 d'E1 sauf CLAP** :
- **TR-RAND** : E1 initialisé au hasard, graines 0 à 2.
- **TR-DEVSUP** : Dev-SUP tel quel (supervisé sur les 10 textures), entraîné sur les 10 personnes de Devillard, graines 0 à 2.
- **TR-DEVJ6** : Dev-J5 tel quel (même texture, autre personne), sur les 10 personnes, graines 0 à 2.
- Poids sauvegardés : `~/hys-models/tr/<bras>_<graine>.pt`.
- **J15** : valeurs déjà mesurées (`results/physical_jepa/lodo/J15`). Encodeurs par cible, avec les exclusions, pas de réentraînement.
- **TR-CLAP** : vecteurs CLAP gelés (`cache/lodo_frozen_clap.npy`, 512 d), même sonde.

**Sonde** : `train.probe` du plan §3, inchangée.
- Régression logistique C = 0,1, classes équilibrées, entraînée uniquement sur les sources autorisées de chaque cible (`lodo.split_for` : la cible et sa partenaire sont exclues), moyenne par enregistrement.
- Lectures strict transductive (principale) et strict inductive. 10 cibles × 3 graines. CLAP est déterministe : une seule graine, recopiée.

**Comparaisons** (bootstrap apparié par surface, `summary.py`, 2 000 tirages, Macro strict) :
- **Principale** : TR-DEVJ6 contre TR-RAND, et TR-DEVJ6 contre TR-DEVSUP.
- **Aussi rapportées** : TR-DEVSUP contre TR-RAND, J15 contre TR-DEVJ6, TR-CLAP contre TR-DEVJ6, et tous contre L0.
- **Par cible**, avec la moyenne des téléphones (Phone pilot, Phone F, Colleague phone) séparée de celle des 7 autres cibles.

**Critère** : « J6 transfère une connaissance réutilisable » si TR-DEVJ6 bat TR-RAND ET TR-DEVSUP (borne basse > 0) en Macro strict transductif.

**Garde-fou** : aucun réglage n'est changé. C'est le seul calcul autorisé en plus d'AJ2.

### AJ2 : Action-JEPA sur Cluster brut (décision de Léo du 16/12 22:18 UTC, `context/aj2_decision_leo_2026-12-16.txt`), avant tout run d'AJ2

**Données** :
- Cluster brut, audio débruité, 118 textures × 160 acquisitions. Le nom de fichier donne direction θ ∈ {0, 45, …, 315}, vitesse v ∈ {20, 30, 40, 50, 60}, force F ∈ {500, 1000} et répétition ∈ {0, 1}.
- Fenêtres de 0,5 s à 16 kHz, RMS normalisé, préparées comme le banc. On garde 4 fenêtres centrales par acquisition (les indices 2 à 5, ou les 4 du milieu si l'acquisition est plus courte).
- **Action** : u = (v standardisée, F standardisée, sin θ, cos θ).

**Découpage** (vérification 3) :
- Les 118 textures sont réparties en 5 plis (graine 0).
- 16 des 80 combinaisons (θ, v, F) sont tenues à l'écart (graine 0), chaque valeur de θ, de v et de F restant présente à l'entraînement.
- **Entraînement** : textures hors du pli, combinaisons vues seulement.
- **Test principal (doublement nouveau)** : textures du pli. Le contexte est une acquisition à combinaison vue, la cible une acquisition à combinaison tenue à l'écart.
  - Chaque acquisition cible du test est appariée à un contexte de la même texture, tiré avec une graine fixe.
  - Une fenêtre de chaque côté, tirée elle aussi avec une graine fixe.
- **Test secondaire** : textures du pli, cible à combinaison vue.

**Modèle** :
- E1 et projecteur 128 de la phase 1.
- Prédicteur : MLP [z_a, φ(u_a), φ(u_b)] → 512 → 512 → 128, avec φ un MLP 4 → 64 → 64.
- Perte : ‖P − z_b‖² / 128 + 0,02 SIGReg(z_a, z_b), sans arrêt de gradient.
- 128 paires par pas : même texture, autre acquisition, combinaisons vues.
- 3 000 pas, AdamW lr 1e-3, graines 0 à 2.

**Bras** :
- **AJ2** : avec l'action.
- **AJ2-noact** : les mêmes paires et le même prédicteur, sans φ(u). C'est « le même CNN sans conditionnement physique ».

**Erreur** : e = ‖ẑ − z_b‖² divisée par la variance moyenne des z_b du test, calculée dans l'espace du modèle évalué. Moyenne par texture, bootstrap par texture sur les 5 plis (2 000 tirages), moyenne des 3 graines.

**Vérifications** (sur le test doublement nouveau, bras AJ2) :
1. **Actions mélangées** : u_b est remplacé par celui d'une autre paire du test de combinaison différente. Il faut e_mélangé / e ≥ 1,10 ET une borne basse de (e_mélangé − e) > 0.
2. **Surfaces mélangées à geste identique** : x_a est remplacé par une fenêtre d'une autre texture du pli à la même combinaison u_a. Même seuil : rapport ≥ 1,10 et borne basse > 0.
3. **Généralisation** : AJ2 doit battre (a) l'identité ẑ = z_a et (b) la prédiction **additive** ẑ = z_a + W (φ_lin(u_b) − φ_lin(u_a)). W est ajusté par moindres carrés sur les z d'entraînement du pli, avec φ_lin = (v, F, sin θ, cos θ, 1) : effet de la surface, plus effet moyen linéaire du geste. Borne basse > 0 pour les deux.
   - Battre l'additif montre que le modèle apprend une interaction geste × matière.
4. **Transfert** : un encodeur par bras et par graine, entraîné sur les 118 textures et toutes les combinaisons, puis gelé.
   - Sonde LODO stricte du plan §3 sur les 9 cibles hors Cluster (Cluster est la source, donc la cible Cluster n'est pas calculable).
   - Critère : AJ2 bat AJ2-noact en Macro strict transductif (borne basse > 0).
   - Rapportés aussi : contre TR-RAND, J7b et L0, avec les téléphones séparés.

**Budget** : 5 plis × 3 graines × 2 bras, plus 2 × 3 encodeurs de transfert, soit 36 entraînements, environ 2 h de GPU (budget 3 h).

**Arrêt** : si la vérification 1 échoue, ou si AJ2 ne bat pas l'identité ou l'additif, on l'écrit et on ferme, sans relancer avec d'autres réglages.

**Non testés, faute de budget** : les tailles Tiny, Small et Base du Transformer, la variante avec arrêt de gradient, l'accéléromètre.

## Ajout daté du 17/12/2026, 08:00 UTC : suite de Léo (`physical_jepa/suite_leo_2026-12-17.txt`), avant tout run

Ordre de Léo :
1. J6 à 512 fenêtres par pas ;
2. transfert de J16-mean sur les 10 dispositifs ;
3. si le budget le permet, J16-mean + paires proches J13a ;
4. si le budget le permet, J17a et J17b (Distributional JEPA) ;
5. un contrôle additif non linéaire pour AJ2, sans nouvel entraînement AJ.

Chaque point est pré-enregistré ci-dessous avant son run.

### J6-512 : J6 à budget égal à J16-mean (point 1)

- **Bras J12-J6-512** : exactement J12-J6 (Dev-J5, même texture et autre personne, E1, perte LeJEPA, 3 000 pas), mais 256 paires par pas, soit **512 fenêtres**, comme J16-mean (32 paires de séquences de 8).
- **Protocole J12** : 10 rotations × 3 graines, retrieval à 3 candidats, vecteur d'essai = moyenne des 16 fenêtres (identique pour J16-mean).
- **Critère** (« le gain de J16-mean vient de l'agrégation, pas du budget ») : J16-mean bat J12-J6-512, borne basse > 0 (bootstrap apparié sur les 60 cellules, 2 000 tirages).
- **Rapporté aussi** : J12-J6-512 contre J12-J6 (effet du budget seul).
- **Règle de lecture** : si J16-mean ne bat pas J6-512, le gain de J16 est attribué au budget, et les points 3 et 4 sont à rediscuter avec Léo avant tout lancement.

### J18 (point 3) : J16-mean + paires proches de J13a, avant tout run (écrit pendant J6-512, sans résultat de J6-512 lu)

- **Séquences** : celles de J16 (8 fenêtres consécutives parmi les 16 d'un essai). La condition d'une séquence est la moyenne de v et F de ses 8 fenêtres, standardisés par personne comme dans J13. Les séquences avec |v̄| > 3 ou |F̄| > 3 sont écartées.
- **Paires** : ancre = (essai, début) au hasard. Les candidats sont les séquences de la même texture issues d'un autre essai, avec la distance d = |Δv̄| + |ΔF̄| + 1[personne différente]. On tire j uniformément parmi les 25 % les plus proches (comme J13a, la même personne est donc permise).
- **Le reste** est identique à J16-mean : E1, moyenne, projecteur, LeJEPA, 32 paires de séquences par pas, 3 000 pas, graines 0 à 2.
- **Évaluations** : protocole J12 (principal) et protocole J6-Dev.
- **Critère** : J18 bat J16-mean (borne basse > 0, protocole J12).
- **Transfert** (si le point 2 est validé) : 3 encodeurs sur tout Devillard, même sonde.

### J17a et J17b (point 4) : Distributional JEPA, avant tout run

- **Locaux** : z_i = E1(fenêtre i), i = 1 à 8, dans une séquence de J16.
- **J17a** : z = MLP([μ, σ]), avec μ et σ la moyenne et l'écart-type par dimension sur les 8 fenêtres (512 → 512 → 256, GELU).
- **J17b** : z = MLP([μ, σ, q10, q50, q90]), quantiles par dimension (1 280 → 512 → 256).
- **Paires, perte, budget et évaluation** : identiques à J16-mean (autre personne, même texture). Le vecteur d'essai est la moyenne des sorties des deux demi-essais.
- **Critères** (protocole J12) :
  - J17a bat J16-mean (borne basse > 0) ;
  - J17b bat J17a (borne basse > 0).
- **Contrôle « les fluctuations encodent le geste »** : sur les personnes tenues à l'écart de chaque rotation, une ridge (validation croisée par personne) prédit v̄ et F̄ de chaque séquence depuis la représentation finale z. On rapporte R² pour J16-mean, J17a et J17b.
  - Si un bras J17 bat J16-mean ET que son R² geste dépasse celui de J16-mean de plus de 0,05, le gain est signalé comme **possiblement dû au geste**, pas à la matière.
- **Transfert** (si le point 2 est validé) : 3 encodeurs par bras sur tout Devillard. Sur le banc, μ et σ sont calculés sur toutes les fenêtres de l'enregistrement, et l'écart-type n'est pas défini pour Greatest Hits (1 fenêtre) : on prend σ = 0, limite déclarée.

### TR16 (point 2) : transfert de J16-mean sur les 10 dispositifs, avec une analyse par nombre de fenêtres (accord de Léo du 17/12 07:49 UTC), avant tout run

- **Encodeur TR-J16M** : J16-mean (CNN E1 puis moyenne de 8 fenêtres, paires de séquences même texture et autre personne, 32 paires de séquences par pas, 3 000 pas). Entraîné sur tout Devillard, graines 0 à 2.
  - Poids sauvegardés.
  - Représentations sauvegardées : sorties du CNN pour chaque fenêtre du banc, dans `~/hys-models/tr16/`.
- **Adaptation au banc** (le banc n'a pas 8 × 0,5 s par enregistrement) : le vecteur d'un enregistrement est la moyenne du CNN sur toutes ses fenêtres, comme dans TR.
- **Lecture principale** :
  - sonde LODO stricte `train.probe` de TR, 10 cibles × 3 graines, strict transductif ;
  - critère : TR-J16M bat TR-DEVJ6 (borne basse > 0, bootstrap apparié par surface, 2 000 tirages) ;
  - rapportés aussi : contre TR-RAND et TR-CLAP, puis par cible, avec les téléphones séparés des 7 autres cibles.
- **Analyse par nombre de fenêtres** (sans réentraînement, encodeurs TR-J16M, TR-DEVJ6 et TR-RAND) :
  - pour K ∈ {1, 2, 4, 8}, le vecteur d'enregistrement est la moyenne de K fenêtres tirées une fois avec la graine 0, le même sous-ensemble pour tous les encodeurs ;
  - seuls les enregistrements ayant au moins K fenêtres sont gardés, pour les sources comme pour la cible ;
  - une cible n'est comptée pour un K que si **tous** ses enregistrements ont au moins K fenêtres. Les cibles exclues sont listées pour chaque K ;
  - on rapporte le Macro sur les cibles comptées, et TR-J16M contre TR-DEVJ6 pour chaque K (bootstrap apparié). La courbe selon K montre l'effet de l'agrégation à l'inférence, séparé de l'entraînement.
- **Désormais**, chaque expérience sauvegarde ses poids ET ses représentations.

### J17a : mise à jour du pré-enregistrement 78b77b5 (décision de Léo du 17/12 09:16 UTC), avant tout run de J17

- **Hypothèse** : « une texture est-elle mieux décrite par la distribution de ses fenêtres que par leur moyenne ? » Les deux issues sont interprétables.
- **J17b n'est pas lancé. J18 (J16-mean + J13a) n'est pas lancé.**
- **Bras** :
  - **J17a** : z = MLP([μ, σ]) ;
  - **J17-mu** (contrôle de capacité) : z = MLP([μ, μ]). C'est le même MLP (512 → 512 → 256, GELU), avec le même nombre de paramètres, mais sans les fluctuations.
- **Commun aux deux bras** : sur les 8 sorties locales d'E1 d'une séquence de J16, paires de séquences (même texture, autre personne), projecteur 256 → 128, LeJEPA (centre + 0,02 SIGReg), 32 paires de séquences par pas, 3 000 pas, graines 0 à 2.
- **Évaluation** :
  - protocole J12 (10 rotations), retrieval à 3 candidats ;
  - vecteur d'essai = moyenne des sorties des deux demi-essais (fenêtres 0 à 7 et 8 à 15).
- **Critère principal** : J17a bat J17-mu (borne basse > 0, bootstrap apparié sur les 60 cellules, 2 000 tirages).
- **Rapportés** : J17a et J17-mu contre J16-mean (moyenne sans MLP).
- **Sonde du geste** (sur les personnes tenues à l'écart de chaque rotation) :
  - une ridge (alpha 1, validation croisée par personne) prédit v̄ et F̄ des séquences (standardisés par personne) depuis :
    - (i) σ seul ;
    - (ii) μ seul, tous deux tirés de l'E1 de J17a ;
    - (iii) la sortie finale z de J17a et celle de J17-mu ;
  - on rapporte les R².
  - **Drapeau** : si J17a bat J17-mu ET que le R² geste de z de J17a dépasse celui de J17-mu de plus de 0,05, le gain est signalé comme possiblement dû au geste.
- **Sauvegardes** : poids (E1 + MLP), vecteurs d'essai et vecteurs de séquence de test, pour chaque run.

### TR16, correction de l'analyse par nombre de fenêtres (demande de Léo du 17/12 09:16 UTC), sans réentraînement

- **Population constante** : seulement les enregistrements du banc ayant **au moins 8 fenêtres**, pour les sources comme pour les cibles, et les mêmes pour tous les K.
- **Fenêtres emboîtées** : pour chaque enregistrement, une permutation de ses fenêtres est tirée une fois (graine 0). La moyenne porte sur les K premières, K ∈ {1, 2, 4, 8}, si bien que les fenêtres de K sont incluses dans celles de 2K.
- **Cibles retenues** : celles dont au moins un enregistrement de la population couvre au moins 2 familles. On liste pour chaque cible la part de ses enregistrements gardés.
- **Encodeurs** : représentations sauvegardées de TR-J16M, TR-DEVJ6 et TR-RAND (3 graines).
- **Sonde** : celle de TR (`probe_subset`), lecture strict transductive.
- **Résultat** :
  - la courbe Macro(K) pour chaque encodeur ;
  - J16M − DEVJ6 pour chaque K (bootstrap apparié `summary.py`) ;
  - la pente K = 8 − K = 1 pour chaque encodeur.
- **Remplace** l'analyse du 17/12 08:00, où la population changeait avec K.

### Clôture (décision de Léo du 17/12 12:54 UTC)
J17b, J16-mean + J13a (J18) et AJ2 (option a comprise) sont **fermés**. Ils ne seront pas lancés.

### RX : la tâche J12 reproduite sur les autres jeux, encodeurs gelés, SANS aucun entraînement (décision de Léo du 17/12 12:54 UTC), avant tout calcul

- **But** : séparer l'effet du dispositif de celui de la tâche. Le LODO demande la famille, Devillard demande de retrouver une texture parmi des textures inconnues. Deux hypothèses :
  - **(a)** la représentation de texture JEPA se transfère, mais elle ne suffit pas pour la famille ;
  - **(b)** la représentation est propre au dispositif.
- **Tâche** : retrieval à 3 candidats, la tâche J12 transposée.
  - Une requête est un enregistrement d'une surface s.
  - Les candidats sont 3 surfaces, s et 2 autres surfaces du même jeu, chacune représentée par **un autre** enregistrement (essai ou prise différent).
  - Réponse = le candidat le plus proche en cosinus. Hasard : 1/3.
- **Vecteur d'enregistrement** : moyenne des vecteurs de ses fenêtres, normalisée L2.
  - Exception, J17a : MLP([μ, σ]) calculé sur toutes les fenêtres de l'enregistrement, avec σ = 0 s'il n'a qu'une fenêtre.
- **Épisodes** : identiques pour tous les encodeurs.
  - Pour chaque jeu, on garde les surfaces ayant au moins 2 enregistrements.
  - 3 000 épisodes tirés avec la graine 0. Un épisode = 3 surfaces distinctes, une surface requête parmi les 3, un enregistrement requête, et pour chaque surface un enregistrement candidat différent de la requête.
- **Jeux** :
  - Cluster, LMT108, LMT69, SENS3, TUM, Greatest Hits (surfaces à au moins 2 enregistrements), Phone F, Phone pilot (même objet, autre outil ou autre prise) ;
  - exclus faute de 2 enregistrements par surface : Colleague phone et Freesound.
- **Test entre dispositifs, séparé** : les 20 jumelles LMT69 ↔ LMT108.
  - La requête est un enregistrement LMT69 d'une jumelle. Les candidats sont 3 jumelles, chacune représentée par un enregistrement LMT108. L'autre sens est aussi calculé.
  - 3 000 épisodes par sens.
- **Encodeurs** (poids ou représentations sauvegardés seulement, 3 graines) :
  - **RAND** (TR-RAND) ;
  - **DEVJ6** (TR-DEVJ6) ;
  - **DEVSUP** (TR-DEVSUP) ;
  - **J16M** (TR-J16M) ;
  - **J17a** : il n'existe pas d'encodeur J17a entraîné sur tout Devillard. On prend les modèles de la rotation 0 (graines 0 à 2, entraînés sur 8 personnes et 7 textures), sans réentraînement ;
  - **CLAP** gelé (H.X), déterministe, une seule valeur ;
  - **J15** : non calculable. Ses poids n'ont pas été sauvegardés, les encodeurs J15 étaient entraînés par pli LODO, et un ré-entraînement est exclu. J15 est noté absent.
- **Score** : top-1 par jeu (moyenne des 3 graines), puis la **moyenne non pondérée sur les 8 jeux**.
- **Intervalles** : bootstrap apparié, 2 000 tirages. Dans chaque jeu, on rééchantillonne les surfaces requêtes, avec le même tirage pour les bras comparés.
- **Critère principal (a contre b)** :
  - **(a) est soutenue** si DEVJ6 **ou** J16M bat RAND sur la moyenne des 8 jeux (borne basse de l'écart > 0) ;
  - **sinon (b)**.
  - Jeu par jeu, chaque écart contre RAND est rapporté avec son intervalle (borne basse > 0 = gain sur ce jeu).
- **Rapportés** :
  - DEVSUP, J17a et CLAP contre RAND ;
  - J16M contre DEVJ6 ;
  - les jumelles LMT69 ↔ LMT108 ;
  - la moyenne hors téléphones (6 jeux) et les téléphones à part : ils n'ont que 4 et 5 surfaces, donc des intervalles larges.
- **Sauvegardes** : représentations d'enregistrement par encodeur et graine, et tableau des épisodes.

### RX-Hard et RX-Family (demande de Léo du 17/12 13:09 UTC), SANS entraînement, avant tout calcul

- **Données** : représentations d'enregistrement sauvegardées par RX (`~/hys-models/rx/*_recordings.npz`).
  - Encodeurs : RAND, DEVJ6, J16M, DEVSUP, J17a (3 graines chacun) et CLAP.
  - Même vecteur et même similarité cosinus que RX, aucun classifieur.
- **Épisodes** : 3 000 épisodes par jeu, tirés avec la graine 1, les mêmes pour tous les encodeurs.
- **Intervalles** : bootstrap apparié, 2 000 tirages, en rééchantillonnant les surfaces requêtes dans chaque jeu. On utilise la moyenne non pondérée des jeux éligibles.
- **RX-Hard** (identité de surface quand la famille ne suffit plus) :
  - **Épisode** : on tire une famille éligible du jeu, puis 3 surfaces de cette famille, dont une est la surface requête. Chaque surface est représentée par un enregistrement différent de la requête.
  - **Familles éligibles** : celles qui ont au moins 3 surfaces à 2 enregistrements ou plus. Les familles et jeux exclus sont listés.
  - **Jeux** : les 8 de RX, s'ils ont au moins une famille éligible. Hasard : 1/3.
- **RX-Family** (famille dans un même dispositif) :
  - **Requête** : un enregistrement d'une surface s de famille f.
  - **Candidats** : un enregistrement d'une **autre** surface de f, plus un enregistrement de chacune de 2 surfaces de 2 autres familles distinctes, toutes du même jeu. La surface requête est exclue des candidats.
  - **Bonne réponse** : la surface de f. Hasard : 1/3.
  - **Éligibilité** : il faut au moins 3 familles dans le jeu, et f doit avoir au moins 2 surfaces.
  - **Jeux principaux** : les 8 de RX, s'ils sont éligibles. Les jeux exclus sont listés.
  - **Supplémentaires, hors critère** : Colleague phone et Freesound, éligibles parce que la tâche ne demande pas 2 enregistrements par surface.
- **Critère, pour chaque tâche** :
  - **réussite** si DEVJ6 **ou** J16M bat RAND sur la moyenne des jeux éligibles (borne basse > 0) ;
  - par jeu, l'écart contre RAND est rapporté avec son intervalle ;
  - rapportés aussi : DEVSUP, J17a et CLAP contre RAND, et pour chaque encodeur le niveau contre le hasard (borne basse du top-1 > 1/3).
- **Lecture du tableau 2 × 2 (famille, même dispositif)** :
  - **« marche »** si le critère RX-Family est réussi **et** si DEVJ6 ou J16M est au-dessus du hasard ;
  - **« échoue »** si aucun encodeur JEPA ne bat RAND.
