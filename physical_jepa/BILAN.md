# Bilan scientifique de la campagne physical_jepa (15 au 17/12/2026)

Branche `physical-lejepa`. Toutes les hypothèses, tous les critères et tous les contrôles ont été pré-enregistrés dans `physical_jepa/plan.md` avant le premier run, puis appliqués sans changement après lecture d'un score. Les résultats détaillés sont dans `physical_jepa/JOURNAL.md`, les fichiers bruts dans `results/physical_jepa/`.

## 1. Question et cadre

**Question** : un encodeur audio appris **depuis zéro, sans CLAP en entrée**, avec un objectif auto-supervisé de type JEPA (LeJEPA : alignement des vues + régularisation SIGReg), peut-il apprendre une représentation de la **matière** qui :
- se généralise à de nouvelles personnes, et à de nouvelles textures, sur un même dispositif ;
- se transfère à d'autres dispositifs (LODO : on laisse un jeu de côté, 10 cibles) ?

**Ce qui varie d'une expérience à l'autre** : la définition des « vues » qu'on aligne (même essai, même texture et autre personne, son et vibration, frottement et tapotement, conditions proches ou éloignées, groupes de K personnes, séquences de fenêtres, action et matière).

**Ce qui reste fixe** :
- **Encodeur** : E1, un petit CNN log-mel d'environ 390 000 paramètres, avec un projecteur de 128.
- **Perte** : centre + 0,02 SIGReg, AdamW avec lr 1e-3, 3 000 pas, 3 graines.
- **Intervalles** : bootstrap apparié, 2 000 tirages, par surface (banc) ou par cellule (Devillard).

**Protocoles d'évaluation** :

| Protocole | Données | Ce qui est tenu à l'écart | Mesure | Hasard |
|---|---|---|---|---|
| J6-Dev | Devillard : 10 personnes, 10 textures, 500 essais | les personnes (5 plis) | bacc de la texture, centroïdes | 0,10 |
| J12 | Devillard | 2 personnes ET 3 textures (10 rotations) | retrouvaille à 3 candidats | 0,333 |
| LODO strict | banc : 10 jeux, 39 650 fenêtres | le jeu entier | régression logistique sur 4 familles, Macro sur 10 cibles | 0,25 |

**Référence LODO** : L0 = CLAP zéro-shot texte (0,50).

## 2. Ce qui marche

### 2.1 Même texture, autre personne (J6-Dev) : une invariance entre personnes réelle

| Bras (J6-Dev) | Bacc, nouvelles personnes | Part de variance « personne » | Rang |
|---|---|---|---|
| même essai (J0m) | 0,622 | 0,344 | 130 |
| **même texture, autre personne (J5)** | **0,689** | **0,075** | 134 |
| texture au hasard (C1) | 0,505 | 0,152 | 91 |
| supervisé (SUP) | 0,711 | 0,009 | 54 |

- **Critère réussi** :
  - +0,067 [0,027 ; 0,107] contre le même essai ;
  - +0,184 contre le hasard.
- **Contre la supervision** : J5 fait aussi bien (−0,023, non significatif), et garde un rang 2,5 fois plus élevé.
- **Mécanisme** : la part de variance « personne » baisse fortement, et le gain sur la texture accompagne cette baisse.
- **Confirmé indirectement par deux échecs informatifs** :
  - J9 (son ↔ vibration) : les paires synchrones codent le geste du moment ;
  - J10 (frottement ↔ tapotement) : le tapotement ne fait pas mieux qu'une autre vue de frottement.
  - **Ce qui compte, c'est que la paire partage la surface et varie tout le reste.**

### 2.2 Agrégation de 8 fenêtres avant la perte (J16-mean) : le meilleur résultat de la campagne

| Protocole J12 (nouvelles personnes et textures) | Top-1 |
|---|---|
| **J16-mean** (séquences de 8 fenêtres moyennées avant la perte, 512 fenêtres par pas) | **0,704** |
| J12-SUP (supervision) | 0,653 |
| J12-J6 (fenêtre seule, 256 fenêtres par pas) | 0,642 |
| J12-J6-512 (fenêtre seule, 512 fenêtres par pas) | 0,623 |
| J16 (Transformer temporel sur les 8) | 0,644 |
| CNN aléatoire | 0,556 |

- **J16-mean contre J6 à budget égal (J6-512) : +0,081 [0,051 ; 0,112]**, critère réussi.
  - Doubler le budget seul n'aide pas, et nuit même un peu : −0,019 [−0,036 ; −0,002].
  - **Le gain vient de l'agrégation, pas du budget.**
- **Interprétation** :
  - la texture est une propriété **statistique** d'un frottement ;
  - aligner des moyennes sur 4 s plutôt que des fenêtres de 0,5 s retire le bruit du geste instantané avant que la perte ne s'applique ;
  - la représentation de chaque fenêtre devient plus « matière ».
- **Le Transformer temporel** (J16) ne généralise pas aux nouvelles textures (−0,060 contre la moyenne, rang divisé par 2). Il est en revanche le meilleur sur les textures connues (0,741) : il apprend une dynamique propre aux textures vues.
- **Non pré-enregistré, à ne pas sur-interpréter** : J16-mean contre la supervision (0,704 contre 0,653) n'a pas été testé formellement.

### 2.3 Paires proches et difficulté croissante (J13)

| Protocole J12 | Top-1 |
|---|---|
| **J13a** paires à conditions proches | **0,675** |
| J13d difficulté croissante | 0,661 |
| J13b paires aléatoires | 0,630 |
| J13c paires très différentes | 0,629 |

- **L'hypothèse pré-enregistrée était l'inverse et échoue** : les paires très différentes ne battent pas les proches (−0,046 [−0,074 ; −0,020]).
- **Paires** : des paires faciles généralisent mieux aux textures nouvelles.
- **Programme** : un programme du facile au difficile bat le hasard (+0,031 [0,015 ; 0,047]).
- **Lien avec J16-mean** : dans les deux cas, réduire la part du geste dans ce que la perte doit aligner aide.

### 2.4 Distribution contre moyenne (J17a)

- **Ajouter σ (fluctuations) à μ, à capacité égale, aide de justesse** : +0,025 [0,0002 ; 0,050].
- **Mais** :
  - le drapeau du geste pré-enregistré est levé : le z de J17a code plus la force (R² 0,33 contre 0,27) ;
  - aucune version avec tête MLP ne bat la simple moyenne J16-mean (0,691 et 0,666 contre 0,704).
- **Conclusion** : il n'est pas démontré que la distribution décrive mieux la texture que la moyenne. La moyenne reste le meilleur modèle.

## 3. La frontière entre dispositifs (TR, TR16, J15, J7, J8)

**Sur le banc multi-dispositifs (LODO strict)** :
- aucune variante apprise depuis zéro n'atteint L0 ;
- aucune ne bat CLAP gelé.

| Encodeur gelé, sonde LODO stricte | Macro 10 | 7 non-téléphones | Téléphones |
|---|---|---|---|
| CNN aléatoire | 0,383 | 32,0 | 52,9 |
| Devillard supervisé | 0,379 | 33,0 | 49,4 |
| Devillard J6 | 0,380 | 35,8 | 42,9 |
| Devillard J16-mean | 0,379 | 35,8 | 42,9 |
| J15 (banc + identités fiables) | 0,400 | 37,5 | 45,8 |
| CLAP gelé | 0,427 | 35,3 | 59,9 |

- **TR (critère échoué)** : J6-Devillard ne bat ni le CNN aléatoire (−0,004) ni la supervision Devillard (0,000).
  - **Lecture non pré-enregistrée** : hors téléphones, J6 gagne +3,8 [1,4 ; 6,4] sur l'aléatoire et rejoint CLAP. Sur les téléphones, il perd environ 10 points.
- **TR16 (critère échoué)** : J16-mean ne transfère pas mieux que J6 (−0,001 [−0,021 ; 0,021]), malgré +8 points à l'intérieur de Devillard.
  - À population constante (8 cibles, enregistrements d'au moins 8 fenêtres), J16-mean ne se distingue jamais de J6, quel que soit K (1, 2, 4 ou 8).
  - Moyenner plus de fenêtres à l'inférence aide tout le monde de 2 à 4 points, et le CNN aléatoire au moins autant.
- **Entraîner directement sur le banc** :
  - J7, alignement des jumelles et graphe de correspondances : aucun bras ne bat ses contrôles. Ils sont 9 à 12 points sous L0 ;
  - J8, factorisation matière / dispositif : la branche « matière » reste aussi identifiable par jeu ;
  - J15, identités physiques fiables : retrouvaille des jumelles vues à 0,90, mais jeu identifiable à 97 %, et pas de gain contre le contrôle.
- **Conclusion** :
  - l'invariance apprise sur un dispositif (entre personnes, entre conditions, entre fenêtres) **reste locale à ce dispositif**. Aucune façon de l'apprendre testée ici ne la fait passer d'un microphone ou d'une chaîne d'acquisition à une autre ;
  - le jeu reste la principale source de variance (17 à 21 % de la variance, sonde du jeu ≥ 0,95) ;
  - les téléphones sont le cas le plus défavorable.

## 4. Action-JEPA (AJ2, Cluster brut, 118 textures)

Prédire la représentation d'une seconde exploration ẑ_b à partir de z_a et du geste u_b = (θ, v, F), sur des textures ET des gestes tenus à l'écart.

- **Vérifications 1 à 3 réussies** avec de grandes marges. L'erreur du modèle est de 0,157, contre :
  - × 12 quand les actions sont mélangées ;
  - × 4,5 quand les surfaces sont mélangées ;
  - × 11,5 pour l'identité ;
  - × 10 pour un additif linéaire.
- Le modèle combine donc vraiment geste et matière.
- **Vérification 4 échouée** :
  - le transfert gelé n'est pas meilleur que le même CNN sans action (−0,006 [−0,028 ; 0,024]) ;
  - il n'est pas significativement meilleur que l'aléatoire (+0,025).
- **Réserves** :
  - l'additif de référence est linéaire ;
  - les erreurs sont mesurées dans l'espace propre de chaque modèle.
- **Statut** : reporté par Léo. L'option « a » n'est ouverte que si l'on décide d'approfondir. L'option « b » est refusée.

## 5. Échecs pré-enregistrés (liste complète)

| Expérience | Hypothèse | Résultat | Écart [IC 95 %] |
|---|---|---|---|
| J6 (banc, prédicteur) | un prédicteur conditionné aligne mieux les jumelles tenues à l'écart | échec | −0,008 [−0,069 ; 0,056] |
| J7 (banc, LODO) | l'alignement des jumelles bat les contrôles C1 et C2 | échec | J7b − C1 −0,004 [−0,031 ; 0,021] |
| J7c | les arêtes de frottement (niveau D) aident | échec | +0,001 [−0,020 ; 0,024] |
| J8a (banc) | la factorisation matière / dispositif bat l'alignement simple | échec | +0,013 [−0,016 ; 0,039] |
| J8b et J8c (Devillard) | la factorisation avec geste et décorrélation bat J5 | échec | de −0,18 à −0,24 ; z_mat s'effondre (rang 23 à 31) |
| J9 | son ↔ vibration synchrones bat « même surface, autre essai » | échec | −0,054 [−0,095 ; −0,010] |
| J10 | frottement ↔ tapotement bat frottement ↔ frottement | échec | −0,030 [−0,078 ; 0,014] |
| J11 | des têtes de propriétés physiques aident le LODO | échec | −0,002 [−0,024 ; 0,023] |
| J12 | J6 bat J0 ET le CNN aléatoire sur des textures nouvelles | échec (bat l'aléatoire seulement) | contre J0 : +0,022 [−0,016 ; 0,061] |
| J12-E2 | un Transformer 1D apprend ici | échec | −0,188 contre J6, sous l'aléatoire |
| J13 | des paires très différentes battent des paires proches | échec, effet inverse | −0,046 [−0,074 ; −0,020] |
| J14 | 8 vues par texture battent 2 | échec | −0,021 [−0,046 ; 0,002] |
| J15 | les identités fiables battent C2 ET J7b | échec | −0,013 [−0,036 ; 0,012] |
| J16 | un Transformer temporel bat la moyenne | échec | −0,060 [−0,131 ; 0,011] |
| TR | l'encodeur J6-Devillard transfère mieux que l'aléatoire ET que la supervision | échec | −0,004 et 0,000 |
| AJ2 (vérif. 4) | le conditionnement par l'action améliore le transfert | échec | −0,006 [−0,028 ; 0,024] |
| TR16 | l'encodeur J16-mean transfère mieux que J6 | échec | −0,001 [−0,021 ; 0,021] |
| J17a (drapeau) | le gain de σ n'est pas dû au geste | drapeau levé | R² F +0,056 |

**Critères réussis** :
- J6-Dev (+0,067) ;
- J6-512 (+0,081) ;
- AJ2, vérifications 1 à 3 ;
- J13d contre aléatoire (+0,031) : rapporté, ce n'était pas le critère principal ;
- J17a contre J17-mu (+0,025, de justesse, avec le drapeau du geste levé).

## 6. Contribution et limites

**Contribution** :
1. **Sur un même dispositif**, un JEPA appris depuis zéro sur environ 8 000 fenêtres apprend une représentation de la texture invariante à la personne. Il égale la supervision sur des personnes nouvelles (J6-Dev), et la dépasse nominalement sur des personnes ET textures nouvelles quand il aligne des **statistiques de séquence** plutôt que des fenêtres (J16-mean, 0,704 contre 0,653).
   - L'effet vient de l'agrégation, pas du budget (J6-512).
   - Il est cohérent avec deux autres résultats : des paires faciles (J13) et des vues qui varient tout sauf la surface (J9, J10) aident aussi.
2. **Entre dispositifs**, aucune des 10 variantes testées ne transfère mieux qu'un CNN aléatoire **pour la famille de matériau** (Macro LODO). En revanche, sur la tâche d'identité de surface, l'encodeur J6-Devillard gelé se transfère à l'intérieur des autres dispositifs (+0,114 sur l'aléatoire, section 8) : l'échec tient surtout à la tâche, pas seulement au dispositif.
   - L'invariance entre personnes et l'invariance entre fenêtres ne deviennent pas une invariance entre microphones.
   - Le banc reste dominé par l'identité du jeu, et CLAP gelé reste au-dessus de tout ce qui est appris ici.
   - C'est un résultat négatif net, obtenu avec des contrôles appariés et des critères fixés à l'avance.
3. **Méthode** : chaque hypothèse a été pré-enregistrée avec un contrôle de capacité ou de budget. Trois effets qui semblaient positifs ont été recadrés :
   - la confusion du budget pour J16 ;
   - les jumelles « vues » de J6 et J15 ;
   - l'analyse par K à population variable.

**Limites** :
- **Devillard** : 10 textures et 10 personnes, un seul micro. Le protocole J12 n'a que 3 textures tenues à l'écart par rotation, avec des intervalles larges.
- **Encodeur** : un seul, petit (CNN 390 000 paramètres). Le seul Transformer testé (E2) n'apprend pas avec ce budget.
- **Banc** : très déséquilibré (Freesound 4 413 enregistrements, téléphones 25 à 28). La lecture « hors téléphones » n'était pas un critère pré-enregistré.
- **Coût** : chaque résultat repose sur 3 graines. Les écarts de 1 à 2 points ne sont pas résolus.

**Pistes fermées (décision de Léo du 17/12 12:54 UTC)** : J17b, J16-mean + J13a, AJ2 (option a comprise).

**Piste restante, non lancée** :
- une piste plus prometteuse pour la frontière : des **vues entre dispositifs du même contact** (enregistrement simultané par deux micros), que le banc actuel n'offre pas.

## 7. J17a (détail)

| Bras (protocole J12) | Top-1 | Rang |
|---|---|---|
| J16-mean (moyenne, sans tête) | 0,704 | 21,0 |
| J17a, MLP([μ, σ]) | 0,691 | 11,2 |
| J17-mu, MLP([μ, μ]), mêmes paramètres | 0,666 | 9,5 |

- **Critère J17a > J17-mu** : réussi, +0,025 [0,0002 ; 0,050].
- **Contre J16-mean** : −0,013 [−0,066 ; 0,040].
- **R² de la force depuis z** : 0,326 (J17a) contre 0,270 (J17-mu). L'écart de 0,056 dépasse le seuil de 0,05 : **drapeau du geste levé**.
- **R² de la vitesse** : négatif pour toutes les représentations.
- **Sur l'E1 de J17a** : σ seul ne code pas plus la force que μ seul (0,15 contre 0,22). La force supplémentaire de z vient de la façon dont la tête combine μ et σ.

## 8. Dispositif ou tâche ? La tâche J12 reproduite sur les autres jeux (RX, encodeurs gelés, sans entraînement)

**Question de Léo** : entre Devillard et le LODO, on change à la fois le dispositif ET la tâche. L'échec du transfert (section 3) vient-il du dispositif ou de la tâche ?

**Test** : retrieval à 3 candidats entre enregistrements différents d'une même surface, sur 8 autres jeux.
- Critère pré-enregistré (410b7ce) : (a) « la texture JEPA se transfère », si J6 ou J16-mean bat le CNN aléatoire en moyenne ; sinon (b) « propre au dispositif ».

| | RAND | J6-Dev | J16-mean | Dev-SUP | CLAP gelé |
|---|---|---|---|---|---|
| Moyenne des 8 jeux | 0,658 | **0,773** | 0,762 | 0,702 | 0,744 |
| Gain sur RAND [IC 95 %] | | **+0,114 [0,092 ; 0,138]** | +0,103 [0,089 ; 0,118] | +0,043 | +0,086 |
| Jumelles LMT69 ↔ LMT108 (deux dispositifs) | 0,39 | 0,38 | 0,37 | 0,38 | 0,45 |

- **(a) est soutenue.** Sur la même tâche que Devillard, l'encodeur J6-Devillard gelé reconnaît la même surface dans d'autres dispositifs nettement mieux qu'un CNN aléatoire. Le gain se voit :
  - sur LMT69, SENS3, TUM et Greatest Hits ;
  - sur les deux téléphones, qui n'ont que 4 et 5 surfaces ;
  - mais pas sur LMT108 ni sur Cluster.
- **Comparaisons** : il fait mieux que la supervision Devillard (+0,043 seulement pour celle-ci). Il est au niveau de CLAP gelé, et nominalement au-dessus, sans test pré-enregistré.
- **Ce qui ne se transfère pas** :
  - la **famille** de matériau (LODO, section 3) ;
  - l'**appariement de la même matière entre deux dispositifs** (jumelles, proches du hasard pour tous les encodeurs).
- **Conclusion révisée** :
  - le JEPA appris sur un seul dispositif apprend une représentation de l'**identité de surface** qui se transfère à d'autres dispositifs, **à l'intérieur de chacun**. Ce n'est pas seulement un code du dispositif d'origine ;
  - l'échec du LODO tient surtout à la **tâche** : passer de l'identité d'une surface à une catégorie de matériau abstraite. Les vecteurs de surfaces d'une même famille ne sont pas regroupés entre dispositifs ;
  - le décalage entre dispositifs reste un obstacle réel pour la comparaison directe entre dispositifs (jumelles).
- **Réserves** :
  - le retrieval entre deux enregistrements d'une même surface peut s'appuyer en partie sur des indices de session (même prise, même jour), mais le CNN aléatoire en dispose aussi ;
  - les téléphones n'ont que 4 et 5 surfaces ;
  - J15 n'est pas évaluable (poids non sauvegardés) ;
  - J17a est évalué avec un modèle de rotation (80 % de Devillard).

## 9. Identité ou famille ? (RX-Hard, RX-Family, sans entraînement, plan cbd706d)

| Tâche (encodeur J6-Devillard gelé, gain sur le CNN aléatoire) | Même dispositif | Dispositifs différents |
|---|---|---|
| **Identité de surface** | ✅ RX : +0,114 [0,092 ; 0,138] ; ✅ RX-Hard (même famille) : +0,091 [0,077 ; 0,106] | ❌ jumelles LMT69 ↔ LMT108 : environ le hasard pour tous les encodeurs |
| **Famille de matériau** | ❌ RX-Family : +0,009 [−0,004 ; 0,022] | ❌ LODO : −0,004 (TR) |

- **RX-Hard** : l'encodeur distingue les surfaces **à l'intérieur d'une même famille**. Il gagne sur TUM, Greatest Hits, SENS3 et LMT69, est à égalité sur LMT108 et Cluster. Les téléphones sont exclus (moins de 3 surfaces par famille).
- **RX-Family** :
  - même dans un seul dispositif, il ne regroupe pas les surfaces d'une même famille mieux qu'un CNN aléatoire ;
  - il n'y a que de petits gains sur TUM, Greatest Hits et Freesound, à un niveau absolu de 0,36 à 0,44 ;
  - CLAP, appris avec du texte, porte un peu plus de famille : +0,024 hors téléphones, +0,09 à +0,12 sur Greatest Hits et Freesound.
- **Conclusion de la campagne** :
  - le JEPA appris par « même texture, autre personne » apprend l'**identité acoustique d'une surface**. Elle se transfère à d'autres dispositifs, à l'intérieur de chacun ;
  - il n'apprend pas la **catégorie de matériau**, ni dans un même dispositif ni entre dispositifs ;
  - l'obstacle principal du LODO est donc **la tâche (identité contre catégorie)**, avant le changement de dispositif ;
  - le changement de dispositif reste un second obstacle, indépendant, pour l'appariement direct (jumelles).
  - Pour la famille, il faudrait un signal qui relie des surfaces différentes d'une même catégorie : étiquettes, texte comme CLAP, ou propriétés physiques partagées. L'invariance entre vues d'une même surface ne le fournit pas.
