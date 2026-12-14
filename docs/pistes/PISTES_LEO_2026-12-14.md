# Pistes de Léo (14/12/2026) : changer ce qu'on donne au modèle

Source : liste envoyée par Léo le 14/12 (pastebin, copie dans `context/pistes_leo_2026-12-14.txt`).
Demande de Léo : « rédige pour chaque idée un plan [...] dis à l'agent d'aller vérifier et d'updater cette liste,
comme ça on est sûr que ce sera testé ».

**Pour l'agent hear-you-scrape :**
- cette liste est la file de travail ;
- avant chaque piste : vérifier dans le code les faits qu'elle avance (colonne « À vérifier »). Si un fait est faux, l'écrire ici et adapter ou abandonner la piste ;
- mettre à jour la colonne « État » et la section de la piste (pré-enregistrement, puis résultat), et noter chaque étape dans `lodo_journal.md` ;
- ne jamais rayer une piste sans résultat ni raison écrite.

## Contexte qui motive la liste (mesuré le 14/12)

- Tout le banc LODO (L0-L7) a été testé, ainsi que les astuces sans entraînement (T1-T4, `lodo/tricks.py`). Aucune méthode ne passe les seuils.
  - Meilleur résultat : L5, Macro 0,528 contre 0,502 pour L0.
- Diagnostic D1 : les sous-espaces « famille » (LDA) des 10 jeux ne sont pas partagés. Le cos du premier angle principal vaut 0,45 en moyenne, contre 0,44 pour des sous-espaces au hasard.
  - Exceptions : Greatest Hits–Freesound 0,74 et LMT108–Freesound 0,65.
  - Conclusion : lire autrement les vecteurs CLAP ne suffira pas, il faut changer l'entrée ou la représentation.

## Règles communes (celles de `big-models/lodo/plan.md`, inchangées)

- Banc : les 10 cibles LODO, variante stricte LMT69/LMT108. Aucune étiquette ni statistique de la cible pour un choix.
- Réglages fixés **avant** le run, dans la section de la piste. Le seul choix permis se fait sur les surfaces tenues à part (15 %) des sources.
- 3 graines dès qu'il y a de l'aléatoire. Intervalles appariés par objet (`lodo/summary.py`).
- Seuils du plan, **sans les abaisser** : Public-6 ≥ 0,50, Hard ≥ 0,40, Worst ≥ 0,35, gain Macro ≥ +0,05 avec borne basse > 0, au moins 7 cibles sur 10 améliorées.
- Seuil secondaire « utile » : gain Macro ≥ +0,03 avec borne basse > 0. Il sert à décider de combiner une piste avec une autre, pas à dire qu'elle passe.
- Les représentations non-CLAP (bicohérence, résonances) se lisent avec la même sonde que L7 : logistique C = 0,1, équilibrée, sur les sources, puis lecture inductive et transductive. On les compare à L7_clap (sonde à sonde) **et** à L0.
- Les pistes qui ont besoin des signaux bruts (1, 2, 3) demandent les données brutes sur le hub (`/tmp/hys/prep`, à re-télécharger avec `scripts/prep_*.py` si elles ont disparu).

## Tableau de suivi

| # | Piste | Priorité (Léo) | Coût | À vérifier d'abord | État |
|---|---|---|---|---|---|
| B | Corrections du banc (B1 split, B2 4 sorties) | avant tout | faible | split_for, read() : **vérifiés, vrais** | B1 : L5b en cours (GPU, ~10 h) ; **B2 fait** (TUM baisse partout, aucun ne passe) |
| P | Pipeline d'entrée CLAP (P0-P5) | 1 | faible | répétition ×20, normalisation par fenêtre, `.head(12)`, coupe `touchdown + 0.2` : **vérifiés, vrais** | à faire, demande les signaux bruts (pas sur le hub) |
| 2 | Début / milieu / fin du contact, 3 branches | 1 (avec P) | faible | coupe des 200 ms de Cluster : vraie | bloqué : il faut Cluster brut (figshare refuse le hub, 403) |
| 1 | Résonances par Random Decrement | 2 | moyen | taps de SENS3 et TUM disponibles et appariés : oui (récupérés à distance) | **arrêtée** : test de validité non passé (TUM impossible, SENS3 au hasard) |
| 3 | Bicohérence | 3 | faible | – | **arrêtée** : contrôle 1 passe (0,96), contrôle 2 échoue (0,39 > 0,2) |
| 6 | Set Transformer par épisodes | 6 (mais rapide) | moyen | – | **fait, ne passe pas** : Macro 0,44 contre 0,50 (−0,06, intervalle sous 0) |
| 4 | JEPA physique conditionné sur le geste | 4 | élevé | métadonnées vitesse / force / direction de Cluster : absentes du cache (864 enregistrements seulement) | bloqué : il faut Cluster brut |
| 5 | Distillation visuelle (DINOv2) | 5 | élevé | images : SENS3 oui (1 tiff par matériau), TUM oui (photos), Cluster non vérifiable (403), GH vidéos pas sur le hub | à faire après P/2 ; il faut une 3e source d'images |

L'ordre proposé est **B → P et 2 → 3 → 1 → 6 → 4 → 5**. Les pistes à faible coût passent d'abord. 1 et 3 peuvent tourner sur CPU pendant que le GPU fait P.

---

## B. Corrections du banc (avant toute nouvelle piste)

**Vérification (14/12, agent hear-you-scrape) :**
- B1 est **vrai, et plus grave que prévu**. `split_for` met en validation `max(1, round(0,15 × n))` surfaces par case (source × famille). Phone F n'a qu'une surface par famille, donc 100 % de ses fenêtres vont en validation quand il est source. Phone pilot en perd environ 85 % (3 familles sur 4 n'ont qu'une surface). Ces deux téléphones n'ont donc presque jamais servi à entraîner L1-L5. Le téléphone du collègue et les jeux publics ne sont pas touchés.
- B2 est **vrai**. `read()` ne garde que les familles présentes dans la cible. Seule TUM manque une famille (pas de textile), donc seule la ligne TUM peut changer.
- Correction B1 codée (commit aebc607) : les méthodes nommées `…b` ne mettent en validation que les cases qui ont au moins 2 surfaces. Les runs enregistrés ne changent pas. La correction touche plus de 5 % des fenêtres de deux sources, donc on relance L5 (L5b), comme prévu.
- B2 : `lodo/read4.py` refait la lecture à 4 sorties pour TUM :
  - en transductif, pour L0-L6 ;
  - en inductif, pour L0 (référence reconstruite à l'identique) ;
  - pour les sondes L7, refaites.
  - Ce qui n'est pas refait : l'inductif des méthodes entraînées, dont les vecteurs des sources n'ont pas été gardés, et L7_m2d_clap_text.
- Pré-enregistrement : `lodo_journal.md`, 14/12 12:25.

**Résultat B2 (14/12 13:10, commit 974c993) :** à 4 sorties, la cible TUM baisse pour toutes les méthodes, parce que du textile apparaît alors qu'il n'y en a pas.

| | TUM, familles présentes | TUM, 4 sorties |
|---|---|---|
| L0, transductif | 0,34 | 0,30 |
| L0, inductif | 0,40 | **0,11** (presque tout part en textile) |
| L5, transductif | 0,34 | 0,23 |
| L7_m2d_clap (sonde) | 0,50 | 0,40 |

Lecture stricte k = 0, Macro transductif : L0 0,498, L5 0,517, L6 0,518. Aucune méthode ne passe, et les seuils ne changent pas. Désormais, on publie les deux lectures.

**À vérifier :**
- B1. `split_for` réserve au moins une surface par (source × famille), même quand cette surface est seule. Léo signale que les 4 objets de Phone F sont ainsi exclus de l'entraînement quand Phone F est une source. Compter, pour chaque source, les surfaces d'entraînement par famille.
- B2. `read()` ne choisit que parmi les familles présentes dans la cible. Pour un vrai k = 0, il faut aussi publier la lecture à 4 sorties.

**Quoi :**
- B1 : ne réserver une surface que si la case (source × famille) en a au moins 2.
- B2 : ajouter une colonne `answer4`, qui choisit parmi les 4 familles. `summary.py` publie alors les deux lectures.

**Coût :**
- B2 est du CPU sur les vecteurs en cache. On l'applique à L0-L7 et T1-T4, sans rien relancer.
- B1 change l'entraînement. On ne relance pas L1-L6. On note la correction et on l'applique à toutes les pistes à venir. On relance seulement la meilleure méthode (L5) si la correction touche plus de 5 % des fenêtres d'une source.

**Résultat attendu :** les tableaux à 4 sorties, qui deviennent la référence stricte. On ne change rien aux seuils.

## P. Pipeline d'entrée de CLAP (P0-P5), sans réentraîner CLAP

**Vérification (14/12) :** les cinq faits sont vrais.
- `sound_vectors` fait `repeat(1, 20)` sur la fenêtre de 0,5 s à 48 kHz.
- `add()` et `same_level` normalisent chaque fenêtre.
- `from_selected` applique `.groupby("surface").head(12)` à LMT108, Cluster et SENS3.
- `read_two_setups` coupe à `touchdown + 0.2` et `end − 0.15`.

Les fenêtres en cache sont déjà normalisées une à une, et pour Freesound ce sont les 8 plus fortes, pas des fenêtres consécutives. On ne peut donc pas reconstituer P1, P2 ou P3 à partir du cache : il faut les signaux bruts. Ils ne sont plus sur le hub (pas de `data/cluster`, ni de `/tmp/hys/prep`).

**À vérifier dans le code :** `lodo.py` (`sound_vectors`) et `mixed_sources.py` / `data.ipynb`.
- Les fenêtres de 0,5 s sont répétées 20 fois pour remplir 10 s.
- Chaque fenêtre est normalisée en amplitude.
- Les vecteurs des fenêtres sont moyennés.
- `.head(12)` ne garde que 12 enregistrements par surface.
- Cluster est coupé avec `touchdown + 0.2, end - 0.15`.

**Quoi :** CLAP d'origine, lu comme L0. On recalcule les vecteurs avec :

| Variante | Changement |
|---|---|
| P0 | pipeline actuel, doit redonner L0 à 1e-3 près |
| P1 | signal continu réel, jusqu'à 10 s, sans répétition (CLAP prend 10 s nativement) |
| P2 | une normalisation sur tout l'enregistrement, au lieu de chaque fenêtre |
| P3 | transitoires gardés (pas de coupe des 200 ms ni de la fin) |
| P4 | tous les enregistrements au lieu de `.head(12)`, en équilibrant les conditions de geste |
| P5 | P1 + P2 + P3 + P4 |

**Coût :** une passe d'encodage CLAP par variante, GPU léger (environ 30 min chacune). P4 et P5 demandent de re-préparer les données.

**Seuil :** celui du plan contre L0 pour chaque variante. Si une variante est « utile », elle devient la nouvelle entrée de L5 (on relance L5 avec elle, et c'est une nouvelle ligne).

## 2. Début / milieu / fin du contact (3 branches, fusion tardive)

**À vérifier :**
- Sur les signaux bruts de Cluster, le transitoire du touchdown correspond bien au contact de la sonde, et non à un bruit de machine. Le contrôle visuel se fait sur 10 enregistrements.
- Les mêmes segments existent-ils pour les autres jeux ? Pour les téléphones et Freesound, un début et une fin existent ; pour les fenêtres déjà coupées, non.

**Quoi :**
- Pour chaque enregistrement, on découpe :
  - le début : les 200 ms après le contact ;
  - le milieu : le glissement ;
  - la fin : les 150 ms du relâchement ;
  - et les trois ensemble.
- Chaque segment est encodé par CLAP d'origine et lu par le texte, comme L0.
- On fait ensuite une fusion tardive : moyenne des cosinus centrés des segments présents.
- On utilise seulement les jeux où les segments existent. On l'écrit, et Macro est calculé sur ces cibles-là.

**Variante apprise (seulement si la version lecture-texte est « utile ») :** une sonde logistique par segment, entraînée sur les sources, avec fusion des probabilités.

**Pourquoi :** les tapotements font passer SENS3 de 0,42 à 0,66 à k = 2. Le transfert des taps seuls a échoué (0,09), mais un impact intégré au geste n'a jamais été testé.

**Seuil :** celui du plan. On rapporte aussi chaque segment seul.

## 1. Retrouver les résonances de l'objet dans le frottement (Random Decrement)

**Idée :** x(t) = h_micro * h_objet * e_contact(t) + n(t). On veut h_objet, pas x(t).

**Quoi :**
1. Détection de micro-impacts : pics de l'enveloppe, seuil à 4 MAD au-dessus de la médiane, au moins 5 ms entre deux pics.
2. Random Decrement : on aligne et on moyenne les 50 ms qui suivent chaque événement (au moins 100 événements par enregistrement, sinon l'enregistrement est exclu et compté).
3. Sur la réponse moyenne, on fait une estimation modale (méthode de Prony / ESPRIT, 12 pôles) et on en tire les fréquences, les facteurs Q, les amortissements et les amplitudes relatives.
4. Représentation fixe : un histogramme 2D (log-fréquence × log-amortissement, 16 × 8) pondéré par l'amplitude, plus la décroissance par bande (8 bandes).

**Test de validité, avant toute classification :** sur SENS3 et TUM, qui ont des tapotements des mêmes surfaces.
- Pour chaque surface, on retrouve son vrai tapotement parmi ceux des autres surfaces du même jeu : on classe les candidats par distance entre les représentations (frottement → tap).
- On mesure le rang moyen et le top-1. Le hasard vaut 1/N.
- Seuil de validité : top-1 ≥ 3 fois le hasard dans les deux jeux. Sinon, on arrête la piste et on l'écrit.

**Résultat du test de validité (14/12 15:40, `lodo/resonance.py`) : NON VALIDE, la piste s'arrête.**
- TUM : test impossible. Les frottements ne durent qu'1 s et ne contiennent que 7 à 44 micro-impacts (médiane 24), tous sous le minimum pré-enregistré de 100. Les 372 sont donc exclus.
- SENS3 (29 surfaces) : top-1 = 3/29, soit exactement 3 × le hasard. Le seuil est atteint de justesse, mais le rang moyen est de 13,9 contre 15 au hasard, et 3 réussites sur 29 sont compatibles avec le hasard (p ≈ 0,06).
- Contrôle : entre deux frottements d'une même surface, cosinus 0,018 ; entre surfaces différentes, −0,019. Le vecteur de résonance du frottement n'est presque pas propre à la surface.
- Variante possible, non lancée : des frottements TUM plus longs, ou un seuil d'événements plus bas. Ce serait une nouvelle piste à pré-enregistrer.

**Contrôle :** les résonances du support et de la sonde peuvent dominer. On compare les représentations entre surfaces d'un même jeu : si toutes se ressemblent, c'est le montage qu'on voit.

**Ensuite, si c'est valide :** on lit sur LODO avec la sonde commune, et on teste la fusion tardive avec CLAP (L0).

**Coût :** CPU seulement.

## 3. Bicohérence (invariante à un filtre linéaire fixe)

**Idée :** si Y(f) = H(f)X(f), la bicohérence normalisée b²(f1, f2) de Y est égale à celle de X. L'invariance est démontrable, hors bandes annulées et bruit additif.

**Quoi :**
- Le son est rééchantillonné à 16 kHz. On calcule la bicohérence par segments de 512 points, avec 50 % de recouvrement et une fenêtre de Hann, moyennée sur l'enregistrement.
- La carte est réduite à 32 × 32 bandes log, sur le triangle principal.
- Les variantes, dans cet ordre :
  - (a) bicohérence + SVM linéaire (C fixé à 1, sur les sources) ;
  - (b) carte + petit CNN (2 couches, réglages fixés avant le run) ;
  - (c) (a) en fusion tardive avec CLAP L0 ;
  - (d) la même chose sur la vibration, pour les jeux qui en ont (L9 attend ces données).

**Deux contrôles obligatoires :**
1. Appliquer à des enregistrements sources 20 filtres connus (pris parmi les 250 faux appareils) et vérifier que la carte ne change presque pas (corrélation > 0,95). Sinon, l'implémentation est fausse.
2. Randomiser les phases en gardant le spectre. La bicohérence doit tomber près de 0. Si le score reste le même, on ne lisait que le spectre.

**Résultat (14/12 14:40, `lodo/bicoherence.py`) :** la piste est arrêtée avant la classification, comme prévu par le contrôle 2.
- Contrôle 1 (20 filtres linéaires, la partie linéaire de `capture()`) : **passe**. Corrélation moyenne 0,961 (5e centile 0,888). L'invariance au filtre est bien là.
- Contrôle 2 (phases randomisées) : **échoue**. La bicohérence ne tombe qu'à 0,385 × l'original (seuil < 0,2).
- Sur nos fenêtres de 0,5 s, la bicohérence mesurée ne vaut qu'environ 2,6 fois le plancher de biais de l'estimateur. Classifier dessus reviendrait surtout à lire ce biais, c'est-à-dire le nombre de segments et le spectre.
- Variante possible, non lancée : des enregistrements continus et longs, tirés des signaux bruts, avec un estimateur corrigé du biais. Ce serait une nouvelle piste, à pré-enregistrer à part.

**Risque (dit par Léo) :** le montage change aussi l'excitation mécanique, ce qu'aucun filtre ne décrit.

**Seuil :** celui du plan. On compare aussi à L7_clap (sonde à sonde).

## 6. Set Transformer par épisodes (raisonner par comparaison)

**Idée :** apprendre p(y_i | x_i, {x_1…x_n}) au lieu de p(y_i | x_i).

**Quoi :**
- L'entrée est l'ensemble des vecteurs CLAP gelés (L0, en cache) d'un même jeu, plus les 4 vecteurs texte des familles.
- On utilise un très petit Set Transformer : 2 blocs, dimension 64, 4 têtes, dropout 0,1.
- Épisodes : on tire un jeu source au hasard, puis 16 à 64 enregistrements de ce jeu, et le modèle prédit toutes les familles.
- Entraînement : 2000 épisodes, AdamW, lr 1e-3. Le point de contrôle est choisi sur les surfaces tenues à part.

**Risque :** on a peu de domaines indépendants (8 ou 9 par cible). D'où le petit modèle sur des vecteurs gelés.

**Coût :** quelques minutes par cible sur GPU ou CPU, 3 graines.

**Seuil :** celui du plan contre L0 (même lecture transductive).

**Résultat (14/12 16:15, `lodo/set_transformer.py`, pré-enregistré à 15:55) : ne passe pas, et fait nettement moins bien que L0.**
- Macro transductif : 0,439 contre 0,502 pour L0, soit un gain de −0,063 [−0,120 ; −0,022].
- Hard : 0,27. Public-6 : 0,35. Worst : 0,21 (Cluster). Une seule cible sur 10 s'améliore : le téléphone du collègue, à 0,63.
- Avec 4 sorties, TUM tombe à 0,20.
- Lecture : avec 8 à 9 jeux sources seulement, le modèle apprend les jeux qu'il a vus, comme L1. Il perd beaucoup sur LMT108 (0,39) et Greatest Hits (0,33). Le simple recentrage de L0 reste meilleur que la comparaison apprise.

## 4. JEPA physique : prédire comment le son change avec le geste

**À vérifier :** Cluster a-t-il bien 118 surfaces, 5 vitesses, 8 directions, 2 forces et environ 18 880 enregistrements synchronisés ? Les métadonnées sont-elles chargées par `mixed_sources` ?

**Quoi :**
- Le modèle : un encodeur E (on part de BEATs ou de CLAP audio) et un prédicteur P (MLP à 3 couches).
- La perte : L = ‖P(E(x_a), u_a, u_b) − sg(E_EMA(x_b))‖², où u = (vitesse, force, direction). On y ajoute un terme anti-effondrement (VICReg : variance et covariance, poids 1).
- Les paires (x_a, x_b) : même surface, conditions différentes.
- Pré-entraînement sur Cluster, 3000 pas, puis on gèle E et on lit sur LODO avec la sonde commune.

**Règles LODO :**
- Quand Cluster est la cible, la version de base n'utilise pas Cluster du tout. Il n'y a alors pas de pré-entraînement possible, et l'on rapporte Cluster à part.
- Une version transductive, qui pré-entraîne sur Cluster sans étiquette, est une expérience distincte, qu'on rapporte à part.

**Différence avec l'ancienne « velocity consistency » :** on ne force pas la même classe à deux vitesses, on apprend la transformation causée par la vitesse et la force.

**Coût :** élevé, du GPU complet, à faire après P, 2 et 3.

**Seuil :** celui du plan, et aussi contre L7 avec le même encodeur gelé de départ.

## 5. Distillation visuelle (apprendre avec les yeux, prédire avec les oreilles)

**À vérifier :** est-ce que Cluster et SENS3 publient vraiment des photos des surfaces, et est-ce qu'on les a ou peut les télécharger ? Greatest Hits a de la vidéo.

**Quoi :**
- Professeur : DINOv2 (ViT-B/14) sur les images des surfaces, en recadrant la texture seule, sans fond, sans sonde et sans repères du laboratoire.
- Élève : la tête audio sur CLAP gelé (MLP vers 128 dimensions).
- Perte relationnelle : Σ[cos(a_i, a_j) − cos(v_i, v_j)]², sur les surfaces des sources. On n'utilise que le son à l'inférence.
- On lit ensuite la famille avec la sonde commune, ou par proximité aux prototypes de la famille dans l'espace appris.

**Coût :** élevé, à cause de la préparation des images. On la fait seulement si les images existent pour au moins 3 sources.

**Seuil :** celui du plan.

---

## Journal des mises à jour de cette liste
- 14/12 11:40 : liste créée à partir du message de Léo, aucune piste lancée. Les astuces T1-T4 sur les vecteurs CLAP ont échoué (journal LODO 11:25). D1 montre que les directions famille ne sont pas partagées entre jeux.
- 14/12 12:30 (agent hear-you-scrape) : B et P vérifiés dans le code, tout est vrai (B1 plus grave que prévu). L5b lancé (GPU), B2 en cours (CPU). P, 2, 1 et 3 demandent les signaux bruts, que je cherche (`install_data.sh`, `scripts/prep_*.py`).
- 14/12 13:20 (agent hear-you-scrape) : B2 fait. L5b lancé. Données brutes : LMT108, LMT69, SENS3 et TUM se lisent à distance (scripts `prep_*.py`). Cluster doit venir du PC de Léo.
- 14/12 14:40 (agent) : piste 3 arrêtée (contrôle 2 échoue, voir sa section). Je passe à la piste 1.
- 14/12 15:40 (agent) : piste 1 arrêtée (test de validité non passé, voir sa section). Suivant dans l'ordre : piste 6 (Set Transformer, sur les vecteurs L0 en cache). P et 2 attendent Cluster brut.
- 14/12 16:15 (agent) : piste 6 faite, elle ne passe pas. Restent P et 2 (il faut Cluster brut), 4 (Cluster brut) et 5 (images, à vérifier).
- 14/12 16:30 (agent) : 4 et 5 vérifiées (voir le tableau). Ce qu'il reste à faire passe par Cluster brut (P, 2, 4) et par une 3e source d'images (5).
